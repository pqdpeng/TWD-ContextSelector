#include "../include/ContextSelector.h"
#include <algorithm>
#include <cmath>
#include <ctime>
#include <iostream>
#include <unordered_map>
#include <vector>

namespace ai_chat_sdk {

ContextSelector::ContextSelector(std::shared_ptr<OllamaEmbeddingProvider> embeddingProvider)
    : embeddingProvider_(embeddingProvider) {}

bool ContextSelector::getMessageEmbedding(const Message& msg, std::vector<float>& output) {
    auto it = embeddingCache_.find(msg._content);
    if (it != embeddingCache_.end()) {
        output = it->second;
        return true;
    }

    if (embeddingProvider_ && embeddingProvider_->embed(msg._content, output)) {
        embeddingCache_[msg._content] = output;
        return true;
    }

    return false;
}

bool ContextSelector::getQueryEmbedding(const std::string& query, std::vector<float>& output) {
    auto it = embeddingCache_.find(query);
    if (it != embeddingCache_.end()) {
        output = it->second;
        return true;
    }

    if (embeddingProvider_ && embeddingProvider_->embed(query, output)) {
        embeddingCache_[query] = output;
        return true;
    }

    return false;
}

double ContextSelector::cosineSimilarity(const std::vector<float>& a, const std::vector<float>& b) const {
    if (a.empty() || b.empty() || a.size() != b.size()) {
        return 0.0;
    }

    double dot = 0.0;
    double normA = 0.0;
    double normB = 0.0;

    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        normA += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        normB += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }

    if (normA < 1e-8 || normB < 1e-8) {
        return 0.0;
    }

    return dot / (std::sqrt(normA) * std::sqrt(normB));
}

void ContextSelector::initialThreeWayDecision(
    std::vector<Candidate>& candidates,
    const std::vector<float>& queryEmbedding,
    const ContextSelectConfig& config) {

    for (auto& candidate : candidates) {
        candidate.simToQuery = cosineSimilarity(candidate.embedding, queryEmbedding);

        if (candidate.simToQuery >= config.highThreshold) {
            candidate.initialLabel = Label::Accept;
        } else if (candidate.simToQuery <= config.lowThreshold) {
            candidate.initialLabel = Label::Reject;
        } else {
            candidate.initialLabel = Label::Boundary;
        }
    }
}

void ContextSelector::resolveBoundaryByKNN(
    std::vector<Candidate>& candidates,
    const ContextSelectConfig& config) {

    for (auto& candidate : candidates) {
        if (candidate.initialLabel == Label::Boundary) {
            candidate.finalLabel = knnClassifySingleBoundary(candidate, candidates, config);
        } else {
            candidate.finalLabel = candidate.initialLabel;
        }
    }
}

ContextSelector::Label ContextSelector::knnClassifySingleBoundary(
    const Candidate& boundaryCandidate,
    const std::vector<Candidate>& candidates,
    const ContextSelectConfig& config) const {

    struct Neighbor {
        double sim;
        Label label;
    };

    std::vector<Neighbor> neighbors;
    neighbors.reserve(candidates.size());

    for (const auto& other : candidates) {
        if (&other == &boundaryCandidate) {
            continue;
        }

        double sim = cosineSimilarity(boundaryCandidate.embedding, other.embedding);
        neighbors.push_back({sim, other.initialLabel});
    }

    if (neighbors.empty()) {
        const double mid = (config.highThreshold + config.lowThreshold) / 2.0;
        return boundaryCandidate.simToQuery >= mid ? Label::Accept : Label::Reject;
    }

    std::sort(neighbors.begin(), neighbors.end(),
              [](const Neighbor& a, const Neighbor& b) {
                  return a.sim > b.sim;
              });

    const size_t k = std::min(config.knnK, neighbors.size());

    // 改为“相似度加权投票”
    double acceptScore = 0.0;
    double rejectScore = 0.0;

    for (size_t i = 0; i < k; ++i) {
        if (neighbors[i].label == Label::Accept) {
            acceptScore += neighbors[i].sim;
        } else if (neighbors[i].label == Label::Reject) {
            rejectScore += neighbors[i].sim;
        }
    }

    if (acceptScore > rejectScore) {
        return Label::Accept;
    } else if (rejectScore > acceptScore) {
        return Label::Reject;
    } else {
        const double mid = (config.highThreshold + config.lowThreshold) / 2.0;
        return boundaryCandidate.simToQuery >= mid ? Label::Accept : Label::Reject;
    }
}

std::vector<Message> ContextSelector::postProcessSelected(
    const std::vector<Candidate>& candidates,
    const ContextSelectConfig& config) const {

    std::vector<Candidate> accepted;
    accepted.reserve(candidates.size());

    for (const auto& candidate : candidates) {
        if (candidate.finalLabel == Label::Accept) {
            accepted.push_back(candidate);
        }
    }

    if (accepted.empty()) {
        return {};
    }

    // 先按时间排序，便于识别最近消息
    std::sort(accepted.begin(), accepted.end(),
              [](const Candidate& a, const Candidate& b) {
                  return a.message._timestamp > b.message._timestamp;
              });

    std::vector<Message> result;
    result.reserve(std::min(config.maxSelectedMessages, accepted.size()));

    // 1. 先保留“最近的若干条已接受消息”
    size_t preserveCount = std::min(config.preserveRecentMessages, accepted.size());
    std::vector<bool> used(accepted.size(), false);

    for (size_t i = 0; i < preserveCount && result.size() < config.maxSelectedMessages; ++i) {
        result.push_back(accepted[i].message);
        used[i] = true;
    }

    if (result.size() >= config.maxSelectedMessages) {
        std::sort(result.begin(), result.end(),
                  [](const Message& a, const Message& b) {
                      return a._timestamp < b._timestamp;
                  });
        return result;
    }

    // 2. 对剩余候选使用“相似度 + 时间新近度”综合排序
    std::time_t maxTs = accepted.front().message._timestamp;
    std::time_t minTs = accepted.front().message._timestamp;
    for (const auto& c : accepted) {
        if (c.message._timestamp > maxTs) maxTs = c.message._timestamp;
        if (c.message._timestamp < minTs) minTs = c.message._timestamp;
    }

    struct ScoredCandidate {
        Candidate candidate;
        double finalScore = 0.0;
    };

    std::vector<ScoredCandidate> remaining;
    remaining.reserve(accepted.size());

    const double simWeight = 1.0 - config.recencyAlpha;
    const double recencyWeight = config.recencyAlpha;
    const double timeRange = static_cast<double>(std::max<std::time_t>(1, maxTs - minTs));

    for (size_t i = 0; i < accepted.size(); ++i) {
        if (used[i]) {
            continue;
        }

        // 时间越近，recencyScore 越高，范围归一化到 [0,1]
        double recencyScore =
            static_cast<double>(accepted[i].message._timestamp - minTs) / timeRange;

        double finalScore =
            simWeight * accepted[i].simToQuery + recencyWeight * recencyScore;

        remaining.push_back({accepted[i], finalScore});
    }

    std::sort(remaining.begin(), remaining.end(),
              [](const ScoredCandidate& a, const ScoredCandidate& b) {
                  if (std::fabs(a.finalScore - b.finalScore) > 1e-9) {
                      return a.finalScore > b.finalScore;
                  }
                  return a.candidate.message._timestamp > b.candidate.message._timestamp;
              });

    for (const auto& item : remaining) {
        if (result.size() >= config.maxSelectedMessages) {
            break;
        }
        result.push_back(item.candidate.message);
    }

    // 3. 最终按时间顺序输出
    std::sort(result.begin(), result.end(),
              [](const Message& a, const Message& b) {
                  return a._timestamp < b._timestamp;
              });

    return result;
}

std::vector<Message> ContextSelector::selectContext(
    const std::string& currentQuery,
    const std::vector<Message>& historyMessages,
    const ContextSelectConfig& config) {

    if (historyMessages.empty()) {
        return {};
    }

    std::vector<float> queryEmbedding;
    if (!getQueryEmbedding(currentQuery, queryEmbedding)) {
        size_t take = std::min(config.maxSelectedMessages, historyMessages.size());
        return std::vector<Message>(historyMessages.end() - take, historyMessages.end());
    }

    std::vector<Candidate> candidates;
    candidates.reserve(historyMessages.size());

    for (size_t i = 0; i < historyMessages.size(); ++i) {
        const auto& msg = historyMessages[i];
        Candidate candidate;
        candidate.index = i;
        candidate.message = msg;

        if (!getMessageEmbedding(msg, candidate.embedding)) {
            continue;
        }

        candidates.push_back(candidate);
    }

    if (candidates.empty()) {
        size_t take = std::min(config.maxSelectedMessages, historyMessages.size());
        return std::vector<Message>(historyMessages.end() - take, historyMessages.end());
    }

    initialThreeWayDecision(candidates, queryEmbedding, config);
    resolveBoundaryByKNN(candidates, config);
    return postProcessSelected(candidates, config);
}

void ContextSelector::clearCache() {
    embeddingCache_.clear();
}

} // namespace ai_chat_sdk