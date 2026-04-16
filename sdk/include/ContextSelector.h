#pragma once
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include "common.h"
#include "OllamaEmbeddingProvider.h"


namespace ai_chat_sdk {

struct ContextSelectConfig {
    double highThreshold = 0.78;          // 高阈值：直接保留
    double lowThreshold  = 0.45;          // 低阈值：直接过滤
    size_t knnK = 3;                      // KNN邻居数
    size_t maxSelectedMessages = 8;       // 最多保留多少条历史消息
    size_t preserveRecentMessages = 2;    // 强制保留最近几条消息
    double recencyAlpha = 0.10;           // 排序时的时间近因子
};

class ContextSelector {
public:
    explicit ContextSelector(std::shared_ptr<OllamaEmbeddingProvider> embeddingProvider);

    std::vector<Message> selectContext(
        const std::string& currentQuery,
        const std::vector<Message>& historyMessages,
        const ContextSelectConfig& config = ContextSelectConfig()
    );

    void clearCache();

private:
    enum class Label {
        Accept,
        Boundary,
        Reject
    };

    struct Candidate {
        size_t index = 0;
        Message message;
        std::vector<float> embedding;
        double simToQuery = 0.0;
        Label initialLabel = Label::Reject;
        Label finalLabel = Label::Reject;
    };

private:
    bool getMessageEmbedding(const Message& msg, std::vector<float>& output);
    bool getQueryEmbedding(const std::string& query, std::vector<float>& output);

    double cosineSimilarity(const std::vector<float>& a, const std::vector<float>& b) const;

    void initialThreeWayDecision(
        std::vector<Candidate>& candidates,
        const std::vector<float>& queryEmbedding,
        const ContextSelectConfig& config
    );

    void resolveBoundaryByKNN(
        std::vector<Candidate>& candidates,
        const ContextSelectConfig& config
    );

    Label knnClassifySingleBoundary(
        const Candidate& boundaryCandidate,
        const std::vector<Candidate>& candidates,
        const ContextSelectConfig& config
    ) const;

    std::vector<Message> postProcessSelected(
        const std::vector<Candidate>& candidates,
        const ContextSelectConfig& config
    ) const;

private:
    std::shared_ptr<OllamaEmbeddingProvider> embeddingProvider_;
    std::unordered_map<std::string, std::vector<float>> embeddingCache_;
};

} // namespace ai_chat_sdk
