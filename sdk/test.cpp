#include "include/ContextSelector.h"
#include "include/OllamaEmbeddingProvider.h"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <cctype>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

using namespace ai_chat_sdk;

namespace {

enum class DemoLabel {
    Accept,
    Boundary,
    Reject
};

struct DemoCandidate {
    size_t index = 0;
    Message message;
    std::vector<float> embedding;
    double simToQuery = 0.0;
    DemoLabel initialLabel = DemoLabel::Reject;
    DemoLabel finalLabel = DemoLabel::Reject;
};

struct TestCase {
    std::string name;
    std::string query;
    std::vector<Message> history;
    std::vector<size_t> keyMessageIndices; // 人工标注关键消息下标
};

struct TestResult {
    std::string name;
    size_t originalMessageCount = 0;
    size_t selectedMessageCount = 0;
    size_t originalTokens = 0;
    size_t selectedTokens = 0;
    double keepRatio = 0.0;
    double compressionRatio = 0.0;

    size_t keyMessageTotal = 0;
    size_t keyMessageHit = 0;
    double keyInfoRetentionRate = 0.0;
};

const char* labelToString(DemoLabel label) {
    switch (label) {
        case DemoLabel::Accept:   return "Accept";
        case DemoLabel::Boundary: return "Boundary";
        case DemoLabel::Reject:   return "Reject";
        default:                  return "Unknown";
    }
}

size_t approximateTokenCount(const std::string& text) {
    size_t tokens = 0;
    size_t i = 0;

    while (i < text.size()) {
        unsigned char c = static_cast<unsigned char>(text[i]);

        if (std::isspace(c)) {
            ++i;
            continue;
        }

        if (c < 0x80) {
            if (std::isalnum(c)) {
                ++tokens;
                while (i < text.size()) {
                    unsigned char x = static_cast<unsigned char>(text[i]);
                    if (x < 0x80 && (std::isalnum(x) || x == '_' || x == '-' || x == '.')) {
                        ++i;
                    } else {
                        break;
                    }
                }
            } else {
                ++tokens;
                ++i;
            }
            continue;
        }

        ++tokens;
        if ((c & 0xE0) == 0xC0) {
            i += 2;
        } else if ((c & 0xF0) == 0xE0) {
            i += 3;
        } else if ((c & 0xF8) == 0xF0) {
            i += 4;
        } else {
            ++i;
        }
    }

    return tokens;
}

size_t totalTokens(const std::vector<Message>& messages) {
    size_t total = 0;
    for (const auto& msg : messages) {
        total += approximateTokenCount(msg._content);
    }
    return total;
}

double cosineSimilarity(const std::vector<float>& a, const std::vector<float>& b) {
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

    if (normA < 1e-12 || normB < 1e-12) {
        return 0.0;
    }

    return dot / (std::sqrt(normA) * std::sqrt(normB));
}

void initialThreeWayDecision(
    std::vector<DemoCandidate>& candidates,
    const std::vector<float>& queryEmbedding,
    const ContextSelectConfig& config) {

    for (auto& candidate : candidates) {
        candidate.simToQuery = cosineSimilarity(candidate.embedding, queryEmbedding);

        if (candidate.simToQuery >= config.highThreshold) {
            candidate.initialLabel = DemoLabel::Accept;
        } else if (candidate.simToQuery <= config.lowThreshold) {
            candidate.initialLabel = DemoLabel::Reject;
        } else {
            candidate.initialLabel = DemoLabel::Boundary;
        }
    }
}

DemoLabel knnClassifySingleBoundary(
    const DemoCandidate& boundaryCandidate,
    const std::vector<DemoCandidate>& candidates,
    const ContextSelectConfig& config) {

    struct Neighbor {
        double sim = 0.0;
        DemoLabel label = DemoLabel::Reject;
    };

    std::vector<Neighbor> neighbors;
    neighbors.reserve(candidates.size());

    for (const auto& other : candidates) {
        if (other.index == boundaryCandidate.index) {
            continue;
        }

        double sim = cosineSimilarity(boundaryCandidate.embedding, other.embedding);
        neighbors.push_back({sim, other.initialLabel});
    }

    std::sort(neighbors.begin(), neighbors.end(),
              [](const Neighbor& a, const Neighbor& b) {
                  return a.sim > b.sim;
              });

    const size_t k = std::min(config.knnK, neighbors.size());

    double acceptScore = 0.0;
    double rejectScore = 0.0;

    for (size_t i = 0; i < k; ++i) {
        if (neighbors[i].label == DemoLabel::Accept) {
            acceptScore += neighbors[i].sim;
        } else if (neighbors[i].label == DemoLabel::Reject) {
            rejectScore += neighbors[i].sim;
        }
    }

    if (acceptScore > rejectScore) {
        return DemoLabel::Accept;
    }
    if (rejectScore > acceptScore) {
        return DemoLabel::Reject;
    }

    const double mid = (config.highThreshold + config.lowThreshold) / 2.0;
    return boundaryCandidate.simToQuery >= mid ? DemoLabel::Accept : DemoLabel::Reject;
}

void resolveBoundaryByKNN(std::vector<DemoCandidate>& candidates, const ContextSelectConfig& config) {
    for (auto& candidate : candidates) {
        if (candidate.initialLabel == DemoLabel::Boundary) {
            candidate.finalLabel = knnClassifySingleBoundary(candidate, candidates, config);
        } else {
            candidate.finalLabel = candidate.initialLabel;
        }
    }
}

Message makeMessage(const std::string& content, std::time_t timestamp) {
    Message msg;
    msg._content = content;
    msg._timestamp = timestamp;
    return msg;
}

bool containsMessage(const std::vector<Message>& selected, const Message& target) {
    for (const auto& msg : selected) {
        if (msg._content == target._content) {
            return true;
        }
    }
    return false;
}

void printDecisionTable(const std::vector<DemoCandidate>& candidates) {
    std::cout << "---------- Similarity / 3-Way / KNN ----------\n";
    for (const auto& c : candidates) {
        std::cout << "[" << c.index << "] "
                  << "sim=" << std::fixed << std::setprecision(4) << c.simToQuery
                  << ", initial=" << labelToString(c.initialLabel)
                  << ", final=" << labelToString(c.finalLabel)
                  << ", tokens=" << approximateTokenCount(c.message._content)
                  << "\n    " << c.message._content << "\n";
    }
    std::cout << std::endl;
}

void printSelected(const std::vector<Message>& selected) {
    std::cout << "---------- Selected Context ----------\n";
    for (size_t i = 0; i < selected.size(); ++i) {
        std::cout << "[" << i << "] "
                  << "ts=" << selected[i]._timestamp
                  << ", tokens=" << approximateTokenCount(selected[i]._content)
                  << "\n    " << selected[i]._content << "\n";
    }
    std::cout << std::endl;
}

TestResult runSingleCase(
    const TestCase& testCase,
    ContextSelector& selector,
    OllamaEmbeddingProvider& embeddingProvider,
    const ContextSelectConfig& config,
    bool verbose = false) {

    TestResult result;
    result.name = testCase.name;
    result.originalMessageCount = testCase.history.size();

    std::cout << "\n============================================================\n";
    std::cout << "Test Case: " << testCase.name << "\n";
    std::cout << "Query    : " << testCase.query << "\n";
    std::cout << "============================================================\n";

    std::vector<float> queryEmbedding;
    if (!embeddingProvider.embed(testCase.query, queryEmbedding)) {
        std::cerr << "Failed to embed query for case: " << testCase.name << std::endl;
        return result;
    }

    std::vector<DemoCandidate> candidates;
    candidates.reserve(testCase.history.size());

    for (size_t i = 0; i < testCase.history.size(); ++i) {
        std::vector<float> msgEmbedding;
        if (!embeddingProvider.embed(testCase.history[i]._content, msgEmbedding)) {
            std::cerr << "Failed to embed history message index " << i
                      << " for case: " << testCase.name << std::endl;
            continue;
        }

        DemoCandidate candidate;
        candidate.index = i;
        candidate.message = testCase.history[i];
        candidate.embedding = std::move(msgEmbedding);
        candidates.push_back(std::move(candidate));
    }

    if (!candidates.empty() && verbose) {
        initialThreeWayDecision(candidates, queryEmbedding, config);
        resolveBoundaryByKNN(candidates, config);
        printDecisionTable(candidates);
    }

    std::vector<Message> selectedMessages =
        selector.selectContext(testCase.query, testCase.history, config);

    if (verbose) {
        printSelected(selectedMessages);
    }

    result.selectedMessageCount = selectedMessages.size();
    result.originalTokens = totalTokens(testCase.history);
    result.selectedTokens = totalTokens(selectedMessages);

    result.keepRatio =
        (result.originalTokens == 0)
            ? 0.0
            : static_cast<double>(result.selectedTokens) / static_cast<double>(result.originalTokens);

    result.compressionRatio = 1.0 - result.keepRatio;

    result.keyMessageTotal = testCase.keyMessageIndices.size();
    result.keyMessageHit = 0;

    for (size_t idx : testCase.keyMessageIndices) {
        if (idx < testCase.history.size() && containsMessage(selectedMessages, testCase.history[idx])) {
            ++result.keyMessageHit;
        }
    }

    result.keyInfoRetentionRate =
        (result.keyMessageTotal == 0)
            ? 0.0
            : static_cast<double>(result.keyMessageHit) / static_cast<double>(result.keyMessageTotal);

    std::cout << "original_messages       = " << result.originalMessageCount << "\n";
    std::cout << "selected_messages       = " << result.selectedMessageCount << "\n";
    std::cout << "original_tokens         = " << result.originalTokens << "\n";
    std::cout << "selected_tokens         = " << result.selectedTokens << "\n";
    std::cout << "token_keep_ratio        = " << std::fixed << std::setprecision(4)
              << result.keepRatio << "\n";
    std::cout << "token_compression_rate  = " << std::fixed << std::setprecision(4)
              << result.compressionRatio << "\n";
    std::cout << "key_message_total       = " << result.keyMessageTotal << "\n";
    std::cout << "key_message_hit         = " << result.keyMessageHit << "\n";
    std::cout << "key_info_retention_rate = " << std::fixed << std::setprecision(4)
              << result.keyInfoRetentionRate << "\n";

    return result;
}

std::vector<TestCase> buildTenTestCases() {
    const std::time_t now = std::time(nullptr);
    std::vector<TestCase> cases;

    cases.push_back({
        "Case01_Life_Cooking",
        "晚饭做番茄炒蛋需要准备哪些食材和步骤",
        {
            makeMessage("做番茄炒蛋通常要准备番茄、鸡蛋、盐和少量葱花。", now - 1000),
            makeMessage("先把鸡蛋打散，再把番茄切块备用。", now - 900),
            makeMessage("炒蛋时油温不要太低，先把鸡蛋炒到凝固后盛出。", now - 800),
            makeMessage("再炒番茄，等出汁后把鸡蛋倒回锅里一起翻炒。", now - 700),
            makeMessage("最后根据口味加入盐和少量糖调味。", now - 600),
            makeMessage("昨天有人问周末要不要去看电影。", now - 500),
            makeMessage("最近学校门口新开了一家奶茶店。", now - 400),
            makeMessage("做这道菜时也可以加入一点番茄酱提升口感。", now - 300),
            makeMessage("明天早上可能会下雨。", now - 200),
            makeMessage("炒好后趁热配米饭会更合适。", now - 100)
        },
        {0, 1, 2, 3, 4, 7, 9}
    });

    cases.push_back({
        "Case02_Sports_Football",
        "足球比赛中前锋应该如何跑位创造射门机会",
        {
            makeMessage("前锋跑位时要注意观察防守球员和传球路线。", now - 1000),
            makeMessage("斜插和反越位跑动常用于摆脱后卫盯防。", now - 900),
            makeMessage("在禁区前沿要把握时机，避免过早启动造成越位。", now - 800),
            makeMessage("与中场球员形成配合可以创造更好的射门空间。", now - 700),
            makeMessage("无球跑动的质量往往决定了进攻效率。", now - 600),
            makeMessage("最近大家都在讨论哪家食堂更好吃。", now - 500),
            makeMessage("昨晚的篮球赛打得也很激烈。", now - 400),
            makeMessage("前锋还应根据边路传中的节奏调整抢点位置。", now - 300),
            makeMessage("有人准备周末去公园野餐。", now - 200),
            makeMessage("比赛中要根据防线站位不断调整启动方向。", now - 100)
        },
        {0, 1, 2, 3, 4, 7, 9}
    });

    cases.push_back({
        "Case03_Travel_Beijing",
        "去北京旅游三天应该如何安排行程",
        {
            makeMessage("第一天可以安排天安门、故宫和景山公园。", now - 1000),
            makeMessage("第二天适合去八达岭长城或慕田峪长城。", now - 900),
            makeMessage("第三天可以选择颐和园、圆明园或南锣鼓巷。", now - 800),
            makeMessage("如果时间紧张，提前预约景点门票会更方便。", now - 700),
            makeMessage("北京地铁线路较发达，适合作为主要出行方式。", now - 600),
            makeMessage("昨天晚上有人讨论怎么做可乐鸡翅。", now - 500),
            makeMessage("最近寝室楼下施工有点吵。", now - 400),
            makeMessage("长城行程通常需要预留较多往返时间。", now - 300),
            makeMessage("周末可能要去超市买生活用品。", now - 200),
            makeMessage("行程安排上要注意景点位置，避免来回折返。", now - 100)
        },
        {0, 1, 2, 3, 4, 7, 9}
    });

    cases.push_back({
        "Case04_Movie_Recommendation",
        "推荐几部适合周末放松看的轻松电影",
        {
            makeMessage("周末放松时可以选择节奏轻快、情绪舒缓的电影。", now - 1000),
            makeMessage("喜剧片通常适合减轻压力，例如轻松幽默的家庭电影。", now - 900),
            makeMessage("温暖治愈类电影也适合周末观看。", now - 800),
            makeMessage("如果不想太费脑，可以避开情节过于复杂的悬疑片。", now - 700),
            makeMessage("选择时可以优先考虑口碑较好、时长适中的作品。", now - 600),
            makeMessage("今天下午有人在操场踢足球。", now - 500),
            makeMessage("最近食堂新开的窗口评价不错。", now - 400),
            makeMessage("动画电影在轻松观影场景下通常也是不错的选择。", now - 300),
            makeMessage("下周还要准备课程作业。", now - 200),
            makeMessage("周末观影更适合选择氛围轻松、结局积极的影片。", now - 100)
        },
        {0, 1, 2, 3, 4, 7, 9}
    });

    cases.push_back({
        "Case05_Music_Guitar",
        "吉他初学者每天练习应该从哪些内容开始",
        {
            makeMessage("吉他初学者应先从正确持琴和按弦姿势开始练习。", now - 1000),
            makeMessage("每天可以先做手指独立性和爬格子练习。", now - 900),
            makeMessage("熟悉常见和弦转换是基础训练的重要部分。", now - 800),
            makeMessage("节拍练习和简单扫弦可以帮助建立节奏感。", now - 700),
            makeMessage("练习时间不必过长，但需要保持规律。", now - 600),
            makeMessage("昨晚大家还在讨论篮球比赛结果。", now - 500),
            makeMessage("最近天气忽冷忽热。", now - 400),
            makeMessage("初学阶段应避免只追求速度而忽略动作稳定性。", now - 300),
            makeMessage("明天准备早点起床吃早餐。", now - 200),
            makeMessage("建议从简单曲目入手，提高练习兴趣。", now - 100)
        },
        {0, 1, 2, 3, 4, 7, 9}
    });

    cases.push_back({
        "Case06_Fitness_Running",
        "长跑训练前后应该注意哪些事项",
        {
            makeMessage("长跑前需要进行适度热身，尤其是腿部和踝关节活动。", now - 1000),
            makeMessage("训练前不要空腹过久，也不要吃得过饱。", now - 900),
            makeMessage("跑步过程中要注意呼吸节奏和配速控制。", now - 800),
            makeMessage("训练结束后应做拉伸，帮助肌肉放松。", now - 700),
            makeMessage("补水和休息对恢复也很重要。", now - 600),
            makeMessage("最近有人计划周末去看展览。", now - 500),
            makeMessage("今天中午食堂的面条味道还可以。", now - 400),
            makeMessage("若出现明显不适，应及时降低强度或停止训练。", now - 300),
            makeMessage("晚上可能会有风。", now - 200),
            makeMessage("长期训练还需要注意鞋子和场地的选择。", now - 100)
        },
        {0, 1, 2, 3, 4, 7, 9}
    });

    cases.push_back({
        "Case07_Study_Exam_Review",
        "考试前一周应该如何安排复习计划",
        {
            makeMessage("考试前一周应先梳理课程重点和高频考点。", now - 1000),
            makeMessage("可以按照章节或知识模块制定每日复习任务。", now - 900),
            makeMessage("对于薄弱部分应安排更多时间反复巩固。", now - 800),
            makeMessage("适当做一些真题或模拟题有助于检验复习效果。", now - 700),
            makeMessage("复习期间还要保证基本作息和休息。", now - 600),
            makeMessage("昨天我们还讨论了去哪里吃火锅。", now - 500),
            makeMessage("最近校园里的花开得很好看。", now - 400),
            makeMessage("临近考试时不建议再大面积学习全新内容。", now - 300),
            makeMessage("明天下午可能去拿快递。", now - 200),
            makeMessage("合理安排复习节奏比单纯延长学习时间更重要。", now - 100)
        },
        {0, 1, 2, 3, 4, 7, 9}
    });

    cases.push_back({
        "Case08_Health_Sleep",
        "如何改善晚上入睡困难的问题",
        {
            makeMessage("改善入睡困难首先要尽量保持规律作息。", now - 1000),
            makeMessage("睡前应减少长时间使用手机或电脑。", now - 900),
            makeMessage("晚间不要摄入过多咖啡因或浓茶。", now - 800),
            makeMessage("可以通过听轻音乐或深呼吸帮助放松。", now - 700),
            makeMessage("卧室环境应尽量保持安静和光线柔和。", now - 600),
            makeMessage("最近有人在讨论哪部电影评分更高。", now - 500),
            makeMessage("今天晚上宿舍楼下有点热闹。", now - 400),
            makeMessage("如果长期睡眠质量差，应考虑寻求专业建议。", now - 300),
            makeMessage("明早还有一节早课。", now - 200),
            makeMessage("建立稳定的睡前习惯有助于逐步改善睡眠。", now - 100)
        },
        {0, 1, 2, 3, 4, 7, 9}
    });

    cases.push_back({
        "Case09_Finance_Budget",
        "大学生每月生活费应该如何做预算",
        {
            makeMessage("做生活费预算时应先区分固定支出和弹性支出。", now - 1000),
            makeMessage("餐饮、交通和日用品通常属于每月固定支出。", now - 900),
            makeMessage("娱乐、购物和聚餐可以作为弹性支出控制。", now - 800),
            makeMessage("建议每月预留一部分应急资金。", now - 700),
            makeMessage("记账可以帮助了解钱主要花在什么地方。", now - 600),
            makeMessage("昨天有人在问周末要不要去打羽毛球。", now - 500),
            makeMessage("最近天气很好，适合出去散步。", now - 400),
            makeMessage("预算不宜过死，但应尽量避免冲动消费。", now - 300),
            makeMessage("今晚可能要早点休息。", now - 200),
            makeMessage("定期回顾支出情况有助于调整预算结构。", now - 100)
        },
        {0, 1, 2, 3, 4, 7, 9}
    });

    cases.push_back({
        "Case10_Tech_Phone_Battery",
        "手机电池掉电快时可以采取哪些日常优化方法",
        {
            makeMessage("手机掉电快时可以先检查后台高耗电应用。", now - 1000),
            makeMessage("适当降低屏幕亮度和刷新率有助于节省电量。", now - 900),
            makeMessage("关闭不必要的定位、蓝牙和热点功能也能减少耗电。", now - 800),
            makeMessage("在电池老化明显时，可以考虑更换电池。", now - 700),
            makeMessage("系统更新后也应观察是否存在异常耗电情况。", now - 600),
            makeMessage("昨晚大家在讨论足球比赛谁会赢。", now - 500),
            makeMessage("最近食堂的鸡排饭挺受欢迎。", now - 400),
            makeMessage("长期边充电边高负载使用可能影响电池寿命。", now - 300),
            makeMessage("周末准备整理桌面。", now - 200),
            makeMessage("合理使用省电模式可以延长续航时间。", now - 100)
        },
        {0, 1, 2, 3, 4, 7, 9}
    });

    return cases;
}

} // namespace

int main() {
    auto embeddingProvider = std::make_shared<OllamaEmbeddingProvider>(
        "qwen3-embedding:0.6b",
        "http://localhost:11434"
    );

    ContextSelector selector(embeddingProvider);

    ContextSelectConfig config;
    config.highThreshold = 0.82;
config.lowThreshold = 0.2;
config.maxSelectedMessages = 7;
config.preserveRecentMessages = 2;
config.recencyAlpha = 0.15;
config.knnK = 3;

    std::vector<TestCase> testCases = buildTenTestCases();
    std::vector<TestResult> results;
    results.reserve(testCases.size());

    for (size_t i = 0; i < testCases.size(); ++i) {
        bool verbose = (i == 0); // 只对第一组打印详细过程
        TestResult result = runSingleCase(
            testCases[i],
            selector,
            *embeddingProvider,
            config,
            verbose
        );
        results.push_back(result);
    }

    double avgCompressionRate = 0.0;
    double avgKeyInfoRetentionRate = 0.0;

    for (const auto& r : results) {
        avgCompressionRate += r.compressionRatio;
        avgKeyInfoRetentionRate += r.keyInfoRetentionRate;
    }

    if (!results.empty()) {
        avgCompressionRate /= static_cast<double>(results.size());
        avgKeyInfoRetentionRate /= static_cast<double>(results.size());
    }

    // std::cout << "\n================ Overall Average Metrics ================\n";
    // std::cout << "average_compression_rate        = "
    //           << std::fixed << std::setprecision(4)
    //           << avgCompressionRate << "\n";
    // std::cout << "average_key_info_retention_rate = "
    //           << std::fixed << std::setprecision(4)
    //           << avgKeyInfoRetentionRate << "\n";

    return 0;
}