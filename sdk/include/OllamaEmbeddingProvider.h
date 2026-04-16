#pragma once
#include <string>
#include <vector>
#include "common.h"

namespace ai_chat_sdk {

class OllamaEmbeddingProvider : public EmbeddingProvider {
public:
    explicit OllamaEmbeddingProvider(
        const std::string& modelName = "qwen3-embedding:0.6b",
        const std::string& baseUrl = "http://localhost:11434"
    );
    
    ~OllamaEmbeddingProvider();

    bool embed(const std::string& text, std::vector<float>& output) override;

private:
    bool postEmbedRequest(const std::string& text, std::string& responseBody);
    std::string escapeJson(const std::string& text) const;
    bool parseEmbeddingArray(const std::string& responseBody, std::vector<float>& output) const;

private:
    std::string _modelName;
    std::string _baseUrl;
};

} // namespace ai_chat_sdk