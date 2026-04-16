#include "../include/OllamaEmbeddingProvider.h"
#include <curl/curl.h>
#include <iostream>
#include <string>
#include <vector>
#include <sstream>

namespace ai_chat_sdk {

// 回调函数用于接收CURL响应
static size_t writeCallback(void* contents, size_t size, size_t nmemb, std::string* s) {
    size_t totalSize = size * nmemb;
    s->append((char*)contents, totalSize);
    return totalSize;
}

// 构造函数
OllamaEmbeddingProvider::OllamaEmbeddingProvider(
    const std::string& modelName,
    const std::string& baseUrl)
    : _modelName(modelName), _baseUrl(baseUrl)
{
    // 初始化CURL
    curl_global_init(CURL_GLOBAL_DEFAULT);
}

// 析构函数
OllamaEmbeddingProvider::~OllamaEmbeddingProvider() {
    // 清理CURL
    curl_global_cleanup();
}

// 发送嵌入请求
bool OllamaEmbeddingProvider::postEmbedRequest(const std::string& text, std::string& responseBody) {
    CURL* curl = curl_easy_init();
    if (!curl) {
        std::cerr << "Failed to initialize CURL" << std::endl;
        return false;
    }

    // 构建请求URL
    std::string url = _baseUrl + "/api/embeddings";

    // 构建请求体
    std::string body = "{\"model\": \"" + escapeJson(_modelName) + "\", \"prompt\": \"" + escapeJson(text) + "\"}";

    // 设置CURL选项
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_POST, 1L);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, body.length());

    // 设置请求头
    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);

    // 设置响应回调
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, writeCallback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &responseBody);

    // 执行请求
    CURLcode res = curl_easy_perform(curl);

    // 清理
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);

    // 检查结果
    if (res != CURLE_OK) {
        std::cerr << "CURL error: " << curl_easy_strerror(res) << std::endl;
        return false;
    }

    return true;
}

// 转义JSON字符串
std::string OllamaEmbeddingProvider::escapeJson(const std::string& text) const {
    std::string result;
    for (char c : text) {
        switch (c) {
            case '"':
                result += "\\\"";
                break;
            case '\\':
                result += "\\\\";
                break;
            case '\b':
                result += "\\b";
                break;
            case '\f':
                result += "\\f";
                break;
            case '\n':
                result += "\\n";
                break;
            case '\r':
                result += "\\r";
                break;
            case '\t':
                result += "\\t";
                break;
            default:
                if (static_cast<unsigned char>(c) < 32) {
                    // 处理控制字符
                    char buf[7];
                    snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    result += buf;
                } else {
                    result += c;
                }
                break;
        }
    }
    return result;
}

// 解析嵌入数组
bool OllamaEmbeddingProvider::parseEmbeddingArray(
    const std::string& responseBody,
    std::vector<float>& output
) const {
    output.clear();

    // 优先解析新格式: "embeddings": [[...]]
    std::size_t pos = responseBody.find("\"embeddings\"");
    if (pos != std::string::npos) {
        // 找到 embeddings 后面的第一个 '['
        std::size_t start = responseBody.find('[', pos);
        if (start == std::string::npos) {
            return false;
        }

        // 如果是二维数组 [[...]]，继续进入内层数组
        while (start < responseBody.size() && responseBody[start] == '[') {
            ++start;
        }

        // 跳过空格和换行
        while (start < responseBody.size() &&
               (responseBody[start] == ' ' || responseBody[start] == '\n' ||
                responseBody[start] == '\r' || responseBody[start] == '\t')) {
            ++start;
        }

        // 找到当前 embedding 数组结束位置
        std::size_t end = responseBody.find(']', start);
        if (end == std::string::npos) {
            return false;
        }

        std::string arr = responseBody.substr(start, end - start);
        std::stringstream ss(arr);
        std::string token;

        while (std::getline(ss, token, ',')) {
            // 去掉首尾空白和可能残留的 '['
            std::size_t l = 0;
            while (l < token.size() &&
                   (token[l] == ' ' || token[l] == '\n' || token[l] == '\r' ||
                    token[l] == '\t' || token[l] == '[')) {
                ++l;
            }

            std::size_t r = token.size();
            while (r > l &&
                   (token[r - 1] == ' ' || token[r - 1] == '\n' || token[r - 1] == '\r' ||
                    token[r - 1] == '\t' || token[r - 1] == ']')) {
                --r;
            }

            if (l >= r) {
                continue;
            }

            std::string cleanToken = token.substr(l, r - l);

            try {
                output.push_back(std::stof(cleanToken));
            } catch (...) {
                std::cerr << "Failed to parse embedding value: " << cleanToken << std::endl;
                return false;
            }
        }

        return !output.empty();
    }

    // 兼容旧格式: "embedding": [...]
    pos = responseBody.find("\"embedding\"");
    if (pos != std::string::npos) {
        std::size_t start = responseBody.find('[', pos);
        if (start == std::string::npos) {
            return false;
        }
        ++start;

        std::size_t end = responseBody.find(']', start);
        if (end == std::string::npos) {
            return false;
        }

        std::string arr = responseBody.substr(start, end - start);
        std::stringstream ss(arr);
        std::string token;

        while (std::getline(ss, token, ',')) {
            std::size_t l = 0;
            while (l < token.size() &&
                   (token[l] == ' ' || token[l] == '\n' || token[l] == '\r' ||
                    token[l] == '\t' || token[l] == '[')) {
                ++l;
            }

            std::size_t r = token.size();
            while (r > l &&
                   (token[r - 1] == ' ' || token[r - 1] == '\n' || token[r - 1] == '\r' ||
                    token[r - 1] == '\t' || token[r - 1] == ']')) {
                --r;
            }

            if (l >= r) {
                continue;
            }

            std::string cleanToken = token.substr(l, r - l);

            try {
                output.push_back(std::stof(cleanToken));
            } catch (...) {
                std::cerr << "Failed to parse embedding value: " << cleanToken << std::endl;
                return false;
            }
        }

        return !output.empty();
    }

    return false;
}

// 获取嵌入向量
bool OllamaEmbeddingProvider::embed(const std::string& text, std::vector<float>& output) {
    output.clear();
    if (text.empty()) {
        return false;
    }

    std::string responseBody;
    if (!postEmbedRequest(text, responseBody)) {
        return false;
    }

    // std::cout << "Ollama response: " << responseBody << std::endl;

    return parseEmbeddingArray(responseBody, output);
}

} // namespace ai_chat_sdk