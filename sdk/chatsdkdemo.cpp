#include<ai_chat_sdk/ChatSDK.h>
#include<ai_chat_sdk/util/myLog.h>
#include<ai_chat_sdk/common.h>
#include<iostream>
#include<limits>
#include <spdlog/common.h>

int main(){
    try {
        std::cout << "开始初始化日志..." << std::endl;
        bite::Logger::initLogger("AIChatDemo", "stdout", spdlog::level::info);
        std::cout << "日志初始化完成" << std::endl;
        
        std::cout << "创建ChatSDK实例..." << std::endl;
        ai_chat_sdk::ChatSDK chat_sdk;
        std::cout << "ChatSDK实例创建完成" << std::endl;
        
        // 创建API配置
        auto deepseekConfig = std::make_shared<ai_chat_sdk::APIConfig>();
        deepseekConfig->_modelName = "deepseek-chat";
        //deepseekConfig->_apiKey = std::getenv("deepseek_apikey");
        deepseekConfig->_apiKey="sk-7687d9cc047847939b950fe786d83f44";
        deepseekConfig->_temperature = 0.7;
        deepseekConfig->_maxTokens = 2048;
        
        std::cout << "配置API参数完成" << std::endl;
        
        // 初始化模型
        std::cout << "开始初始化模型..." << std::endl;
        if(!chat_sdk.initModels({deepseekConfig})){
            std::cerr << "模型初始化失败！" << std::endl;
            return 1;
        }
        std::cout << "模型初始化完成" << std::endl;
        
        // 创建会话
        std::cout << "开始创建会话..." << std::endl;
        std::string sessionId = chat_sdk.createSession("deepseek-chat");
        if(sessionId.empty()){
            std::cerr << "创建会话失败！" << std::endl;
            return 1;
        }
        std::cout << "会话ID: " << sessionId << std::endl;
    
        int UserOp=1;
        while(1){
            std::cout << "请输入您的操作(1: 发送消息, 2: 结束会话): ";
            std::cin >> UserOp;

            if(UserOp == 1){
                std::string userInput;
                std::cout << "请输入您的消息: ";
                std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
                std::getline(std::cin, userInput);
                
                if(!userInput.empty()){
                    chat_sdk.sendMessageStream(sessionId, userInput, [](const std::string &chunk, bool isEnd){
                        std::cout << chunk << std::endl;
                        if(isEnd){
                            std::cout << "模型回复结束" << std::endl;
                        }
                    });
                }
            }
            else{
                break;
            }
        }
        
    } catch (const std::exception& e) {
        std::cerr << "程序异常: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}