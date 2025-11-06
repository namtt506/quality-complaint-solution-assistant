import openai

def test_deepseek_api():
    """测试DeepSeek API"""
    # 设置API密钥和基础URL
    openai.api_key = "sk-b0210e0d9dd54654affd0c0e14dc59ac"
    openai.api_base = "https://api.deepseek.com/v1"
    
    try:
        # 测试API调用
        response = openai.ChatCompletion.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "你是一个专业的客户投诉分析助手。"},
                {"role": "user", "content": "请用中文回答：你好，这是一个测试。"}
            ],
            temperature=0.7,
            max_tokens=100
        )
        
        print("API调用成功!")
        print("响应内容:")
        print(response.choices[0].message.content)
        
    except Exception as e:
        print(f"API调用失败: {e}")

if __name__ == "__main__":
    test_deepseek_api()