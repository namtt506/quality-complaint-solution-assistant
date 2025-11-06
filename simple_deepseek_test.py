import openai
import json

def test_deepseek_with_json():
    """测试DeepSeek API的JSON生成"""
    # 设置API密钥和基础URL
    openai.api_key = "sk-b0210e0d9dd54654affd0c0e14dc59ac"
    openai.api_base = "https://api.deepseek.com/v1"
    
    try:
        # 测试API调用
        prompt = """
        请生成一个客户投诉的结构化数据。
        只返回JSON格式的数据，不要包含其他文本。
        
        请返回以下格式的JSON数据:
        {
            "report_id": "投诉报告ID",
            "product_and_customer_info": {
                "product_name": "产品名称",
                "complaint_type": "投诉类型",
                "customer_name": "客户名称",
                "event_description": "事件详细描述"
            },
            "problem_description": {
                "event_description": "问题详细描述",
                "sample_available": true,
                "similar_complaint": false
            },
            "root_cause_analysis": {
                "probable_causes": ["可能的根本原因1", "可能的根本原因2"]
            }
        }
        """
        
        response = openai.ChatCompletion.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "你是一个专业的客户投诉分析助手，擅长生成结构化数据。请严格按照指定的JSON格式返回数据。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=1000
        )
        
        print("API调用成功!")
        result_text = response.choices[0].message.content
        print("响应内容:")
        print(result_text)
        
        # 尝试解析JSON
        json_start = result_text.find('{')
        json_end = result_text.rfind('}') + 1
        if json_start != -1 and json_end != -1:
            json_text = result_text[json_start:json_end]
            parsed_data = json.loads(json_text)
            print("JSON解析成功:")
            print(json.dumps(parsed_data, ensure_ascii=False, indent=2))
        else:
            print("无法提取JSON数据")
        
    except Exception as e:
        print(f"API调用失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_deepseek_with_json()