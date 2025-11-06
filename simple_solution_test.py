import openai
import json

def test_solution_generation():
    """测试解决方案生成"""
    # 设置API密钥和基础URL
    openai.api_key = "sk-b0210e0d9dd54654affd0c0e14dc59ac"
    openai.api_base = "https://api.deepseek.com/v1"
    
    # 测试数据
    complaint_data = {
        "report_id": "TEST-2023-001",
        "product_and_customer_info": {
            "product_name": "测试产品",
            "complaint_type": "产品质量投诉",
            "customer_name": "",
            "event_description": "客户在收货检验时发现产品微生物检测结果超标，SPC检测结果730 cfu/25 scoops，规格要求<500 cfu/25 scoops"
        },
        "problem_description": {
            "event_description": "产品微生物检测结果超标，SPC检测结果730 cfu/25 scoops，超出规格要求<500 cfu/25 scoops",
            "sample_available": True,
            "similar_complaint": False
        },
        "root_cause_analysis": {
            "probable_causes": [" 包装工人手套交叉污染", "卷膜更换过程中接触内表面"]
        }
    }
    
    try:
        # 构建提示词
        prompt = f"""
        基于以下客户投诉信息，生成详细的解决方案建议。
        只返回JSON格式的数据，不要包含其他文本。
        
        投诉数据:
        {json.dumps(complaint_data, ensure_ascii=False, indent=2)}
        
        请返回以下格式的JSON数据:
        {{
            "solutions": [
                {{
                    "id": "solution_1",
                    "description": "解决方案的简要描述",
                    "actions": ["具体措施1", "具体措施2", "具体措施3"],
                    "estimated_cost": 预估成本（数值）,
                    "estimated_time_days": 预估时间（天数）,
                    "confidence": 0.8
                }}
            ],
            "root_cause_analysis": "根本原因分析",
            "prevention_measures": ["预防措施1", "预防措施2"]
        }}
        """
        
        print("发送请求到DeepSeek API...")
        response = openai.ChatCompletion.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "你是一个专业的质量管理专家，擅长提供客户投诉的解决方案。请严格按照指定的JSON格式返回数据。只返回JSON，不要包含其他文本。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.5,
            max_tokens=800  # 减少token数量
        )
        
        print("API调用成功!")
        result_text = response.choices[0].message.content
        print("响应内容:")
        print(result_text)
        
        # 提取JSON部分（处理可能的Markdown代码块）
        if "```json" in result_text:
            json_start = result_text.find("```json") + 7
            json_end = result_text.find("```", json_start)
            json_text = result_text[json_start:json_end].strip()
        elif "```" in result_text:
            json_start = result_text.find("```") + 3
            json_end = result_text.find("```", json_start)
            json_text = result_text[json_start:json_end].strip()
        else:
            json_start = result_text.find('{')
            json_end = result_text.rfind('}') + 1
            json_text = result_text[json_start:json_end]
        
        if json_text:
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
    test_solution_generation()