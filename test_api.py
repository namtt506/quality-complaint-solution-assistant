import requests
import json

def test_api():
    """测试API接口"""
    
    # 测试健康检查接口
    print("测试健康检查接口...")
    response = requests.get("http://127.0.0.1:5000/health")
    print(f"状态码: {response.status_code}")
    print(f"响应: {response.json()}")
    
    # 测试投诉处理接口
    print("\n测试投诉处理接口...")
    complaint_data = {
        "report_id": "TEST-001",
        "product_and_customer_info": {
            "product_name": "测试产品",
            "complaint_type": "质量缺陷"
        },
        "problem_description": {
            "event_description": "产品存在质量问题"
        }
    }
    
    response = requests.post(
        "http://127.0.0.1:5000/process_complaint",
        headers={"Content-Type": "application/json"},
        json=complaint_data
    )
    
    print(f"状态码: {response.status_code}")
    result = response.json()
    print(f"处理结果:")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    
    # 测试批量处理接口
    print("\n测试批量处理接口...")
    batch_data = {
        "complaints": [
            {
                "report_id": "BATCH-001",
                "product_and_customer_info": {
                    "product_name": "批量测试产品1",
                    "complaint_type": "外观缺陷"
                },
                "problem_description": {
                    "event_description": "产品表面有划痕"
                }
            },
            {
                "report_id": "BATCH-002",
                "product_and_customer_info": {
                    "product_name": "批量测试产品2",
                    "complaint_type": "功能异常"
                },
                "problem_description": {
                    "event_description": "产品无法正常启动"
                }
            }
        ]
    }
    
    response = requests.post(
        "http://127.0.0.1:5000/batch_process",
        headers={"Content-Type": "application/json"},
        json=batch_data
    )
    
    print(f"状态码: {response.status_code}")
    result = response.json()
    print(f"批量处理结果:")
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    test_api()