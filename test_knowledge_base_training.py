import json
from knowledge_base import KnowledgeBase

def create_sample_parsed_data():
    """创建示例解析数据"""
    return {
        "complaint_data": {
            "report_id": "CC-2023-003",
            "product_and_customer_info": {
                "product_name": "Scoop 20.5cc Red",
                "complaint_type": "微生物超标",
                "customer_name": "ABC医疗公司",
                "event_description": "客户在收货检验时发现产品微生物检测结果超标"
            },
            "problem_description": {
                "event_description": "SPC检测结果: 820 cfu/25 scoops，规格要求: <500 cfu/25 scoops",
                "sample_available": True,
                "similar_complaint": False
            },
            "root_cause_analysis": {
                "probable_causes": [
                    "包装工人手套交叉污染",
                    "卷膜更换过程中接触内表面"
                ]
            }
        },
        "solution_data": {
            "solutions": [
                {
                    "id": "solution_1",
                    "description": "立即质量警报和产品隔离",
                    "actions": [
                        "发布质量警报通知所有相关部门",
                        "隔离相关批次产品",
                        "启动全面调查程序"
                    ],
                    "estimated_cost": 5000,
                    "estimated_time_days": 7,
                    "confidence": 0.95
                }
            ],
            "root_cause_analysis": "包装过程中的交叉污染是主要原因",
            "prevention_measures": [
                "更新作业指导书要求每2小时更换手套",
                "对卷膜库存进行定期拭子测试",
                "增加包装过程中的质量检查点"
            ]
        }
    }

def test_training_data_export():
    """测试训练数据导出"""
    print("知识库训练数据测试")
    print("=" * 30)
    
    # 初始化知识库
    kb = KnowledgeBase()
    
    # 添加带解析数据的测试文件
    sample_data = create_sample_parsed_data()
    kb.add_test_file("test_complaint_with_analysis.txt", 
                     "客户投诉报告内容...", 
                     ["客户投诉", "微生物超标"])
    
    # 获取刚添加的文件ID
    files = kb.list_all_files()
    target_file = None
    for file in files:
        if file['filename'] == "test_complaint_with_analysis.txt":
            target_file = file
            break
    
    if target_file:
        # 更新解析数据
        success = kb.update_parsed_data(target_file['id'], sample_data)
        if success:
            print(f"成功更新文件 {target_file['filename']} 的解析数据")
        else:
            print(f"更新文件 {target_file['filename']} 的解析数据失败")
    
    # 测试获取训练数据
    training_data = kb.get_parsed_data_for_training()
    print(f"\n从知识库获取到 {len(training_data)} 条训练数据:")
    
    for i, item in enumerate(training_data, 1):
        print(f"\n数据 {i}:")
        print(f"  文件ID: {item['file_id']}")
        print(f"  文件名: {item['filename']}")
        data = item.get('data', {})
        if 'complaint_data' in data:
            complaint = data['complaint_data']
            product_info = complaint.get('product_and_customer_info', {})
            print(f"  产品名称: {product_info.get('product_name', 'N/A')}")
            print(f"  投诉类型: {product_info.get('complaint_type', 'N/A')}")
        if 'solution_data' in data:
            solutions = data['solution_data'].get('solutions', [])
            print(f"  解决方案数量: {len(solutions)}")

if __name__ == "__main__":
    test_training_data_export()