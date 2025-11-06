import json
from pdf_processor import PDFProcessor
from kg_based_solution_generator import KGBasedSolutionGenerator

def test_targeted_solutions():
    """测试针对性解决方案生成"""
    print("针对性解决方案生成测试")
    
    # 创建PDF处理器实例
    processor = PDFProcessor()
    print("PDF处理器初始化完成")
    
    # 创建知识图谱解决方案生成器实例
    kg_generator = KGBasedSolutionGenerator()
    print("知识图谱解决方案生成器初始化完成")
    
    # 模拟投诉数据
    sample_complaint_data = {
        "report_id": "CC-2023-001",
        "product_and_customer_info": {
            "product_name": "Scoop 18.1cc Light Blue Film Wrapped",
            "complaint_type": "微生物检测超标",
            "customer_name": "某制药公司",
            "event_description": "客户在收货检验时发现产品微生物检测结果超标"
        },
        "problem_description": {
            "event_description": "SPC检测结果: 730 cfu/25 scoops，规格要求: <500 cfu/25 scoops",
            "sample_available": True,
            "similar_complaint": False
        },
        "root_cause_analysis": {
            "probable_causes": [
                "包装工人手套交叉污染",
                "卷膜更换过程中接触内表面"
            ]
        }
    }
    
    # 测试基于知识图谱的解决方案生成
    print("\n1. 测试基于知识图谱的解决方案生成...")
    try:
        kg_solutions = kg_generator.generate_targeted_solutions(sample_complaint_data)
        print("基于知识图谱的解决方案生成完成:")
        print(json.dumps(kg_solutions, ensure_ascii=False, indent=2))
    except Exception as e:
        print(f"基于知识图谱的解决方案生成失败: {str(e)}")
    
    # 测试PDF处理器的解决方案生成
    print("\n2. 测试PDF处理器的解决方案生成...")
    try:
        processor_solutions = processor.generate_solution_with_llm(sample_complaint_data)
        print("PDF处理器解决方案生成完成:")
        print(json.dumps(processor_solutions, ensure_ascii=False, indent=2))
    except Exception as e:
        print(f"PDF处理器解决方案生成失败: {str(e)}")

if __name__ == "__main__":
    test_targeted_solutions()