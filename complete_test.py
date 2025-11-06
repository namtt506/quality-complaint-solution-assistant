import os
from pdf_processor import PDFProcessor

def test_complete_flow():
    """测试完整流程"""
    # 初始化PDF处理器
    processor = PDFProcessor()
    
    print("PDF处理器初始化完成")
    print(f"使用模拟模式: {processor.use_simulation}")
    
    # 使用简单的测试文本而不是PDF文件
    test_text = """
    客户投诉报告
    报告编号: TEST-2023-001
    日期: 2023年10月15日
    
    产品信息:
    产品名称: 测试产品
    批号: 210217
    数量: 10000件
    
    投诉详情:
    客户在收货检验时发现产品微生物检测结果超标。
    SPC检测结果: 730 cfu/25 scoops
    规格要求: <500 cfu/25 scoops
    
    根本原因初步分析:
    1. 包装工人手套交叉污染
    2. 卷膜更换过程中接触内表面
    
    建议措施:
    1. 发布质量警报
    2. 更新作业指导书要求每2小时更换手套
    3. 对卷膜库存进行拭子测试
    """
    
    print("测试文本:")
    print(test_text)
    
    # 测试投诉解析
    print("\n正在解析投诉内容...")
    complaint_data = processor.parse_complaint_with_llm(test_text)
    print("投诉解析完成:")
    print(complaint_data)
    
    # 测试解决方案生成
    print("\n正在生成解决方案...")
    solution_data = processor.generate_solution_with_llm(complaint_data)
    print("解决方案生成完成:")
    print(solution_data)

if __name__ == "__main__":
    test_complete_flow()