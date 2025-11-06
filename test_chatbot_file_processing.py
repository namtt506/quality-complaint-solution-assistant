import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from pdf_processor import PDFProcessor

def test_chatbot_file_processing():
    """测试聊天机器人文件处理功能"""
    print("=== 测试聊天机器人文件处理功能 ===")
    
    # 创建一个测试PDF内容
    test_pdf_content = """
    CUSTOMER COMPLAINT INVESTIGATION REPORT
    GEN-CAPA-003-02K (01DEC2019)
    
    Page 1 of 8
    
    A) Product and Customer Information
    Date Complaint Received: 31-Jan-2023
    Product Name: Test Product XYZ
    Complaint Type: Quality Issue
    Customer Name: Test Customer
    
    B) Problem Description
    Event Description: Customer reported color variation in the product.
    Sample Available: Yes
    
    C) Immediate Containment Actions
    Containment Actions Taken: Quarantined affected batch
    
    D) Investigation and Root Cause Analysis
    Investigation Method: 5-Why Analysis
    Probable Causes:
    1. Material PP in hopper dryer at low level
    2. Material PP not flowing in the material line
    3. Material hose dropped off
    4. Material hose clip was loose
    5. Material hose clip was spoil
    
    E) Corrective and Preventive Actions
    Corrective Actions:
    1. Change double hose clip for all machines
    2. Implement regular inspection schedule
    
    Preventive Actions:
    1. Update maintenance procedures
    2. Provide additional training to operators
    """
    
    print(f"测试内容长度: {len(test_pdf_content)} 字符")
    
    try:
        # 初始化PDF处理器
        processor = PDFProcessor()
        print("✓ PDF处理器初始化成功")
        
        # 测试解析投诉内容
        print("\n1. 测试解析投诉内容...")
        complaint_data = processor.parse_complaint_with_llm(test_pdf_content)
        print("✓ 投诉内容解析完成")
        
        if complaint_data:
            print("   解析结果摘要:")
            product_info = complaint_data.get('product_and_customer_info', {})
            print(f"     产品名称: {product_info.get('product_name', 'N/A')}")
            print(f"     投诉类型: {product_info.get('complaint_type', 'N/A')}")
            
            problem_desc = complaint_data.get('problem_description', {})
            print(f"     问题描述: {problem_desc.get('event_description', 'N/A')}")
            
            root_cause = complaint_data.get('root_cause_analysis', {})
            causes = root_cause.get('probable_causes', [])
            print(f"     根本原因数量: {len(causes)}")
        
        # 测试生成解决方案
        print("\n2. 测试生成解决方案...")
        solution_data = processor.generate_solution_with_llm(complaint_data)
        print("✓ 解决方案生成完成")
        
        if solution_data:
            print("   解决方案摘要:")
            solutions = solution_data.get('solutions', [])
            print(f"     解决方案数量: {len(solutions)}")
            
            prevention_measures = solution_data.get('prevention_measures', [])
            print(f"     预防措施数量: {len(prevention_measures)}")
        
        print("\n🎉 聊天机器人文件处理功能测试成功!")
        print("现在可以在聊天机器人中添加'使用垂直深度学习模型处理此文件'按钮了。")
        
    except Exception as e:
        print(f"❌ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_chatbot_file_processing()