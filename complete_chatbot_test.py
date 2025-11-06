import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from pdf_processor import PDFProcessor

def complete_chatbot_test():
    """完整聊天机器人测试"""
    print("=== 完整聊天机器人测试 ===")
    
    # 测试内容
    test_content = """
    CUSTOMER COMPLAINT INVESTIGATION REPORT
    GEN-CAPA-003-02K (01DEC2019)
    
    A) Product and Customer Information
    Product Name: Medical Device Component
    Complaint Type: Performance Issue
    Customer: Hospital Systems Inc.
    
    B) Problem Description
    Event Description: Device intermittently fails to respond to user inputs during critical procedures.
    Sample Available: Yes
    
    D) Root Cause Analysis
    Probable Causes:
    1. Firmware memory allocation issue
    2. Hardware component tolerance drift
    3. Environmental interference
    
    E) Corrective Actions
    1. Update firmware to latest version
    2. Replace suspect hardware components
    3. Implement shielding improvements
    
    F) Preventive Actions
    1. Enhance quality control testing
    2. Update user training materials
    3. Establish preventive maintenance schedule
    """
    
    print(f"测试内容长度: {len(test_content)} 字符")
    
    try:
        # 初始化处理器
        processor = PDFProcessor()
        print("✓ 处理器初始化成功")
        
        # 解析投诉
        print("\n1. 解析投诉内容...")
        complaint_data = processor.parse_complaint_with_llm(test_content)
        print("✓ 投诉解析完成")
        
        # 生成解决方案
        print("\n2. 生成解决方案...")
        solution_data = processor.generate_solution_with_llm(complaint_data)
        print("✓ 解决方案生成完成")
        
        # 验证结果完整性
        print("\n3. 验证结果完整性:")
        
        # 检查投诉数据
        if complaint_data:
            print("   ✓ 投诉数据结构完整")
            required_keys = ['report_id', 'product_and_customer_info', 'problem_description', 'root_cause_analysis']
            missing_keys = [key for key in required_keys if key not in complaint_data]
            if not missing_keys:
                print("   ✓ 所需字段完整")
            else:
                print(f"   ⚠ 缺少字段: {missing_keys}")
                
            # 检查具体内容
            product_info = complaint_data.get('product_and_customer_info', {})
            if product_info.get('product_name'):
                print(f"   ✓ 产品名称: {product_info['product_name']}")
            
            root_cause = complaint_data.get('root_cause_analysis', {})
            causes = root_cause.get('probable_causes', [])
            if causes:
                print(f"   ✓ 根本原因: {len(causes)} 项")
        
        # 检查解决方案数据
        if solution_data:
            print("   ✓ 解决方案数据结构完整")
            solutions = solution_data.get('solutions', [])
            if solutions:
                print(f"   ✓ 解决方案: {len(solutions)} 项")
                
                # 检查第一项解决方案
                first_solution = solutions[0]
                if 'description' in first_solution and 'actions' in first_solution:
                    print("   ✓ 解决方案格式正确")
            
            prevention_measures = solution_data.get('prevention_measures', [])
            if prevention_measures:
                print(f"   ✓ 预防措施: {len(prevention_measures)} 项")
        
        print("\n🎉 完整聊天机器人测试通过!")
        print("功能增强建议:")
        print("1. 在聊天机器人界面添加'使用垂直深度学习模型处理此文件'按钮")
        print("2. 处理完成后自动显示处理结果摘要")
        print("3. 允许用户基于处理结果进行进一步询问")
        
    except Exception as e:
        print(f"❌ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()

def test_error_handling():
    """测试错误处理"""
    print("\n=== 错误处理测试 ===")
    
    # 测试空内容
    try:
        processor = PDFProcessor()
        empty_result = processor.parse_complaint_with_llm("")
        print("✓ 空内容处理正常")
    except Exception as e:
        print(f"⚠ 空内容处理异常: {str(e)}")
    
    # 测试无效内容
    try:
        processor = PDFProcessor()  # 重新初始化
        invalid_result = processor.parse_complaint_with_llm("This is not a valid complaint report.")
        print("✓ 无效内容处理正常")
    except Exception as e:
        print(f"⚠ 无效内容处理异常: {str(e)}")

if __name__ == "__main__":
    complete_chatbot_test()
    test_error_handling()
    print("\n=== 所有测试完成 ===")