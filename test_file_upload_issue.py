import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from pdf_processor import PDFProcessor
from knowledge_base import KnowledgeBase

def test_file_upload_and_processing():
    """测试文件上传和处理功能"""
    print("=== 测试文件上传和处理功能 ===")
    
    # 模拟从知识库中获取一个测试文件
    kb = KnowledgeBase()
    files = kb.list_all_files()
    
    if files:
        # 获取第一个PDF文件进行测试
        pdf_file = None
        for file in files:
            if file['filename'].endswith('.pdf'):
                pdf_file = file
                break
        
        if pdf_file:
            print(f"测试文件: {pdf_file['filename']}")
            
            # 获取文件详细信息
            file_detail = kb.get_file_by_id(pdf_file['id'])
            if file_detail and file_detail['content']:
                content = file_detail['content']
                print(f"文件内容长度: {len(content)} 字符")
                
                # 测试使用垂直深度学习模型处理
                print("\n测试使用垂直深度学习模型处理:")
                try:
                    processor = PDFProcessor()
                    
                    # 处理投诉内容
                    print("1. 解析投诉内容...")
                    complaint_data = processor.parse_complaint_with_llm(content)
                    print("   ✓ 投诉内容解析完成")
                    
                    # 生成解决方案
                    print("2. 生成解决方案...")
                    solution_data = processor.generate_solution_with_llm(complaint_data)
                    print("   ✓ 解决方案生成完成")
                    
                    # 显示结果摘要
                    print("\n处理结果摘要:")
                    if complaint_data:
                        product_info = complaint_data.get('product_and_customer_info', {})
                        print(f"   产品名称: {product_info.get('product_name', 'N/A')}")
                        print(f"   投诉类型: {product_info.get('complaint_type', 'N/A')}")
                        
                        root_cause = complaint_data.get('root_cause_analysis', {})
                        causes = root_cause.get('probable_causes', [])
                        print(f"   根本原因数量: {len(causes)}")
                    
                    if solution_data:
                        solutions = solution_data.get('solutions', [])
                        print(f"   解决方案数量: {len(solutions)}")
                        
                        prevention_measures = solution_data.get('prevention_measures', [])
                        print(f"   预防措施数量: {len(prevention_measures)}")
                    
                    print("\n🎉 垂直深度学习模型处理成功!")
                    
                except Exception as e:
                    print(f"❌ 处理失败: {str(e)}")
                    import traceback
                    traceback.print_exc()
            else:
                print("❌ 文件内容为空")
        else:
            print("❌ 未找到PDF文件")
    else:
        print("❌ 知识库中没有文件")

def test_direct_file_processing():
    """测试直接文件处理"""
    print("\n=== 测试直接文件处理 ===")
    
    # 创建一个测试内容
    test_content = """
    CUSTOMER COMPLAINT INVESTIGATION REPORT
    GEN-CAPA-003-02K (01DEC2019)
    
    Page 1 of 8
    
    A) Product and Customer Information
    Date Complaint Received: 31-Jan-2023
    Product Name: Test Product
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
    
    print("测试内容长度:", len(test_content))
    
    try:
        processor = PDFProcessor()
        
        # 处理投诉内容
        print("1. 解析投诉内容...")
        complaint_data = processor.parse_complaint_with_llm(test_content)
        print("   ✓ 投诉内容解析完成")
        
        # 生成解决方案
        print("2. 生成解决方案...")
        solution_data = processor.generate_solution_with_llm(complaint_data)
        print("   ✓ 解决方案生成完成")
        
        # 显示结果
        print("\n处理结果:")
        print("投诉数据:", complaint_data)
        print("解决方案数据:", solution_data)
        
        print("\n🎉 直接文件处理成功!")
        
    except Exception as e:
        print(f"❌ 直接文件处理失败: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_file_upload_and_processing()
    test_direct_file_processing()
    print("\n=== 测试完成 ===")