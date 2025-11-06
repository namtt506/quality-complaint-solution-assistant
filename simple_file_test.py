import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from pdf_processor import PDFProcessor

def simple_test():
    """简单测试"""
    print("=== 简单文件处理测试 ===")
    
    # 创建一个简短的测试内容
    test_content = """
    CUSTOMER COMPLAINT INVESTIGATION REPORT
    
    A) Product and Customer Information
    Product Name: Test Product
    Complaint Type: Quality Issue
    
    B) Problem Description
    Event Description: Customer reported color variation.
    
    D) Root Cause Analysis
    Probable Causes:
    1. Material issue
    2. Process deviation
    """
    
    print("测试内容长度:", len(test_content))
    
    try:
        processor = PDFProcessor()
        
        # 快速测试解析功能
        print("测试解析功能...")
        result = processor.parse_complaint_with_llm(test_content)
        print("✓ 解析成功")
        print("结果类型:", type(result))
        
        if result:
            print("结果键:", list(result.keys()))
            
        print("\n🎉 简单测试完成!")
        
    except Exception as e:
        print(f"❌ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    simple_test()