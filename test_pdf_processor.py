import os
from pdf_processor import PDFProcessor

def test_pdf_processor():
    """测试PDF处理器"""
    # 初始化PDF处理器，使用用户提供的API密钥
    api_key = "sk-b0210e0d9dd54654affd0c0e14dc59ac"
    processor = PDFProcessor(api_key=api_key)
    
    print("PDF处理器初始化完成")
    print(f"使用模拟模式: {processor.use_simulation}")
    print(f"API密钥: {api_key[:10]}...{api_key[-5:]}")
    
    # 测试PDF文本提取
    try:
        pdf_text = processor.extract_text_from_pdf("test_complaint.pdf")
        print("PDF文本提取成功:")
        print(f"文本长度: {len(pdf_text)} 字符")
        print("前200个字符:")
        print(pdf_text[:200])
        
        # 测试投诉解析
        print("\n正在解析投诉内容...")
        complaint_data = processor.parse_complaint_with_llm(pdf_text)
        print("投诉解析完成:")
        print(complaint_data)
        
        # 测试解决方案生成
        print("\n正在生成解决方案...")
        solution_data = processor.generate_solution_with_llm(complaint_data)
        print("解决方案生成完成:")
        print(solution_data)
        
    except Exception as e:
        print(f"处理过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_pdf_processor()