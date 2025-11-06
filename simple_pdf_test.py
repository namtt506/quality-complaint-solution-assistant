import PyPDF2
from io import BytesIO
import os

def test_pdf_extraction(pdf_file_path):
    """测试PDF提取功能"""
    try:
        with open(pdf_file_path, 'rb') as file:
            file_bytes = file.read()
            pdf_reader = PyPDF2.PdfReader(BytesIO(file_bytes))
            text = ""
            
            print(f"PDF文件包含 {len(pdf_reader.pages)} 页")
            
            for page_num, page in enumerate(pdf_reader.pages):
                try:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
                        print(f"第{page_num + 1}页提取字符数: {len(page_text)}")
                    else:
                        print(f"第{page_num + 1}页: 无可提取文本内容")
                except Exception as e:
                    print(f"第{page_num + 1}页提取错误: {str(e)}")
            
            print(f"\n总字符数: {len(text)}")
            print(f"总行数: {len(text.splitlines())}")
            
            # 检查特定关键词
            keywords = ["Corrective", "Preventive", "Root Cause", "Evaluation"]
            for keyword in keywords:
                if keyword in text:
                    print(f"找到 '{keyword}' 内容")
                else:
                    print(f"未找到 '{keyword}' 内容")
            
            return text
    except Exception as e:
        print(f"PDF处理失败: {str(e)}")
        return None

if __name__ == "__main__":
    # 测试PDF文件路径
    pdf_path = "test_complaint.pdf"
    print(f"测试PDF文件: {pdf_path}")
    
    if os.path.exists(pdf_path):
        content = test_pdf_extraction(pdf_path)
        if content:
            print("\n内容预览:")
            print(content[:1000] + ("..." if len(content) > 1000 else ""))
    else:
        print(f"文件 {pdf_path} 不存在")