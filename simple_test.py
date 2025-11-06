import PyPDF2
from io import BytesIO

def test_pdf_extraction():
    """测试PDF文本提取"""
    try:
        # 测试从文件提取
        with open("test_complaint.pdf", 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            print("从文件提取的文本:")
            print(text)
            print(f"文本长度: {len(text)} 字符")
        
        # 测试从上传文件对象提取
        with open("test_complaint.pdf", 'rb') as file:
            file_bytes = file.read()
            pdf_reader = PyPDF2.PdfReader(BytesIO(file_bytes))
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            print("\n从上传对象提取的文本:")
            print(text)
            print(f"文本长度: {len(text)} 字符")
            
    except Exception as e:
        print(f"PDF文本提取失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_pdf_extraction()