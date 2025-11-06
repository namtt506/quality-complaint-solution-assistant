import PyPDF2
from io import BytesIO

def fix_pdf_encoding(file_bytes):
    """修复PDF编码问题"""
    try:
        # 尝试不同的编码方式提取文本
        pdf_reader = PyPDF2.PdfReader(BytesIO(file_bytes))
        text = ""
        
        for page_num, page in enumerate(pdf_reader.pages):
            try:
                # 方法1: 直接提取
                page_text = page.extract_text()
                
                # 如果直接提取的结果包含乱码，尝试其他方法
                if contains_garbled_text(page_text):
                    # 方法2: 使用不同的参数
                    try:
                        page_text = page.extract_text(extraction_mode="layout")
                    except:
                        pass
                        
                    # 方法3: 手动解码
                    if contains_garbled_text(page_text):
                        try:
                            # 尝试UTF-8解码
                            if isinstance(page_text, bytes):
                                page_text = page_text.decode('utf-8')
                        except:
                            try:
                                # 尝试GBK解码
                                if isinstance(page_text, bytes):
                                    page_text = page_text.decode('gbk')
                            except:
                                try:
                                    # 尝试Latin1解码
                                    if isinstance(page_text, bytes):
                                        page_text = page_text.decode('latin1')
                                except:
                                    pass
                
                if page_text:
                    # 清理文本
                    page_text = clean_text(str(page_text))
                    text += page_text + "\n"
                else:
                    text += f"[第{page_num + 1}页: 无可提取文本内容]\n"
                    
            except Exception as e:
                text += f"[第{page_num + 1}页提取错误: {str(e)}]\n"
        
        return text
    except Exception as e:
        return f"[PDF处理失败: {str(e)}]"

def contains_garbled_text(text):
    """检查文本是否包含乱码"""
    if not text:
        return False
    
    # 检查乱码字符的比例
    total_chars = min(len(text), 100)  # 只检查前100个字符
    if total_chars == 0:
        return False
    
    garbled_chars = 0
    for i in range(total_chars):
        char = text[i]
        # 检查是否是乱码字符（如 "Ã¥Â®Â¢" 这样的字符）
        if ord(char) > 127 and not ('\u4e00' <= char <= '\u9fff'):
            garbled_chars += 1
    
    # 如果乱码字符超过30%，则认为是乱码
    return (garbled_chars / total_chars) > 0.3

def clean_text(text):
    """清理文本中的特殊字符"""
    if not text:
        return text
    
    import re
    
    # 移除明显的乱码字符模式
    text = re.sub(r'[^\x20-\x7E\u4e00-\u9fff\n\r\t，。！？；：""''（）【】《》、\-]', '', text)
    
    # 移除多余的空白字符
    text = re.sub(r'\s+', ' ', text)
    
    # 移除开头和结尾的空白字符
    text = text.strip()
    
    return text

def test_fix():
    """测试修复功能"""
    # 测试现有的PDF文件
    try:
        with open("test_complaint.pdf", "rb") as f:
            file_bytes = f.read()
            
        print("原始PDF处理结果:")
        pdf_reader = PyPDF2.PdfReader(BytesIO(file_bytes))
        original_text = ""
        for page in pdf_reader.pages:
            original_text += page.extract_text() + "\n"
        print(original_text[:200])
        
        print("\n修复后的结果:")
        fixed_text = fix_pdf_encoding(file_bytes)
        print(fixed_text[:200])
        
    except Exception as e:
        print(f"测试失败: {str(e)}")

if __name__ == "__main__":
    test_fix()