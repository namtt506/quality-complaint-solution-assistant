import PyPDF2
from io import BytesIO
import re

def fix_pdf_encoding(text):
    """修复PDF编码问题"""
    if not text:
        return text
    
    # 如果文本看起来像是乱码，尝试重新编码
    if contains_garbled_text(text):
        # 尝试不同的解码方式
        try:
            # 如果是bytes类型，尝试不同的解码
            if isinstance(text, bytes):
                # 尝试UTF-8
                try:
                    return text.decode('utf-8')
                except:
                    # 尝试GBK
                    try:
                        return text.decode('gbk')
                    except:
                        # 尝试Latin1
                        try:
                            return text.decode('latin1')
                        except:
                            return str(text)
            else:
                # 对于字符串，尝试重新编码
                try:
                    # 转换为bytes再重新解码
                    byte_text = text.encode('latin1')
                    return byte_text.decode('utf-8')
                except:
                    return text
        except:
            return text
    else:
        return str(text)

def contains_garbled_text(text):
    """检查文本是否包含乱码"""
    if not text:
        return False
    
    # 检查乱码字符的比例
    total_chars = min(len(str(text)), 100)  # 只检查前100个字符
    if total_chars == 0:
        return False
    
    garbled_chars = 0
    for i in range(total_chars):
        char = str(text)[i]
        # 检查是否是乱码字符（如 "Ã¥Â®Â¢" 这样的字符）
        if ord(char) > 127 and not ('\u4e00' <= char <= '\u9fff'):
            garbled_chars += 1
    
    # 如果乱码字符超过30%，则认为是乱码
    return (garbled_chars / total_chars) > 0.3

def clean_text(text):
    """清理文本中的特殊字符"""
    if not text:
        return text
    
    # 移除明显的乱码字符模式
    # 例如：Ã¥Â®Â¢ (乱码的中文字符)
    text = re.sub(r'[^\x20-\x7E\u4e00-\u9fff\n\r\t，。！？；：""''（）【】《》、\-]', '', text)
    
    # 移除多余的空白字符
    text = re.sub(r'\s+', ' ', text)
    
    # 移除开头和结尾的空白字符
    text = text.strip()
    
    return text

def extract_text_from_pdf_enhanced(file_path):
    """增强的PDF文本提取函数"""
    try:
        with open(file_path, 'rb') as file:
            file_bytes = file.read()
            pdf_reader = PyPDF2.PdfReader(BytesIO(file_bytes))
            text = ""
            
            print(f"PDF文件包含 {len(pdf_reader.pages)} 页")
            
            # 提取所有页面的文本
            for page_num, page in enumerate(pdf_reader.pages):
                try:
                    # 尝试提取文本（使用兼容的参数）
                    page_text = page.extract_text()
                    
                    if page_text:
                        # 修复编码问题
                        page_text = fix_pdf_encoding(page_text)
                        # 清理文本中的特殊字符
                        page_text = clean_text(page_text)
                        text += str(page_text) + "\n"
                        print(f"第{page_num + 1}页提取字符数: {len(page_text)}")
                    else:
                        # 如果页面没有文本内容，添加一个占位符
                        text += f"[第{page_num + 1}页: 无可提取文本内容]\n"
                        print(f"第{page_num + 1}页: 无可提取文本内容")
                except Exception as page_error:
                    text += f"[第{page_num + 1}页提取错误: {str(page_error)}]\n"
                    print(f"第{page_num + 1}页提取错误: {str(page_error)}")
            
            # 检查是否提取到内容
            if not text.strip():
                print("警告：未提取到任何文本内容")
                
            return text
    except Exception as e:
        raise Exception(f"PDF文本提取失败: {str(e)}")

def main():
    print("增强版PDF内容提取测试工具")
    
    # 测试现有的PDF文件
    pdf_files = ["test_complaint.pdf", "test_complaint_1.pdf", "test_complaint_2.pdf"]
    
    for pdf_file in pdf_files:
        try:
            print(f"\n测试PDF文件: {pdf_file}")
            if os.path.exists(pdf_file):
                content = extract_text_from_pdf_enhanced(pdf_file)
                
                # 显示统计信息
                print(f"总字符数: {len(content)}")
                print(f"总行数: {len(content.splitlines())}")
                
                # 显示内容预览（增加预览长度）
                print("内容预览:")
                preview_content = content[:8000] + ("..." if len(content) > 8000 else "")  # 增加到8000字符
                print(preview_content)
                
                # 检查特定内容
                print("内容检查:")
                keywords = ["Corrective", "Preventive", "Root Cause", "Evaluation", "措施", "分析"]
                for keyword in keywords:
                    if keyword in content:
                        print(f"  找到 '{keyword}' 内容")
                    else:
                        print(f"  未找到 '{keyword}' 内容")
            else:
                print(f"文件 {pdf_file} 不存在")
        except Exception as e:
            print(f"处理失败: {str(e)}")

if __name__ == "__main__":
    import os
    main()