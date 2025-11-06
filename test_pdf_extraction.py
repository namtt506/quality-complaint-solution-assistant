import streamlit as st
import PyPDF2
from io import BytesIO
import os

def extract_text_from_pdf_improved(uploaded_file) -> str:
    """改进的PDF文本提取函数"""
    try:
        # 重置文件指针到开始位置
        uploaded_file.seek(0)
        # 读取上传的文件内容
        file_bytes = uploaded_file.read()
        pdf_reader = PyPDF2.PdfReader(BytesIO(file_bytes))
        text = ""
        
        st.write(f"PDF文件包含 {len(pdf_reader.pages)} 页")
        
        # 提取所有页面的文本
        for page_num, page in enumerate(pdf_reader.pages):
            try:
                page_text = page.extract_text()
                if page_text:
                    # 清理文本中的特殊字符
                    page_text = clean_text(page_text)
                    text += page_text + "\n"
                    st.write(f"第{page_num + 1}页提取字符数: {len(page_text)}")
                else:
                    # 如果页面没有文本内容，添加一个占位符
                    text += f"[第{page_num + 1}页: 无可提取文本内容]\n"
                    st.write(f"第{page_num + 1}页: 无可提取文本内容")
            except Exception as page_error:
                text += f"[第{page_num + 1}页提取错误: {str(page_error)}]\n"
                st.write(f"第{page_num + 1}页提取错误: {str(page_error)}")
        
        # 检查是否提取到内容
        if not text.strip():
            st.warning("警告：未提取到任何文本内容")
            
        return text
    except Exception as e:
        raise Exception(f"PDF文本提取失败: {str(e)}")

def clean_text(text: str) -> str:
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

def main():
    st.title("PDF内容提取测试工具")
    
    uploaded_file = st.file_uploader("上传PDF文件进行测试", type=["pdf"])
    
    if uploaded_file is not None:
        st.write(f"文件名: {uploaded_file.name}")
        st.write(f"文件大小: {uploaded_file.size} bytes")
        
        try:
            with st.spinner("正在提取PDF文本内容..."):
                text_content = extract_text_from_pdf_improved(uploaded_file)
            
            st.success("PDF文本提取完成！")
            
            # 显示统计信息
            st.write(f"总字符数: {len(text_content)}")
            st.write(f"总行数: {len(text_content.splitlines())}")
            
            # 显示内容预览
            st.subheader("内容预览")
            preview_content = text_content[:2000] + ("..." if len(text_content) > 2000 else "")
            st.text_area("提取的文本内容", preview_content, height=300)
            
            # 检查特定内容
            st.subheader("内容检查")
            if "Corrective" in text_content:
                st.success("找到 'Corrective' 内容")
            else:
                st.warning("未找到 'Corrective' 内容")
                
            if "Preventive" in text_content:
                st.success("找到 'Preventive' 内容")
            else:
                st.warning("未找到 'Preventive' 内容")
                
            if "Root Cause" in text_content:
                st.success("找到 'Root Cause' 内容")
            else:
                st.warning("未找到 'Root Cause' 内容")
            
        except Exception as e:
            st.error(f"处理失败: {str(e)}")

if __name__ == "__main__":
    main()