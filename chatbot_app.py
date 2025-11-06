import streamlit as st
import openai
import json
import time
from io import BytesIO
import PyPDF2
import pandas as pd
from pdf_processor import PDFProcessor
from knowledge_base import KnowledgeBase
from innovative_solution_generator import InnovativeSolutionGenerator

# 设置页面配置
st.set_page_config(
    page_title="智能客户投诉解决方案助手",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS样式
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #4CAF50;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2196F3;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .card {
        border: 1px solid #e0e0e0;
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        display: flex;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 5px solid #2196F3;
    }
    .assistant-message {
        background-color: #f5f5f5;
        border-left: 5px solid #4CAF50;
    }
    .file-info {
        background-color: #fff8e1;
        border-left: 5px solid #FF9800;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    .solution-card {
        border-left: 5px solid #4CAF50;
        padding: 1rem;
        margin-bottom: 1rem;
        background-color: #fafafa;
    }
    .kb-stats {
        background-color: #e8f5e9;
        border-left: 5px solid #4CAF50;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    .upload-success {
        background-color: #e8f5e9;
        border-left: 5px solid #4CAF50;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    .upload-error {
        background-color: #ffebee;
        border-left: 5px solid #F44336;
        padding: 1rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# 设置DeepSeek API
openai.api_key = "sk-b0210e0d9dd54654affd0c0e14dc59ac"
openai.api_base = "https://api.deepseek.com/v1"

# 初始化知识库
if 'knowledge_base' not in st.session_state:
    st.session_state.knowledge_base = KnowledgeBase()

# 初始化会话状态
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'uploaded_file_content' not in st.session_state:
    st.session_state.uploaded_file_content = ""
if 'complaint_data' not in st.session_state:
    st.session_state.complaint_data = None
if 'solution_data' not in st.session_state:
    st.session_state.solution_data = None
if 'innovative_solutions' not in st.session_state:
    st.session_state.innovative_solutions = None

def extract_text_from_pdf(uploaded_file) -> str:
    """从上传的PDF文件中提取文本"""
    try:
        # 重置文件指针到开始位置
        uploaded_file.seek(0)
        # 读取上传的文件内容
        file_bytes = uploaded_file.read()
        pdf_reader = PyPDF2.PdfReader(BytesIO(file_bytes))
        text = ""
        for page_num, page in enumerate(pdf_reader.pages):
            try:
                page_text = page.extract_text()
                if page_text:
                    # 修复编码问题
                    page_text = fix_pdf_encoding(page_text)
                    # 清理文本中的特殊字符
                    page_text = clean_text_content(str(page_text))
                    text += page_text + "\n"
                else:
                    # 如果页面没有文本内容，添加一个占位符
                    text += f"[第{page_num + 1}页: 无可提取文本内容]\n"
            except Exception as page_error:
                text += f"[第{page_num + 1}页提取错误: {str(page_error)}]\n"
        
        # 检查是否提取到内容
        if not text.strip():
            raise Exception("PDF文件中未提取到任何文本内容")
            
        return text
    except Exception as e:
        raise Exception(f"PDF文本提取失败: {str(e)}")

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

def search_knowledge_base(query: str) -> str:
    """
    搜索知识库并返回相关信息
    
    Args:
        query: 搜索查询
        
    Returns:
        相关信息的文本描述
    """
    try:
        # 首先尝试基于内容的精确搜索
        content_matches = st.session_state.knowledge_base.search_files_by_content(query)
        
        if content_matches:
            # 构建详细的上下文信息
            context = f"在知识库中找到 {len(content_matches)} 个包含相关内容的文件：\n\n"
            
            # 限制最多显示3个相关记录，但提供更完整的内容
            for i, file in enumerate(content_matches[:3], 1):
                context += f"{i}. 文件名: {file['filename']}\n"
                context += f"   上传时间: {file['upload_time']}\n"
                if file['tags']:
                    context += f"   标签: {', '.join(file['tags'])}\n"
                context += f"   匹配次数: {file['match_count']}\n"
                
                # 对于用户询问的特定内容，获取完整部分
                if "Root Cause Identification" in query or "Evaluation" in query:
                    file_detail = st.session_state.knowledge_base.get_file_by_id(file['id'])
                    if file_detail and file_detail['content']:
                        content = file_detail['content']
                        
                        # 查找Root Cause Identification & Evaluation部分
                        section_start = content.find("Root Cause Identification & Evaluation")
                        if section_start != -1:
                            # 查找该部分的结束位置
                            end_patterns = [
                                "\n\nF) Corrective",
                                "\n\nF) Preventive", 
                                "\n\nF) ",
                                "\n\nG) ",
                                "\n\nH) "
                            ]
                            
                            end_pos = len(content)  # 默认到文件末尾
                            for pattern in end_patterns:
                                pattern_pos = content.find(pattern, section_start + 50)
                                if pattern_pos != -1 and pattern_pos < end_pos:
                                    end_pos = pattern_pos
                            
                            # 提取完整部分
                            complete_section = content[section_start:end_pos]
                            # 清理内容
                            clean_section = clean_text_content(complete_section)
                            context += f"   完整的Root Cause Identification & Evaluation部分:\n{clean_section}\n\n"
                        else:
                            # 如果没有找到完整部分，仍然显示匹配的上下文
                            if file['matches']:
                                context += "   相关内容片段:\n"
                                for j, match in enumerate(file['matches'][:3], 1):
                                    clean_context = clean_text_content(match['context'])
                                    context += f"     片段 {j}: ...{clean_context}...\n"
                else:
                    # 添加匹配的上下文
                    if file['matches']:
                        context += "   相关内容片段:\n"
                        for j, match in enumerate(file['matches'][:3], 1):  # 增加到3个匹配
                            # 清理匹配的上下文
                            clean_context = clean_text_content(match['context'])
                            context += f"     片段 {j}: ...{clean_context}...\n"
                context += "\n"
            
            return context
        else:
            # 如果没有精确匹配，使用原有的搜索方法
            files = st.session_state.knowledge_base.search_files(query)
            
            if not files:
                # 尝试分解查询进行搜索
                search_terms = query.replace("的", " ").replace("和", " ").replace("与", " ").split()
                if len(search_terms) > 1:
                    # 对每个术语进行搜索并合并结果
                    all_files = []
                    seen_ids = set()
                    for term in search_terms:
                        term_files = st.session_state.knowledge_base.search_files(term)
                        for file in term_files:
                            if file['id'] not in seen_ids:
                                all_files.append(file)
                                seen_ids.add(file['id'])
                    
                    if all_files:
                        files = all_files
                        # 重新排序，优先显示匹配术语更多的文件
                        files.sort(key=lambda x: sum(1 for term in search_terms if term.lower() in 
                                                   (st.session_state.knowledge_base.get_file_by_id(x['id'])['filename'] + 
                                                    st.session_state.knowledge_base.get_file_by_id(x['id'])['content']).lower()), 
                                   reverse=True)
            
            if not files:
                return "在知识库中未找到相关的历史投诉记录。"
            
            # 构建上下文信息，包含文件的具体内容
            context = f"根据知识库搜索到 {len(files)} 个相关的历史投诉记录：\n\n"
            
            # 限制最多显示5个相关记录
            for i, file in enumerate(files[:5], 1):
                # 获取文件的详细信息，包括内容
                file_detail = st.session_state.knowledge_base.get_file_by_id(file['id'])
                
                context += f"{i}. 文件名: {file_detail['filename']}\n"
                context += f"   上传时间: {file_detail['upload_time']}\n"
                if file_detail['tags']:
                    context += f"   标签: {', '.join(file_detail['tags'])}\n"
                
                # 添加文件内容的前3000个字符作为上下文（增加字符数）
                if file_detail['content']:
                    # 清理内容中的乱码
                    clean_content = clean_text_content(file_detail['content'])
                    content_preview = clean_content[:3000]
                    if len(clean_content) > 3000:
                        content_preview += "..."
                    context += f"   内容摘要: {content_preview}\n"
                context += "\n"
            
            return context
    except Exception as e:
        return f"搜索知识库时出现错误: {str(e)}"

def get_ai_response(prompt: str, context: str = "") -> str:
    """获取AI响应"""
    try:
        # 构建更严格的系统提示词，提高回答可靠性
        system_prompt = """你是一个专业的客户投诉处理助手，能够帮助分析投诉内容并提供解决方案建议。请用中文回答。
        
回答要求：
1. 严格基于提供的上下文信息回答问题
2. 如果上下文信息不足以回答问题，请明确说明
3. 不要编造或推测未在上下文中提及的信息
4. 回答应简洁明了，避免过度自由发挥
5. 如果涉及具体文件内容，请引用相关文件名和内容片段
6. 当用户询问特定文件的特定内容时，应直接引用相关内容而不是泛泛而谈
7. 对于技术性问题，应提供具体的技术细节和数据
8. 如果上下文提供了完整的技术内容，请完整引用相关部分而不是截断
9. 当提供根因分析或评估内容时，应提供完整的分析过程和结论
10. 当用户询问创新解决方案时，应结合上下文信息提供有创意但可行的建议
11. 对于创新性问题，可以适当发挥，但必须基于已有的技术背景和行业实践
12. 注意对话历史，理解用户在连续对话中的意图和上下文关系
13. 如果用户的问题与之前的对话相关，请参考之前的对话内容进行回答"""
        
        if context:
            system_prompt += f"\n\n相关上下文信息：{context}"
        
        response = openai.ChatCompletion.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,  # 适度增加温度以支持创新性回答
            max_tokens=2000   # 增加最大token数以提供更详细的回答
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"抱歉，我无法处理您的请求: {str(e)}"

def process_complaint_with_vertical_model(pdf_text: str) -> dict:
    """使用垂直深度学习大模型处理投诉"""
    try:
        # 初始化PDF处理器
        processor = PDFProcessor()
        
        # 解析投诉内容
        with st.spinner("正在使用垂直深度学习模型分析投诉内容..."):
            complaint_data = processor.parse_complaint_with_llm(pdf_text)
        
        # 生成解决方案
        with st.spinner("正在使用垂直深度学习模型生成解决方案..."):
            solution_data = processor.generate_solution_with_llm(complaint_data)
        
        # 如果有上传的文件，将解析数据保存到知识库
        if st.session_state.get('uploaded_file_content') and st.session_state.get('uploaded_file_name'):
            try:
                # 查找对应的文件ID
                all_files = st.session_state.knowledge_base.list_all_files()
                target_file = None
                for file in all_files:
                    if file['filename'] == st.session_state.uploaded_file_name:
                        target_file = file
                        break
                
                if target_file:
                    # 更新文件的解析数据
                    full_data = {
                        "complaint_data": complaint_data,
                        "solution_data": solution_data
                    }
                    st.session_state.knowledge_base.update_parsed_data(target_file['id'], full_data)
                    st.success(f"已将解析数据保存到知识库文件 {target_file['filename']}")
            except Exception as e:
                st.warning(f"保存解析数据到知识库时出错: {str(e)}")
        
        return {
            "complaint_data": complaint_data,
            "solution_data": solution_data
        }
    except Exception as e:
        return {
            "error": f"垂直深度学习模型处理失败: {str(e)}"
        }

def clean_text_content(text: str) -> str:
    """
    清理文本内容，移除乱码和特殊字符
    
    Args:
        text: 原始文本
        
    Returns:
        清理后的文本
    """
    if not text:
        return text
    
    import re
    
    # 移除明显的乱码字符模式
    # 例如：Ã¥Â®Â¢ (乱码的中文字符)
    text = re.sub(r'[^\x20-\x7E\u4e00-\u9fff\n\r\t，。！？；：""''（）【】《》、\-]', '', text)
    
    # 移除多余的空白字符
    text = re.sub(r'\s+', ' ', text)
    
    # 移除开头和结尾的空白字符
    text = text.strip()
    
    return text

def main():
    """主函数"""
    # 页面标题
    st.markdown("<h1 class='main-header'>🤖 智能客户投诉解决方案助手</h1>", unsafe_allow_html=True)
    
    # 显示知识库统计信息
    kb_stats = st.session_state.knowledge_base.get_statistics()
    st.markdown(f"""
    <div class="kb-stats">
        <h3>📚 知识库统计</h3>
        <p>总文件数: {kb_stats['total_files']} | 总大小: {kb_stats['total_size']//1024//1024} MB</p>
    </div>
    """, unsafe_allow_html=True)
    
    # 说明文字
    st.markdown("""
    <div class="card">
        <h3>👋 欢迎使用智能客户投诉解决方案助手</h3>
        <p>本系统提供多种处理方式：</p>
        <ul>
            <li><strong>💬 聊天机器人模式</strong>：与DeepSeek AI助手对话，获得即时帮助</li>
            <li><strong>🧠 垂直深度学习模型</strong>：上传客户投诉PDF文件，由专业模型生成解决方案</li>
            <li><strong>📚 知识库管理</strong>：上传和管理历史投诉文件，支持检索和模型训练</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # 侧边栏
    st.sidebar.title("⚙️ 功能选项")
    mode = st.sidebar.radio(
        "选择处理模式",
        ["💬 聊天机器人", "📄 文件处理", "📚 知识库管理", "📋 历史记录"]
    )
    
    if mode == "💬 聊天机器人":
        show_chatbot_interface()
    elif mode == "📄 文件处理":
        show_file_processing_interface()
    elif mode == "📚 知识库管理":
        show_knowledge_base_interface()
    elif mode == "📋 历史记录":
        show_history_interface()

def show_chatbot_interface():
    """显示聊天机器人界面"""
    st.markdown("<h2 class='sub-header'>💬 聊天机器人模式</h2>", unsafe_allow_html=True)
    
    # 添加文件上传功能
    st.markdown("<h3 class='sub-header'>📎 上传文件与AI交流</h3>", unsafe_allow_html=True)
    uploaded_file = st.file_uploader("上传文件与AI交流（支持PDF、TXT等格式）", type=["pdf", "txt"], key="chat_file_uploader")
    
    # 存储上传的文件内容
    if 'chat_uploaded_file_content' not in st.session_state:
        st.session_state.chat_uploaded_file_content = ""
    if 'chat_uploaded_file_name' not in st.session_state:
        st.session_state.chat_uploaded_file_name = ""
    
    # 处理上传的文件
    if uploaded_file is not None:
        try:
            file_name = uploaded_file.name
            file_type = file_name.split('.')[-1].lower()
            
            # 显示文件信息
            st.markdown(f"""
            <div class="file-info">
                <h4>📁 已上传文件</h4>
                <p><strong>文件名:</strong> {file_name}</p>
                <p><strong>文件大小:</strong> {uploaded_file.size} bytes</p>
                <p><strong>文件类型:</strong> {file_type}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # 提取文件内容
            if file_type == "pdf":
                file_content = extract_text_from_pdf(uploaded_file)
            else:
                # 对于文本文件，直接读取内容
                uploaded_file.seek(0)  # 重置文件指针
                file_content = uploaded_file.read().decode('utf-8')
            
            # 检查文件内容完整性
            if not file_content.strip():
                st.warning("警告：提取的文件内容为空或不完整，可能影响后续处理效果")
            elif len(file_content.strip()) < 100:  # 如果内容少于100字符
                st.warning(f"警告：提取的文件内容较短（{len(file_content.strip())}字符），可能不完整")
            
            # 保存文件内容到会话状态
            st.session_state.chat_uploaded_file_content = file_content
            st.session_state.chat_uploaded_file_name = file_name
            
            # 显示文件内容预览（增加预览长度）
            with st.expander("📄 文件内容预览"):
                preview_content = file_content[:5000] + ("..." if len(file_content) > 5000 else "")  # 增加到5000字符
                st.text_area("文件内容", preview_content, height=300)
                
                # 显示内容统计信息
                st.markdown(f"**内容统计:** 字符数: {len(file_content)}, 行数: {len(file_content.splitlines())}")
            
            # 添加使用垂直深度学习模型处理的按钮
            if st.button("🧠 使用垂直深度学习模型处理此文件"):
                with st.spinner("正在使用垂直深度学习模型处理文件..."):
                    try:
                        result = process_complaint_with_vertical_model(file_content)
                        
                        if "error" in result:
                            st.error(f"处理失败: {result['error']}")
                        else:
                            # 保存处理结果到会话状态
                            st.session_state.complaint_data = result["complaint_data"]
                            st.session_state.solution_data = result["solution_data"]
                            
                            # 显示成功消息
                            st.success("文件处理完成！处理结果已保存，您可以在聊天中询问相关问题。")
                            
                            # 可选：自动添加一条消息到聊天历史
                            result_summary = f"已使用垂直深度学习模型处理文件 '{file_name}'。"
                            if result["complaint_data"]:
                                product_info = result["complaint_data"].get('product_and_customer_info', {})
                                result_summary += f" 产品: {product_info.get('product_name', 'N/A')}, 类型: {product_info.get('complaint_type', 'N/A')}"
                            
                            st.session_state.messages.append({
                                "role": "assistant", 
                                "content": result_summary
                            })
                    except Exception as e:
                        st.error(f"处理过程中出现错误: {str(e)}")
                
        except Exception as e:
            st.error(f"文件处理失败: {str(e)}")
    
    # 显示聊天历史
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # 用户输入
    if prompt := st.chat_input("请输入您的问题..."):
        # 添加用户消息到历史
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # 构建上下文信息
        context = ""
        
        # 添加对话历史作为上下文
        conversation_history = ""
        if len(st.session_state.messages) > 1:
            # 获取最近的几轮对话作为上下文
            recent_messages = st.session_state.messages[-6:]  # 获取最近3轮对话（每轮包含用户和助手的消息）
            for msg in recent_messages[:-1]:  # 不包括当前用户消息
                role = "用户" if msg["role"] == "user" else "助手"
                conversation_history += f"{role}: {msg['content']}\n"
        
        if conversation_history:
            context += f"对话历史:\n{conversation_history}\n\n"
        
        # 搜索知识库获取上下文
        with st.spinner("正在搜索相关历史记录..."):
            kb_context = search_knowledge_base(prompt)
            if kb_context and "未找到相关的历史投诉记录" not in kb_context:
                context += f"知识库相关信息：\n{kb_context}\n\n"
        
        # 添加上传文件的内容作为上下文（增加上下文长度）
        if st.session_state.chat_uploaded_file_content:
            file_context = f"用户上传的文件 '{st.session_state.chat_uploaded_file_name}' 内容：\n"
            # 增加文件内容长度以提供更多上下文（从5000增加到10000字符）
            file_context += st.session_state.chat_uploaded_file_content[:10000]  # 增加到10000字符
            if len(st.session_state.chat_uploaded_file_content) > 10000:
                file_context += "..."
            context += file_context
        
        # 检查是否需要调用创新解决方案生成器
        innovative_solution_triggered = False
        # 增强关键词检测，包括上下文相关的创新请求
        innovation_keywords = ["创新", "创新方案", "新方案", "创新解决", "独特方案", "创造性", "新颖", "新方法", "新思路"]
        context_innovation_trigger = any(keyword in conversation_history.lower() for keyword in innovation_keywords)
        direct_innovation_trigger = any(keyword in prompt.lower() for keyword in innovation_keywords)
        
        if context_innovation_trigger or direct_innovation_trigger:
            # 如果用户询问创新解决方案，自动调用创新解决方案生成器
            if st.session_state.complaint_data or st.session_state.chat_uploaded_file_content:
                with st.spinner("正在生成创新解决方案..."):
                    try:
                        # 初始化创新解决方案生成器
                        innovator = InnovativeSolutionGenerator()
                        
                        # 获取投诉数据
                        complaint_data = st.session_state.complaint_data
                        if not complaint_data and st.session_state.chat_uploaded_file_content:
                            # 如果没有现成的投诉数据，从文件内容生成
                            processor = PDFProcessor()
                            complaint_data = processor.parse_complaint_with_llm(st.session_state.chat_uploaded_file_content)
                        
                        if complaint_data:
                            # 生成创新解决方案
                            innovative_solutions = innovator.generate_innovative_solutions(complaint_data, context)
                            
                            # 保存创新解决方案到会话状态
                            st.session_state.innovative_solutions = innovative_solutions
                            innovative_solution_triggered = True
                    except Exception as e:
                        st.warning(f"创新解决方案生成失败: {str(e)}")
        
        # 获取AI响应
        with st.chat_message("assistant"):
            with st.spinner("思考中..."):
                response = get_ai_response(prompt, context)
            st.markdown(response)
        
        # 如果触发了创新解决方案生成器，显示创新解决方案
        if innovative_solution_triggered and 'innovative_solutions' in st.session_state:
            with st.chat_message("assistant"):
                st.markdown("**💡 创新解决方案：**")
                        
                solutions = st.session_state.innovative_solutions.get('innovative_solutions', [])
                for i, solution in enumerate(solutions, 1):
                    with st.expander(f"方案 {i}: {solution.get('title', 'N/A')}"):
                        st.markdown(f"**描述:** {solution.get('description', 'N/A')}")
                        st.markdown("**创新点:**")
                        for point in solution.get('innovation_points', []):
                            st.markdown(f"- {point}")
                                
                        st.markdown("**实施步骤:**")
                        for step in solution.get('implementation_steps', []):
                            st.markdown(f"- {step}")
                                
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("预估成本", f"${solution.get('estimated_cost', 0)}")
                        with col2:
                            st.metric("预估时间", f"{solution.get('estimated_time_days', 0)} 天")
                        with col3:
                            st.metric("置信度", f"{solution.get('confidence', 0):.2f}")
                        with col4:
                            st.metric("预期收益", len(solution.get('benefits', [])))
                                
                        if solution.get('benefits'):
                            st.markdown("**预期收益:**")
                            for benefit in solution.get('benefits', []):
                                st.markdown(f"- {benefit}")
        
        # 添加AI响应到历史
        st.session_state.messages.append({"role": "assistant", "content": response})
        
        # 如果触发了创新解决方案生成器，也添加解决方案到历史
        if innovative_solution_triggered and 'innovative_solutions' in st.session_state:
            solution_summary = "已生成创新解决方案，请查看上方详细信息。"
            st.session_state.messages.append({"role": "assistant", "content": solution_summary})

def show_file_processing_interface():
    """显示文件处理界面"""
    st.markdown("<h2 class='sub-header'>📄 文件处理模式</h2>", unsafe_allow_html=True)
    
    # 文件上传
    uploaded_file = st.file_uploader("请上传客户投诉PDF文件", type="pdf")
    
    if uploaded_file is not None:
        # 保存文件名到会话状态
        st.session_state.uploaded_file_name = uploaded_file.name
        
        # 显示文件信息
        st.markdown(f"""
        <div class="file-info">
            <h4>📁 文件信息</h4>
            <p><strong>文件名:</strong> {uploaded_file.name}</p>
            <p><strong>文件大小:</strong> {uploaded_file.size} bytes</p>
        </div>
        """, unsafe_allow_html=True)
        
        # 提取PDF文本
        with st.spinner("正在提取PDF文本内容..."):
            try:
                pdf_text = extract_text_from_pdf(uploaded_file)
                st.session_state.uploaded_file_content = pdf_text
                
                with st.expander("📄 提取的PDF文本内容"):
                    st.text_area("PDF内容", pdf_text[:2000] + ("..." if len(pdf_text) > 2000 else ""), height=200)
                
                # 使用垂直深度学习模型处理
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("🚀 使用垂直深度学习模型处理"):
                        result = process_complaint_with_vertical_model(pdf_text)
                        
                        if "error" in result:
                            st.error(result["error"])
                        else:
                            st.session_state.complaint_data = result["complaint_data"]
                            st.session_state.solution_data = result["solution_data"]
                            st.success("处理完成！请查看下方结果。")
                
                with col2:
                    if st.button("💾 保存到知识库"):
                        # 保存文件到知识库
                        file_bytes = uploaded_file.getvalue()
                        result = st.session_state.knowledge_base.upload_file(
                            filename=uploaded_file.name,
                            file_bytes=file_bytes,
                            file_type="pdf",
                            tags=["客户投诉", "待处理"]
                        )
                        
                        if result["status"] == "success":
                            st.success(f"文件已保存到知识库 (ID: {result['file_id']})")
                        elif result["status"] == "duplicate":
                            st.info(result["message"])
                        else:
                            st.error("文件保存失败")
                        
            except Exception as e:
                st.error(f"文件处理失败: {str(e)}")
    
    # 显示处理结果
    if st.session_state.complaint_data and st.session_state.solution_data:
        st.markdown("<h3 class='sub-header'>✅ 处理结果</h3>", unsafe_allow_html=True)
        
        # 显示投诉分析
        st.markdown("<h4 class='sub-header'>🔍 投诉分析</h4>", unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("**📋 产品信息**")
            product_info = st.session_state.complaint_data.get('product_and_customer_info', {})
            st.write(f"**产品名称**: {product_info.get('product_name', 'N/A')}")
            st.write(f"**投诉类型**: {product_info.get('complaint_type', 'N/A')}")
            st.markdown("</div>", unsafe_allow_html=True)
        
        with col2:
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("**❗ 问题描述**")
            problem_desc = st.session_state.complaint_data.get('problem_description', {})
            st.write(f"**事件描述**: {problem_desc.get('event_description', 'N/A')}")
            st.write(f"**样品可用**: {'是' if problem_desc.get('sample_available', False) else '否'}")
            st.markdown("</div>", unsafe_allow_html=True)
        
        # 根本原因分析
        st.markdown("<h4 class='sub-header'>🧩 根本原因分析</h4>", unsafe_allow_html=True)
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        root_cause = st.session_state.complaint_data.get('root_cause_analysis', {})
        causes = root_cause.get('probable_causes', [])
        for i, cause in enumerate(causes, 1):
            st.markdown(f"{i}. {cause}")
        st.markdown("</div>", unsafe_allow_html=True)
        
        # 显示解决方案
        st.markdown("<h4 class='sub-header'>💡 推荐解决方案</h4>", unsafe_allow_html=True)
        solutions = st.session_state.solution_data.get('solutions', [])
        
        for i, solution in enumerate(solutions, 1):
            with st.expander(f"方案 {i}: {solution.get('description', 'N/A')} (置信度: {solution.get('confidence', 0):.2f})"):
                st.markdown("**具体措施:**")
                actions = solution.get('actions', [])
                for action in actions:
                    st.markdown(f"- {action}")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("预估成本", f"${solution.get('estimated_cost', 0)}")
                with col2:
                    st.metric("预估时间", f"{solution.get('estimated_time_days', 0)} 天")
                with col3:
                    st.metric("置信度", f"{solution.get('confidence', 0):.2f}")
        
        # 预防措施
        st.markdown("<h4 class='sub-header'>🛡️ 预防措施</h4>", unsafe_allow_html=True)
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        prevention_measures = st.session_state.solution_data.get('prevention_measures', [])
        for i, measure in enumerate(prevention_measures, 1):
            st.markdown(f"{i}. {measure}")
        st.markdown("</div>", unsafe_allow_html=True)

def show_knowledge_base_interface():
    """显示知识库管理界面"""
    st.markdown("<h2 class='sub-header'>📚 知识库管理</h2>", unsafe_allow_html=True)
    
    # 知识库统计
    kb_stats = st.session_state.knowledge_base.get_statistics()
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("总文件数", kb_stats["total_files"])
    with col2:
        st.metric("总大小", f"{kb_stats['total_size']//1024//1024} MB")
    with col3:
        st.metric("文件类型", len(kb_stats["file_types"]))
    
    # 添加标签页用于不同功能
    kb_tab = st.tabs(["📤 文件上传", "🔍 文件搜索", "📊 知识图谱可视化", "📋 所有文件"])
    
    # 文件上传标签
    with kb_tab[0]:
        # 单文件上传
        st.markdown("<h4>单文件上传</h4>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader("选择文件上传到知识库", type=["pdf"], key="kb_uploader_single")
        
        if uploaded_file is not None:
            # 文件信息
            st.markdown(f"""
            <div class="file-info">
                <h4>📁 文件信息</h4>
                <p><strong>文件名:</strong> {uploaded_file.name}</p>
                <p><strong>文件大小:</strong> {uploaded_file.size} bytes</p>
            </div>
            """, unsafe_allow_html=True)
            
            # 标签输入
            tags_input = st.text_input("输入标签（用逗号分隔）", "客户投诉,历史记录")
            tags = [tag.strip() for tag in tags_input.split(",")] if tags_input else []
            
            if st.button("💾 保存到知识库"):
                with st.spinner("正在保存文件到知识库..."):
                    try:
                        file_bytes = uploaded_file.getvalue()
                        result = st.session_state.knowledge_base.upload_file(
                            filename=uploaded_file.name,
                            file_bytes=file_bytes,
                            file_type="pdf",
                            tags=tags
                        )
                        
                        if result["status"] == "success":
                            st.success(f"文件已成功保存到知识库 (ID: {result['file_id']})")
                            # 刷新统计信息
                            kb_stats = st.session_state.knowledge_base.get_statistics()
                        elif result["status"] == "duplicate":
                            st.info(result["message"])
                        else:
                            st.error("文件保存失败")
                    except Exception as e:
                        st.error(f"保存失败: {str(e)}")
        
        # 多文件上传
        st.markdown("<h4>多文件上传</h4>", unsafe_allow_html=True)
        uploaded_files = st.file_uploader("选择多个文件上传到知识库", type=["pdf"], accept_multiple_files=True, key="kb_uploader_multiple")
        
        if uploaded_files:
            st.markdown(f"<div class='file-info'><p>已选择 {len(uploaded_files)} 个文件</p></div>", unsafe_allow_html=True)
            
            # 显示选中的文件列表
            st.markdown("<h5>选中的文件:</h5>", unsafe_allow_html=True)
            for i, file in enumerate(uploaded_files):
                st.markdown(f"{i+1}. {file.name} ({file.size} bytes)", unsafe_allow_html=True)
            
            # 通用标签输入
            common_tags_input = st.text_input("输入通用标签（用逗号分隔）", "客户投诉,批量上传")
            common_tags = [tag.strip() for tag in common_tags_input.split(",")] if common_tags_input else []
            
            if st.button("💾 批量保存到知识库"):
                with st.spinner("正在批量保存文件到知识库..."):
                    try:
                        # 准备文件数据
                        files_data = []
                        for file in uploaded_files:
                            files_data.append({
                                'filename': file.name,
                                'file_bytes': file.getvalue(),
                                'file_type': 'pdf',
                                'tags': common_tags
                            })
                        
                        # 批量上传
                        results = st.session_state.knowledge_base.upload_multiple_files(files_data, common_tags)
                        
                        # 显示结果
                        success_count = 0
                        duplicate_count = 0
                        error_count = 0
                        
                        for result in results:
                            if result["status"] == "success":
                                success_count += 1
                            elif result["status"] == "duplicate":
                                duplicate_count += 1
                            else:
                                error_count += 1
                        
                        st.markdown(f"""
                        <div class="upload-success">
                            <h4>批量上传完成</h4>
                            <p>成功: {success_count} 个文件</p>
                            <p>重复: {duplicate_count} 个文件</p>
                            <p>失败: {error_count} 个文件</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # 显示详细结果（如果有错误或重复）
                        if duplicate_count > 0 or error_count > 0:
                            with st.expander("详细结果"):
                                for result in results:
                                    if result["status"] != "success":
                                        if result["status"] == "duplicate":
                                            st.info(f"🔄 {result['filename']}: {result['message']}")
                                        else:
                                            st.error(f"❌ {result['filename']}: {result['message']}")
                        
                        # 刷新统计信息
                        kb_stats = st.session_state.knowledge_base.get_statistics()
                        
                    except Exception as e:
                        st.error(f"批量保存失败: {str(e)}")
    
    # 文件搜索标签
    with kb_tab[1]:
        search_query = st.text_input("输入搜索关键词")
        
        if search_query:
            with st.spinner("正在搜索..."):
                files = st.session_state.knowledge_base.search_files(search_query)
                
                if files:
                    st.markdown(f"**找到 {len(files)} 个匹配的文件:**")
                    for file in files:
                        with st.expander(f"📄 {file['filename']} (ID: {file['id']})"):
                            st.markdown(f"**上传时间:** {file['upload_time']}")
                            st.markdown(f"**文件大小:** {file['file_size']} bytes")
                            st.markdown(f"**文件类型:** {file['file_type']}")
                            if file['tags']:
                                st.markdown(f"**标签:** {', '.join(file['tags'])}")
                            
                            # 操作按钮
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                if st.button("📥 下载", key=f"download_{file['id']}"):
                                    st.info("下载功能将在后续版本中实现")
                            with col2:
                                if st.button("🗑️ 删除", key=f"delete_{file['id']}"):
                                    if st.session_state.knowledge_base.delete_file(file['id']):
                                        st.success("文件已删除")
                                        # 重新加载文件列表
                                        files = st.session_state.knowledge_base.search_files(search_query)
                                    else:
                                        st.error("删除失败")
                            with col3:
                                if st.button("🧠 用于训练", key=f"train_{file['id']}"):
                                    st.info("训练功能将在后续版本中实现")
                else:
                    st.info("未找到匹配的文件")
    
    # 知识图谱可视化标签
    with kb_tab[2]:
        st.markdown("<h3 class='sub-header'>🌐 知识图谱可视化</h3>", unsafe_allow_html=True)
        
        # 检查是否有足够的数据来构建知识图谱
        all_files = st.session_state.knowledge_base.list_all_files()
        parsed_files = st.session_state.knowledge_base.get_parsed_data_for_training()
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("总文件数", len(all_files))
        with col2:
            st.metric("已解析文件数", len(parsed_files))
        
        if len(parsed_files) < 2:
            st.warning("需要至少2个已解析的文件才能构建有意义的知识图谱。请先上传并处理一些客户投诉文件。")
        else:
            # 添加可视化选项
            viz_option = st.radio("选择可视化类型", ["整体图谱", "产品关系", "根本原因分析", "解决方案模式"])
            
            # 构建知识图谱
            with st.spinner("正在构建知识图谱..."):
                try:
                    from enhanced_knowledge_graph import EnhancedKnowledgeGraphConstructor
                    import networkx as nx
                    import matplotlib.pyplot as plt
                    
                    # 构建增强版知识图谱
                    graph_constructor = EnhancedKnowledgeGraphConstructor()
                    knowledge_graph = graph_constructor.build_graph_from_knowledge_base()
                    
                    # 获取统计信息
                    stats = graph_constructor.get_enhanced_graph_statistics()
                    
                    # 显示图统计信息
                    st.markdown("<h4 class='sub-header'>📈 图统计信息</h4>", unsafe_allow_html=True)
                    stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
                    with stat_col1:
                        st.metric("节点总数", stats['num_nodes'])
                    with stat_col2:
                        st.metric("边总数", stats['num_edges'])
                    with stat_col3:
                        st.metric("节点类型数", len(stats['node_types']))
                    with stat_col4:
                        st.metric("关系类型数", len(stats['enhanced_relation_types']))
                    
                    # 显示节点类型分布
                    st.markdown("<h4 class='sub-header'>📋 节点类型分布</h4>", unsafe_allow_html=True)
                    node_types_data = list(stats['node_types'].items())
                    node_types_df = pd.DataFrame({
                        '节点类型': [item[0] for item in node_types_data],
                        '数量': [item[1] for item in node_types_data]
                    })
                    st.dataframe(node_types_df, use_container_width=True)
                    
                    # 显示关系类型分布
                    st.markdown("<h4 class='sub-header'>🔗 关系类型分布</h4>", unsafe_allow_html=True)
                    relation_types_data = list(stats['enhanced_relation_types'].items())
                    relation_types_df = pd.DataFrame({
                        '关系类型': [item[0] for item in relation_types_data],
                        '数量': [item[1] for item in relation_types_data]
                    })
                    st.dataframe(relation_types_df, use_container_width=True)
                    
                    # 可视化图谱
                    st.markdown("<h4 class='sub-header'>🎨 知识图谱可视化</h4>", unsafe_allow_html=True)
                    
                    # 根据选择的可视化类型过滤节点和边
                    display_graph = knowledge_graph.copy()  # 初始化display_graph
                    
                    if viz_option == "整体图谱":
                        # 限制显示的节点数量以避免图表过于复杂
                        if len(display_graph.nodes()) > 50:
                            # 只显示前50个节点
                            nodes_to_keep = list(display_graph.nodes())[:50]
                            display_graph = display_graph.subgraph(nodes_to_keep)
                    elif viz_option == "产品关系":
                        # 只显示产品相关的节点和边
                        nodes_to_keep = [n for n, attr in knowledge_graph.nodes(data=True) 
                                       if attr.get('type') in ['product', 'complaint']]
                        display_graph = knowledge_graph.subgraph(nodes_to_keep)
                    elif viz_option == "根本原因分析":
                        # 只显示根本原因相关的节点和边
                        nodes_to_keep = [n for n, attr in knowledge_graph.nodes(data=True) 
                                       if attr.get('type') in ['root_cause', 'complaint']]
                        display_graph = knowledge_graph.subgraph(nodes_to_keep)
                    elif viz_option == "解决方案模式":
                        # 只显示解决方案相关的节点和边
                        nodes_to_keep = [n for n, attr in knowledge_graph.nodes(data=True) 
                                       if attr.get('type') in ['corrective_action', 'preventive_action', 'complaint']]
                        display_graph = knowledge_graph.subgraph(nodes_to_keep)
                    
                    # 创建布局
                    pos = nx.spring_layout(display_graph, k=1, iterations=50)
                    
                    # 绘制图
                    fig, ax = plt.subplots(figsize=(12, 8))
                    
                    # 颜色映射
                    node_colors = []
                    type_colors = {
                        'complaint': 'red',
                        'product': 'blue',
                        'person': 'green',
                        'root_cause': 'orange',
                        'corrective_action': 'purple',
                        'preventive_action': 'brown'
                    }
                    
                    for node in display_graph.nodes():
                        node_type = display_graph.nodes[node].get('type', 'unknown')
                        node_colors.append(type_colors.get(node_type, 'gray'))
                    
                    # 绘制节点
                    nx.draw_networkx_nodes(display_graph, pos, node_color=node_colors, node_size=800, alpha=0.7, ax=ax)
                    
                    # 绘制边
                    nx.draw_networkx_edges(display_graph, pos, arrowstyle='->', arrowsize=20, edge_color='gray', alpha=0.5, ax=ax)
                    
                    # 绘制标签
                    labels = {node: f"{node[:10]}..." if len(node) > 10 else node for node in display_graph.nodes()}
                    nx.draw_networkx_labels(display_graph, pos, labels, font_size=8, ax=ax)
                    
                    # 绘制边标签（只显示部分以避免混乱）
                    if len(display_graph.edges()) < 30:  # 只在边数较少时显示边标签
                        edge_labels = nx.get_edge_attributes(display_graph, 'relation')
                        nx.draw_networkx_edge_labels(display_graph, pos, edge_labels, font_size=6, ax=ax)
                    
                    plt.title(f"知识图谱可视化 - {viz_option}")
                    plt.axis('off')
                    st.pyplot(fig)
                    
                    # 节点详情
                    st.markdown("<h4 class='sub-header'>🔍 节点详情</h4>", unsafe_allow_html=True)
                    selected_node = st.selectbox("选择节点查看详细信息", list(display_graph.nodes()))
                    
                    if selected_node:
                        node_data = display_graph.nodes[selected_node]
                        st.json(node_data)
                        
                except Exception as e:
                    st.error(f"构建知识图谱时出现错误: {str(e)}")
                    st.info("请确保已安装所有必要的依赖包，如networkx和matplotlib。")
    
    # 所有文件标签
    with kb_tab[3]:
        all_files = st.session_state.knowledge_base.list_all_files()
        
        if all_files:
            # 显示文件表格
            file_data = []
            for file in all_files:
                file_data.append({
                    "ID": file["id"],
                    "文件名": file["filename"],
                    "上传时间": file["upload_time"],
                    "大小(MB)": round(file["file_size"]/1024/1024, 2),
                    "类型": file["file_type"],
                    "标签": ", ".join(file["tags"]) if file["tags"] else ""
                })
            
            st.dataframe(file_data, use_container_width=True)
        else:
            st.info("知识库中暂无文件")

def show_history_interface():
    """显示历史记录界面"""
    st.markdown("<h2 class='sub-header'>📋 历史记录</h2>", unsafe_allow_html=True)
    
    if st.session_state.messages:
        st.markdown("<h3 class='sub-header'>💬 聊天记录</h3>", unsafe_allow_html=True)
        for message in st.session_state.messages:
            role = "用户" if message["role"] == "user" else "助手"
            st.markdown(f"<div class='chat-message {message['role']}-message'><strong>{role}:</strong> {message['content']}</div>", unsafe_allow_html=True)
    else:
        st.info("暂无聊天记录")
    
    if st.session_state.complaint_data:
        st.markdown("<h3 class='sub-header'>📄 处理记录</h3>", unsafe_allow_html=True)
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("**投诉数据:**")
        st.json(st.session_state.complaint_data)
        st.markdown("</div>", unsafe_allow_html=True)
    
    if st.session_state.solution_data:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("**解决方案:**")
        st.json(st.session_state.solution_data)
        st.markdown("</div>", unsafe_allow_html=True)

if __name__ == "__main__":
    main()