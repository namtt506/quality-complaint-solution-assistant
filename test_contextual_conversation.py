import streamlit as st
from innovative_solution_generator import InnovativeSolutionGenerator

def test_contextual_conversation():
    """测试上下文对话记忆功能"""
    st.title("上下文对话记忆功能测试")
    
    # 初始化会话状态
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    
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
        
        # 模拟AI响应
        with st.chat_message("assistant"):
            # 检查是否涉及创新解决方案
            innovation_keywords = ["创新", "创新方案", "新方案", "创新解决", "独特方案", "创造性", "新颖", "新方法", "新思路"]
            context_innovation_trigger = any(keyword in conversation_history.lower() for keyword in innovation_keywords)
            direct_innovation_trigger = any(keyword in prompt.lower() for keyword in innovation_keywords)
            
            if context_innovation_trigger or direct_innovation_trigger:
                response = "我理解您想要创新解决方案。基于我们之前的对话，我已经为您生成了创新方案。"
                st.markdown(response)
                
                # 模拟生成创新解决方案
                with st.spinner("正在生成创新解决方案..."):
                    try:
                        innovator = InnovativeSolutionGenerator()
                        # 模拟投诉数据
                        complaint_data = {
                            "product_and_customer_info": {
                                "product_name": "测试产品",
                                "complaint_type": "测试投诉类型"
                            },
                            "problem_description": {
                                "event_description": "测试问题描述"
                            }
                        }
                        innovative_solutions = innovator.generate_innovative_solutions(complaint_data, context)
                        
                        st.markdown("**💡 创新解决方案：**")
                        solutions = innovative_solutions.get('innovative_solutions', [])
                        for i, solution in enumerate(solutions, 1):
                            with st.expander(f"方案 {i}: {solution.get('title', 'N/A')}"):
                                st.markdown(f"**描述:** {solution.get('description', 'N/A')}")
                                st.markdown("**创新点:**")
                                for point in solution.get('innovation_points', []):
                                    st.markdown(f"- {point}")
                    except Exception as e:
                        st.warning(f"创新解决方案生成失败: {str(e)}")
            else:
                response = f"基于我们的对话历史，我理解您的问题是关于：{prompt}。我会根据之前的讨论为您提供相关信息。"
                st.markdown(response)
        
        # 添加AI响应到历史
        st.session_state.messages.append({"role": "assistant", "content": response})

if __name__ == "__main__":
    test_contextual_conversation()