import streamlit as st
import torch
import numpy as np
import json
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from typing import Dict, List, Any
import base64

# 导入我们创建的模块
from data_preprocessing import DataPreprocessor, GraphConstructor
from gnn_module import GraphNeuralNetwork
from inference_deployment import ComplaintInferenceEngine

# 设置页面配置
st.set_page_config(
    page_title="客户投诉解决方案助手",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 页面标题
st.title("📊 客户投诉解决方案助手")
st.markdown("---")

# 侧边栏
st.sidebar.header("应用查看选项")
app_mode = st.sidebar.selectbox(
    "选择应用查看模式",
    ["系统概览", "知识图谱可视化", "投诉处理演示", "模型组件展示"]
)

def load_sample_data() -> List[Dict[str, Any]]:
    """加载示例数据"""
    # 创建示例CCIR数据
    ccir_data: List[Dict[str, Any]] = [
        {
            "report_id": "MDCC-2023-001",
            "product_and_customer_info": {
                "product_name": "Scoop 18.1cc Light Blue Film Wrapped",
                "complaint_type": "Micro test (SPC) result out of specification",
                "event_description": "SPC Result: 730 cfu/25 scoops; Specification: <500 cfu/25 scoops"
            },
            "problem_description": {
                "event_description": "SPC Result: 730 cfu/25 scoops; Specification: <500 cfu/25 scoops",
                "sample_available": True
            },
            "root_cause": {
                "probable_causes": [
                    "Packer hand gloves cross-contamination",
                    "Roll film changing process – contact with inner surface"
                ]
            },
            "corrective_preventive_actions": {
                "corrections": [
                    "Issue Quality Alert",
                    "Update WIs to require glove change every 2 hours",
                    "Swab test roll film inventory"
                ],
                "preventive": [
                    "Adopt AMS filtration method for micro testing"
                ]
            }
        },
        {
            "report_id": "MDCC-2023-002",
            "product_and_customer_info": {
                "product_name": "Scoop 19.8cc Dark Blue",
                "complaint_type": "Defect – Short molded scoops",
                "event_description": "6 short molded scoops found during incoming inspection in JIT lot 230111"
            },
            "problem_description": {
                "event_description": "6 short molded scoops found during incoming inspection in JIT lot 230111",
                "sample_available": True
            },
            "root_cause": {
                "probable_cause": "Worn out air vent path causing insufficient air release → sink mark → cavity blockage → short molded scoops"
            },
            "corrective_preventive_actions": {
                "corrections": [
                    "Issue Quality Alert",
                    "Online sorting, tighter inspection, 4-hourly mold cleaning",
                    "Measure and adjust air vent depth/width during mold service"
                ],
                "preventive": [
                    "Revise mold PM checklist GEN-PROD-007-06D to include air vent measurement",
                    "Train production personnel"
                ]
            }
        }
    ]
    
    return ccir_data

def system_overview():
    """系统概览页面"""
    st.header("🚀 系统概览")
    
    # 系统架构图
    st.subheader("🔧 系统架构")
    st.markdown("""
    本系统融合了多种先进技术来处理客户投诉并推荐解决方案：
    
    1. **数据预处理模块** - 解析和清洗客户投诉数据
    2. **知识图谱构建** - 基于投诉数据构建实体关系图
    3. **图神经网络(GNN)** - 捕捉实体间的复杂关系
    4. **Transformer编码器** - 理解投诉文本的语义
    5. **强化学习模块** - 基于历史数据和奖励机制优化解决方案推荐
    6. **推理部署模块** - 提供API接口供实际应用调用
    """)
    
    # 技术栈
    st.subheader("💻 技术栈")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**深度学习框架**")
        st.markdown("- PyTorch")
        st.markdown("- PyTorch Geometric")
        
    with col2:
        st.markdown("**自然语言处理**")
        st.markdown("- Transformers (Hugging Face)")
        st.markdown("- BERT")
        
    with col3:
        st.markdown("**数据处理与可视化**")
        st.markdown("- NetworkX")
        st.markdown("- Streamlit")
        st.markdown("- Matplotlib")
    
    # 系统优势
    st.subheader("🌟 系统优势")
    st.markdown("""
    - **多模态融合**：结合结构化知识和文本语义
    - **智能推荐**：基于强化学习优化解决方案质量
    - **可解释性**：提供清晰的决策依据
    - **持续学习**：根据用户反馈不断优化性能
    - **领域适应**：专门针对质量管理领域设计
    """)

def knowledge_graph_visualization():
    """知识图谱可视化页面"""
    st.header("🌐 知识图谱可视化")
    
    # 加载示例数据
    ccir_data = load_sample_data()
    
    # 初始化预处理模块
    preprocessor = DataPreprocessor()
    graph_constructor = GraphConstructor()
    
    # 构建知识图谱
    with st.spinner("正在构建知识图谱..."):
        graph = graph_constructor.build_complaint_graph(ccir_data)
        graph_constructor.add_similarity_edges()
    
    # 显示图统计信息
    stats = graph_constructor.get_graph_statistics()
    st.subheader("📈 图统计信息")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("节点总数", stats['num_nodes'])
    with col2:
        st.metric("边总数", stats['num_edges'])
    with col3:
        st.metric("节点类型数", len(stats['node_types']))
    with col4:
        st.metric("边类型数", len(stats['edge_types']))
    
    # 节点类型分布
    st.subheader("📋 节点类型分布")
    node_types_data = list(stats['node_types'].items())
    # 使用字典方式创建DataFrame
    node_types_df = pd.DataFrame({
        '节点类型': [item[0] for item in node_types_data],
        '数量': [item[1] for item in node_types_data]
    })
    st.dataframe(node_types_df, use_container_width=True)
    
    # 边类型分布
    st.subheader("🔗 边类型分布")
    edge_types_data = list(stats['edge_types'].items())
    # 使用字典方式创建DataFrame
    edge_types_df = pd.DataFrame({
        '边类型': [item[0] for item in edge_types_data],
        '数量': [item[1] for item in edge_types_data]
    })
    st.dataframe(edge_types_df, use_container_width=True)
    
    # 图可视化
    st.subheader("🎨 知识图谱可视化")
    
    # 创建布局
    pos = nx.spring_layout(graph, k=1, iterations=50)
    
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
    
    for node in graph.nodes():
        node_type = graph.nodes[node].get('type', 'unknown')
        node_colors.append(type_colors.get(node_type, 'gray'))
    
    # 绘制节点
    nx.draw_networkx_nodes(graph, pos, node_color=node_colors, node_size=800, alpha=0.7, ax=ax)
    
    # 绘制边
    nx.draw_networkx_edges(graph, pos, arrowstyle='->', arrowsize=20, edge_color='gray', alpha=0.5, ax=ax)
    
    # 绘制标签
    labels = {node: f"{node.split('_')[0]}\n({graph.nodes[node].get('type', 'Unknown')})" for node in graph.nodes()}
    nx.draw_networkx_labels(graph, pos, labels, font_size=8, ax=ax)
    
    # 绘制边标签
    edge_labels = nx.get_edge_attributes(graph, 'relation')
    nx.draw_networkx_edge_labels(graph, pos, edge_labels, font_size=6, ax=ax)
    
    plt.title("客户投诉知识图谱")
    plt.axis('off')
    st.pyplot(fig)
    
    # 节点详情
    st.subheader("🔍 节点详情")
    selected_node = st.selectbox("选择节点查看详细信息", list(graph.nodes()))
    
    if selected_node:
        node_data = graph.nodes[selected_node]
        st.json(node_data)

def complaint_processing_demo():
    """投诉处理演示页面"""
    st.header("🤖 投诉处理演示")
    
    # 创建示例投诉输入表单
    st.subheader("📝 输入投诉信息")
    
    with st.form("complaint_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            report_id = st.text_input("投诉报告ID", "MDCC-2023-001")
            product_name = st.text_input("产品名称", "Scoop 18.1cc Light Blue Film Wrapped")
            complaint_type = st.text_input("投诉类型", "Micro test (SPC) result out of specification")
            
        with col2:
            event_description = st.text_area("事件描述", "SPC Result: 730 cfu/25 scoops; Specification: <500 cfu/25 scoops", height=100)
            sample_available = st.checkbox("有样品可用", True)
            
        submitted = st.form_submit_button("处理投诉")
    
    if submitted:
        # 创建投诉数据
        complaint_data = {
            "report_id": report_id,
            "product_and_customer_info": {
                "product_name": product_name,
                "complaint_type": complaint_type
            },
            "problem_description": {
                "event_description": event_description,
                "sample_available": sample_available
            }
        }
        
        # 显示处理过程
        st.subheader("🔄 处理过程")
        
        # 初始化推理引擎
        with st.spinner("正在初始化推理引擎..."):
            inference_engine = ComplaintInferenceEngine()
        
        # 处理投诉
        with st.spinner("正在处理投诉..."):
            result = inference_engine.process_complaint(complaint_data)
        
        # 显示结果
        st.subheader("✅ 处理结果")
        
        if result['status'] == 'success':
            st.success("投诉处理成功！")
            
            # 显示处理时间
            st.metric("处理时间", f"{result.get('processing_time', 0):.2f} 秒")
            
            # 显示投诉分析
            st.subheader("🔍 投诉分析")
            analysis = result.get('complaint_analysis', {})
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("投诉分类", analysis.get('complaint_category', 'N/A'))
            with col2:
                st.metric("根本原因概率", f"{analysis.get('root_cause_probability', 0):.2f}")
            with col3:
                st.metric("严重程度", analysis.get('severity_level', 'N/A'))
            
            # 显示推荐解决方案
            st.subheader("💡 推荐解决方案")
            solutions = result.get('recommended_solutions', [])
            
            if solutions:
                for i, solution in enumerate(solutions):
                    with st.expander(f"方案 {i+1}: {solution.get('description', 'N/A')}"):
                        st.markdown("**措施:**")
                        actions = solution.get('actions', [])
                        for action in actions:
                            st.markdown(f"- {action}")
                        
                        st.markdown("**预估信息:**")
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("预估成本", f"${solution.get('estimated_cost', 0)}")
                        with col2:
                            st.metric("预估时间", f"{solution.get('estimated_time_days', 0)} 天")
                        
                        st.metric("历史成功率", f"{solution.get('historical_success_rate', 0):.2f}")
            else:
                st.warning("暂无推荐解决方案")
        else:
            st.error(f"投诉处理失败: {result.get('error_message', '未知错误')}")

def model_components_showcase():
    """模型组件展示页面"""
    st.header("🧩 模型组件展示")
    
    # GNN模块展示
    st.subheader("🕸️ 图神经网络(GNN)模块")
    st.markdown("""
    图神经网络用于捕捉投诉实体间的复杂关系：
    - 多头GNN架构
    - 图注意力机制
    - 节点和边的特征学习
    """)
    
    # 创建示例图数据
    edge_index = torch.tensor([[0, 1, 1, 2],
                              [1, 0, 2, 1]], dtype=torch.long)
    x = torch.randn(3, 10)  # 3个节点，每个节点10维特征
    
    # 创建GNN模型
    gnn_model = GraphNeuralNetwork(input_dim=10, hidden_dim=20, output_dim=5)
    
    # 前向传播
    output = gnn_model(x, edge_index)
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**输入数据:**")
        st.markdown(f"- 节点特征形状: `{x.shape}`")
        st.markdown(f"- 边索引形状: `{edge_index.shape}`")
    
    with col2:
        st.markdown("**输出数据:**")
        st.markdown(f"- 输出形状: `{output.shape}`")
        st.markdown(f"- 示例输出: `{output[0][:3].detach().numpy()}`")
    
    # 显示示例图
    G = nx.DiGraph()
    G.add_edges_from([(0, 1), (1, 0), (1, 2), (2, 1)])
    
    fig, ax = plt.subplots(figsize=(8, 6))
    pos = nx.spring_layout(G)
    nx.draw(G, pos, with_labels=True, node_color='lightblue', 
            node_size=1000, font_size=16, font_weight='bold', ax=ax)
    plt.title("示例图结构")
    st.pyplot(fig)
    
    # Transformer模块展示
    st.subheader("🤖 Transformer模块")
    st.markdown("""
    Transformer用于理解投诉文本的语义：
    - 基于BERT的文本编码器
    - 多头自注意力机制
    - 位置编码
    """)
    
    sample_texts = [
        "SPC Result: 730 cfu/25 scoops; Specification: <500 cfu/25 scoops",
        "Product defect found during incoming inspection",
        "Customer complaint about packaging quality issue"
    ]
    
    st.markdown("**示例文本:**")
    for i, text in enumerate(sample_texts):
        st.markdown(f"{i+1}. `{text}`")
    
    # 强化学习模块展示
    st.subheader("🎯 强化学习模块")
    st.markdown("""
    强化学习用于优化解决方案推荐：
    - PPO算法
    - 多维度奖励函数
    - 策略网络和价值网络
    """)
    
    st.markdown("**奖励函数组件:**")
    rewards = {
        "相关性奖励": "解决方案与投诉的匹配度",
        "有效性奖励": "历史类似投诉中方案的成功率",
        "完整性奖励": "方案覆盖问题的全面程度",
        "可行性奖励": "方案实施的难易程度",
        "创新性奖励": "方案的新颖程度"
    }
    
    for reward, description in rewards.items():
        st.markdown(f"- **{reward}**: {description}")

def main():
    """主函数"""
    if app_mode == "系统概览":
        system_overview()
    elif app_mode == "知识图谱可视化":
        knowledge_graph_visualization()
    elif app_mode == "投诉处理演示":
        complaint_processing_demo()
    elif app_mode == "模型组件展示":
        model_components_showcase()

if __name__ == "__main__":
    main()