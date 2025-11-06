import streamlit as st
import torch
import numpy as np
import json
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from typing import Dict, List, Any, Optional
import base64
import time

# 导入我们创建的模块
from data_preprocessing import DataPreprocessor, GraphConstructor
from gnn_module import GraphNeuralNetwork
from inference_deployment import ComplaintInferenceEngine
from pdf_processor import PDFProcessor

# 设置页面配置
st.set_page_config(
    page_title="客户投诉解决方案助手",
    page_icon="📊",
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
    .metric-card {
        background-color: #f9f9f9;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        margin: 0.5rem;
    }
    .solution-card {
        border-left: 5px solid #4CAF50;
        padding: 1rem;
        margin-bottom: 1rem;
        background-color: #fafafa;
    }
    .warning-card {
        border-left: 5px solid #FF9800;
        padding: 1rem;
        margin-bottom: 1rem;
        background-color: #fff8e1;
    }
    .success-card {
        border-left: 5px solid #4CAF50;
        padding: 1rem;
        margin-bottom: 1rem;
        background-color: #e8f5e9;
    }
    .error-card {
        border-left: 5px solid #F44336;
        padding: 1rem;
        margin-bottom: 1rem;
        background-color: #ffebee;
    }
</style>
""", unsafe_allow_html=True)

# 初始化会话状态
if 'complaint_data' not in st.session_state:
    st.session_state.complaint_data = None
if 'processing_result' not in st.session_state:
    st.session_state.processing_result = None
if 'graph_data' not in st.session_state:
    st.session_state.graph_data = None

def load_sample_data() -> List[Dict[str, Any]]:
    """加载示例数据"""
    return [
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

def create_knowledge_graph(ccir_data: List[Dict[str, Any]]) -> nx.Graph:
    """创建知识图谱"""
    preprocessor = DataPreprocessor()
    graph_constructor = GraphConstructor()
    graph = graph_constructor.build_complaint_graph(ccir_data)
    graph_constructor.add_similarity_edges()
    return graph

def visualize_graph(graph: nx.Graph, figsize: tuple = (12, 8)):
    """可视化图谱"""
    # 创建布局
    pos = nx.spring_layout(graph, k=1, iterations=50)
    
    # 创建图形
    fig, ax = plt.subplots(figsize=figsize)
    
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
    return fig

def process_complaint(complaint_data: Dict[str, Any]) -> Dict[str, Any]:
    """处理投诉"""
    try:
        # 初始化推理引擎
        inference_engine = ComplaintInferenceEngine()
        
        # 处理投诉
        result = inference_engine.process_complaint(complaint_data)
        return result
    except Exception as e:
        return {
            'status': 'error',
            'error_message': str(e),
            'timestamp': time.time()
        }

def main():
    """主函数"""
    # 页面标题
    st.markdown("<h1 class='main-header'>📊 客户投诉解决方案助手</h1>", unsafe_allow_html=True)
    
    # 侧边栏导航
    st.sidebar.title("🧭 导航")
    page = st.sidebar.radio(
        "选择功能页面",
        ["🏠 首页", "📈 知识图谱", "🤖 投诉处理", "📄 PDF处理", "🧩 模型组件", "ℹ️ 关于"]
    )
    
    if page == "🏠 首页":
        show_home_page()
    elif page == "📈 知识图谱":
        show_knowledge_graph_page()
    elif page == "🤖 投诉处理":
        show_complaint_processing_page()
    elif page == "📄 PDF处理":
        show_pdf_processing_page()
    elif page == "🧩 模型组件":
        show_model_components_page()
    elif page == "ℹ️ 关于":
        show_about_page()

def show_home_page():
    """首页"""
    st.markdown("<h2 class='sub-header'>🚀 系统概览</h2>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("<div class='metric-card'><h3>📊</h3><p>智能分析</p></div>", unsafe_allow_html=True)
    with col2:
        st.markdown("<div class='metric-card'><h3>🤖</h3><p>AI推荐</p></div>", unsafe_allow_html=True)
    with col3:
        st.markdown("<div class='metric-card'><h3>🔗</h3><p>知识图谱</p></div>", unsafe_allow_html=True)
    
    st.markdown("<h3 class='sub-header'>🔧 核心功能</h3>", unsafe_allow_html=True)
    
    with st.expander("🔍 智能投诉分析", expanded=True):
        st.markdown("""
        - 自动解析客户投诉内容
        - 识别投诉类型和严重程度
        - 分析根本原因概率
        """)
    
    with st.expander("💡 智能解决方案推荐", expanded=True):
        st.markdown("""
        - 基于历史数据推荐解决方案
        - 多维度评估方案质量
        - 持续学习优化推荐效果
        """)
    
    with st.expander("🌐 知识图谱构建", expanded=True):
        st.markdown("""
        - 构建投诉实体关系图
        - 可视化展示复杂关系
        - 发现隐藏的关联模式
        """)
    
    st.markdown("<h3 class='sub-header'>🎯 应用场景</h3>", unsafe_allow_html=True)
    
    scenarios = [
        "制造业质量管控",
        "客户服务中心",
        "质量改进项目",
        "供应商管理"
    ]
    
    cols = st.columns(len(scenarios))
    for i, scenario in enumerate(scenarios):
        with cols[i]:
            st.markdown(f"<div class='card'><h4>📋</h4><p>{scenario}</p></div>", unsafe_allow_html=True)

def show_knowledge_graph_page():
    """知识图谱页面"""
    st.markdown("<h2 class='sub-header'>🌐 知识图谱可视化</h2>", unsafe_allow_html=True)
    
    # 加载示例数据
    ccir_data = load_sample_data()
    
    # 创建知识图谱
    if st.session_state.graph_data is None:
        with st.spinner("正在构建知识图谱..."):
            st.session_state.graph_data = create_knowledge_graph(ccir_data)
    
    graph = st.session_state.graph_data
    
    # 显示图统计信息
    stats = {
        'num_nodes': graph.number_of_nodes(),
        'num_edges': graph.number_of_edges(),
        'node_types': dict(pd.Series([attr.get('type', 'unknown') 
                                    for _, attr in graph.nodes(data=True)]).value_counts()),
        'edge_types': dict(pd.Series([attr.get('relation', 'unknown') 
                                    for _, _, attr in graph.edges(data=True)]).value_counts())
    }
    
    st.markdown("<h3 class='sub-header'>📈 图统计信息</h3>", unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("节点总数", stats['num_nodes'])
    with col2:
        st.metric("边总数", stats['num_edges'])
    with col3:
        st.metric("节点类型数", len(stats['node_types']))
    with col4:
        st.metric("边类型数", len(stats['edge_types']))
    
    # 图可视化
    st.markdown("<h3 class='sub-header'>🎨 知识图谱可视化</h3>", unsafe_allow_html=True)
    
    # 创建图形
    fig = visualize_graph(graph)
    st.pyplot(fig)
    
    # 节点详情
    st.markdown("<h3 class='sub-header'>🔍 节点详情</h3>", unsafe_allow_html=True)
    selected_node = st.selectbox("选择节点查看详细信息", list(graph.nodes()))
    
    if selected_node:
        node_data = graph.nodes[selected_node]
        st.json(node_data)

def show_complaint_processing_page():
    """投诉处理页面"""
    st.markdown("<h2 class='sub-header'>🤖 投诉处理系统</h2>", unsafe_allow_html=True)
    
    # 创建标签页
    tab1, tab2 = st.tabs(["📝 手动输入", "📂 示例数据"])
    
    with tab1:
        st.markdown("<h3 class='sub-header'>📝 输入投诉信息</h3>", unsafe_allow_html=True)
        
        with st.form("complaint_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                report_id = st.text_input("投诉报告ID", "MDCC-2023-001")
                product_name = st.text_input("产品名称", "Scoop 18.1cc Light Blue Film Wrapped")
                complaint_type = st.text_input("投诉类型", "Micro test (SPC) result out of specification")
                
            with col2:
                event_description = st.text_area("事件描述", "SPC Result: 730 cfu/25 scoops; Specification: <500 cfu/25 scoops", height=100)
                sample_available = st.checkbox("有样品可用", True)
                
            submitted = st.form_submit_button("🚀 处理投诉")
        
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
            
            # 保存到会话状态
            st.session_state.complaint_data = complaint_data
            
            # 处理投诉
            with st.spinner("正在处理投诉..."):
                result = process_complaint(complaint_data)
                st.session_state.processing_result = result
    
    with tab2:
        st.markdown("<h3 class='sub-header'>📂 使用示例数据</h3>", unsafe_allow_html=True)
        
        ccir_data = load_sample_data()
        selected_complaint = st.selectbox(
            "选择示例投诉",
            [f"{complaint['report_id']} - {complaint['product_and_customer_info']['product_name']}" 
             for complaint in ccir_data]
        )
        
        if st.button("🚀 处理选中投诉"):
            # 找到选中的投诉
            selected_index = [f"{complaint['report_id']} - {complaint['product_and_customer_info']['product_name']}" 
                            for complaint in ccir_data].index(selected_complaint)
            complaint_data = ccir_data[selected_index]
            
            # 保存到会话状态
            st.session_state.complaint_data = complaint_data
            
            # 处理投诉
            with st.spinner("正在处理投诉..."):
                result = process_complaint(complaint_data)
                st.session_state.processing_result = result
    
    # 显示处理结果
    if st.session_state.processing_result:
        st.markdown("<h3 class='sub-header'>✅ 处理结果</h3>", unsafe_allow_html=True)
        
        result = st.session_state.processing_result
        
        if result['status'] == 'success':
            st.markdown("<div class='success-card'><h4>✅ 投诉处理成功！</h4></div>", unsafe_allow_html=True)
            
            # 显示处理时间
            st.metric("处理时间", f"{result.get('processing_time', 0):.2f} 秒")
            
            # 显示投诉分析
            st.markdown("<h4 class='sub-header'>🔍 投诉分析</h4>", unsafe_allow_html=True)
            analysis = result.get('complaint_analysis', {})
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("投诉分类", analysis.get('complaint_category', 'N/A'))
            with col2:
                st.metric("根本原因概率", f"{analysis.get('root_cause_probability', 0):.2f}")
            with col3:
                st.metric("严重程度", analysis.get('severity_level', 'N/A'))
            
            # 显示推荐解决方案
            st.markdown("<h4 class='sub-header'>💡 推荐解决方案</h4>", unsafe_allow_html=True)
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
                st.markdown("<div class='warning-card'><h4>⚠️ 暂无推荐解决方案</h4></div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='error-card'><h4>❌ 投诉处理失败: {result.get('error_message', '未知错误')}</h4></div>", unsafe_allow_html=True)

def show_model_components_page():
    """模型组件页面"""
    st.markdown("<h2 class='sub-header'>🧩 模型组件展示</h2>", unsafe_allow_html=True)
    
    # GNN模块展示
    st.markdown("<h3 class='sub-header'>🕸️ 图神经网络(GNN)模块</h3>", unsafe_allow_html=True)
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
    st.markdown("<h3 class='sub-header'>🤖 Transformer模块</h3>", unsafe_allow_html=True)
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
    st.markdown("<h3 class='sub-header'>🎯 强化学习模块</h3>", unsafe_allow_html=True)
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

def show_pdf_processing_page():
    """PDF处理页面"""
    st.markdown("<h2 class='sub-header'>📄 PDF投诉文件处理</h2>", unsafe_allow_html=True)
    
    # 初始化PDF处理器
    if 'pdf_processor' not in st.session_state:
        st.session_state.pdf_processor = PDFProcessor()
    
    # 文件上传
    st.markdown("<h3 class='sub-header'>📤 上传PDF文件</h3>", unsafe_allow_html=True)
    uploaded_file = st.file_uploader("请选择客户投诉PDF文件", type="pdf", key="pdf_uploader")
    
    if uploaded_file is not None:
        # 显示文件信息
        st.markdown(f"<div class='card'><h4>📄 文件信息</h4><p>文件名: {uploaded_file.name}</p><p>文件大小: {uploaded_file.size} bytes</p></div>", unsafe_allow_html=True)
        
        # 处理PDF文件
        with st.spinner("正在处理PDF文件..."):
            try:
                # 提取文本
                pdf_text = st.session_state.pdf_processor.extract_text_from_uploaded_file(uploaded_file)
                
                # 显示提取的文本
                with st.expander("📄 提取的PDF文本内容"):
                    st.text_area("PDF文本内容", pdf_text[:2000] + ("..." if len(pdf_text) > 2000 else ""), height=200)
                
                # 解析投诉内容
                with st.spinner("正在分析投诉内容..."):
                    complaint_data = st.session_state.pdf_processor.parse_complaint_with_llm(pdf_text)
                    st.session_state.current_complaint = complaint_data
                
                # 显示解析结果
                st.markdown("<h3 class='sub-header'>🔍 投诉内容分析</h3>", unsafe_allow_html=True)
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("<div class='card'><h4>📋 产品信息</h4></div>", unsafe_allow_html=True)
                    product_info = complaint_data.get('product_and_customer_info', {})
                    st.write(f"**产品名称**: {product_info.get('product_name', 'N/A')}")
                    st.write(f"**投诉类型**: {product_info.get('complaint_type', 'N/A')}")
                    st.write(f"**客户名称**: {product_info.get('customer_name', 'N/A')}")
                
                with col2:
                    st.markdown("<div class='card'><h4>❗ 问题描述</h4></div>", unsafe_allow_html=True)
                    problem_desc = complaint_data.get('problem_description', {})
                    st.write(f"**事件描述**: {problem_desc.get('event_description', 'N/A')}")
                    st.write(f"**样品可用**: {'是' if problem_desc.get('sample_available', False) else '否'}")
                
                # 根本原因分析
                st.markdown("<h3 class='sub-header'>🧩 根本原因分析</h3>", unsafe_allow_html=True)
                root_cause = complaint_data.get('root_cause_analysis', {})
                causes = root_cause.get('probable_causes', [])
                for i, cause in enumerate(causes, 1):
                    st.markdown(f"{i}. {cause}")
                
                # 生成解决方案
                with st.spinner("正在生成解决方案..."):
                    solution_data = st.session_state.pdf_processor.generate_solution_with_llm(complaint_data)
                    st.session_state.current_solution = solution_data
                
                # 显示解决方案
                st.markdown("<h3 class='sub-header'>💡 推荐解决方案</h3>", unsafe_allow_html=True)
                solutions = solution_data.get('solutions', [])
                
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
                st.markdown("<h3 class='sub-header'>🛡️ 预防措施</h3>", unsafe_allow_html=True)
                prevention_measures = solution_data.get('prevention_measures', [])
                for i, measure in enumerate(prevention_measures, 1):
                    st.markdown(f"{i}. {measure}")
                
                # 处理依据
                st.markdown("<h3 class='sub-header'>🔍 处理依据</h3>", unsafe_allow_html=True)
                evidence_data = st.session_state.pdf_processor.get_processing_evidence(complaint_data)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**数据来源:**")
                    sources = evidence_data.get('data_sources', [])
                    for source in sources:
                        st.markdown(f"- {source}")
                
                with col2:
                    st.markdown("**分析方法:**")
                    methods = evidence_data.get('analysis_methods', [])
                    for method in methods:
                        st.markdown(f"- {method}")
                
                # 置信度指标
                st.markdown("<h4 class='sub-header'>📊 置信度指标</h4>", unsafe_allow_html=True)
                confidence_factors = evidence_data.get('confidence_factors', {})
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("数据质量", f"{confidence_factors.get('data_quality', 0):.2f}")
                with col2:
                    st.metric("模型可靠性", f"{confidence_factors.get('model_reliability', 0):.2f}")
                with col3:
                    st.metric("历史准确性", f"{confidence_factors.get('historical_accuracy', 0):.2f}")
                
            except Exception as e:
                st.markdown(f"<div class='error-card'><h4>❌ 处理失败: {str(e)}</h4></div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='warning-card'><h4>📤 请上传客户投诉PDF文件以开始处理</h4></div>", unsafe_allow_html=True)
        
        # 显示示例说明
        st.markdown("<h3 class='sub-header'>📝 使用说明</h3>", unsafe_allow_html=True)
        st.markdown("""
        1. 点击上方的"浏览文件"按钮选择您的客户投诉PDF文件
        2. 系统将自动提取文本内容并分析投诉信息
        3. 基于分析结果，系统将生成推荐的解决方案
        4. 您可以查看处理依据和置信度指标
        """)

def show_about_page():
    """关于页面"""
    st.markdown("<h2 class='sub-header'>ℹ️ 关于本系统</h2>", unsafe_allow_html=True)
    
    st.markdown("""
    ## 🎯 项目目标
    
    本项目旨在构建一个智能的客户投诉解决方案助手，通过融合图神经网络(GNN)、Transformer和强化学习技术，
    为质量管理领域的客户投诉提供智能化的解决方案推荐。
    
    ## 🔧 技术架构
    
    ### 核心组件
    1. **数据预处理模块** - 解析和清洗客户投诉数据
    2. **知识图谱构建** - 基于投诉数据构建实体关系图
    3. **图神经网络(GNN)** - 捕捉实体间的复杂关系
    4. **Transformer编码器** - 理解投诉文本的语义
    5. **强化学习模块** - 基于历史数据和奖励机制优化解决方案推荐
    6. **推理部署模块** - 提供API接口供实际应用调用
    
    ### 技术栈
    - **深度学习框架**: PyTorch、PyTorch Geometric
    - **自然语言处理**: Transformers (Hugging Face)
    - **图数据库**: NetworkX
    - **Web框架**: Streamlit
    - **数据处理**: NumPy、Pandas、Scikit-learn
    
    ## 🌟 系统优势
    
    - **多模态融合**: 结合结构化知识和文本语义
    - **智能推荐**: 基于强化学习优化解决方案质量
    - **可解释性**: 提供清晰的决策依据
    - **持续学习**: 根据用户反馈不断优化性能
    - **领域适应**: 专门针对质量管理领域设计
    
    ## 📞 联系方式
    
    如有任何问题或建议，请通过以下方式联系我们：
    - 提交Issue
    - 发送邮件至项目维护者
    """)
    
    st.markdown("<h3 class='sub-header'>📋 版本信息</h3>", unsafe_allow_html=True)
    st.markdown("""
    - 版本: 1.0.0
    - 发布日期: 2025年
    - 许可证: MIT
    """)

if __name__ == "__main__":
    main()