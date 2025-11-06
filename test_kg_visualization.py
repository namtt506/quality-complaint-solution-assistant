import streamlit as st
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from knowledge_base import KnowledgeBase
from enhanced_knowledge_graph import EnhancedKnowledgeGraphConstructor

def test_kg_visualization():
    """测试知识图谱可视化功能"""
    st.title("知识图谱可视化测试")
    
    # 初始化知识库
    kb = KnowledgeBase()
    
    # 获取统计信息
    stats = kb.get_statistics()
    st.subheader("知识库统计")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("总文件数", stats["total_files"])
    with col2:
        st.metric("总大小", f"{stats['total_size']//1024//1024} MB")
    with col3:
        st.metric("文件类型", len(stats["file_types"]))
    
    # 获取解析数据
    parsed_data = kb.get_parsed_data_for_training()
    st.metric("已解析文件数", len(parsed_data))
    
    if len(parsed_data) < 2:
        st.warning("需要至少2个已解析的文件才能构建有意义的知识图谱。")
        return
    
    # 构建知识图谱
    with st.spinner("正在构建知识图谱..."):
        try:
            graph_constructor = EnhancedKnowledgeGraphConstructor()
            knowledge_graph = graph_constructor.build_graph_from_knowledge_base()
            
            # 获取统计信息
            stats = graph_constructor.get_enhanced_graph_statistics()
            
            # 显示图统计信息
            st.subheader("图统计信息")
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
            st.subheader("节点类型分布")
            node_types_data = list(stats['node_types'].items())
            node_types_df = pd.DataFrame({
                '节点类型': [item[0] for item in node_types_data],
                '数量': [item[1] for item in node_types_data]
            })
            st.dataframe(node_types_df, use_container_width=True)
            
            # 显示关系类型分布
            st.subheader("关系类型分布")
            relation_types_data = list(stats['enhanced_relation_types'].items())
            relation_types_df = pd.DataFrame({
                '关系类型': [item[0] for item in relation_types_data],
                '数量': [item[1] for item in relation_types_data]
            })
            st.dataframe(relation_types_df, use_container_width=True)
            
            # 可视化图谱
            st.subheader("知识图谱可视化")
            
            # 限制显示的节点数量以避免图表过于复杂
            display_graph = knowledge_graph.copy()
            if len(display_graph.nodes()) > 50:
                # 只显示前50个节点
                nodes_to_keep = list(display_graph.nodes())[:50]
                display_graph = display_graph.subgraph(nodes_to_keep)
            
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
            
            plt.title("知识图谱可视化")
            plt.axis('off')
            st.pyplot(fig)
            
        except Exception as e:
            st.error(f"构建知识图谱时出现错误: {str(e)}")

if __name__ == "__main__":
    test_kg_visualization()