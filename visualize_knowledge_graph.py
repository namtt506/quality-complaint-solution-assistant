import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import json
from enhanced_knowledge_graph import EnhancedKnowledgeGraphConstructor

def visualize_knowledge_graph(gexf_file: str, output_image: str = "knowledge_graph.png"):
    """
    可视化知识图谱
    
    Args:
        gexf_file: GEXF格式的知识图谱文件
        output_image: 输出图像文件名
    """
    # 读取知识图谱
    graph = nx.read_gexf(gexf_file)
    
    # 设置图形大小
    plt.figure(figsize=(16, 12))
    
    # 计算节点布局
    pos = nx.spring_layout(graph, k=1, iterations=50)
    
    # 根据节点类型设置不同颜色
    node_colors = []
    node_labels = {}
    
    for node, attr in graph.nodes(data=True):
        node_type = attr.get('type', 'unknown')
        
        # 设置颜色
        color_map = {
            'complaint': 'red',
            'product': 'blue',
            'person': 'green',
            'root_cause': 'orange',
            'corrective_action': 'purple',
            'preventive_action': 'brown',
            'unknown': 'gray'
        }
        node_colors.append(color_map.get(node_type, 'gray'))
        
        # 设置标签
        if node_type == 'complaint':
            node_labels[node] = f"C:{attr.get('complaint_id', node[:8])}"
        elif node_type == 'product':
            node_labels[node] = f"P:{attr.get('name', node[:8])}"
        elif node_type == 'person':
            node_labels[node] = f"Person:{attr.get('name', node[:8])}"
        elif node_type == 'root_cause':
            desc = attr.get('description', '')
            node_labels[node] = f"Cause:{desc[:15]}..." if len(desc) > 15 else f"Cause:{desc}"
        elif node_type in ['corrective_action', 'preventive_action']:
            desc = attr.get('description', '')
            node_labels[node] = f"Action:{desc[:15]}..." if len(desc) > 15 else f"Action:{desc}"
        else:
            node_labels[node] = node[:8]
    
    # 绘制节点
    nx.draw_networkx_nodes(graph, pos, node_color=node_colors, node_size=800, alpha=0.8)
    
    # 绘制边
    nx.draw_networkx_edges(graph, pos, width=1.0, alpha=0.5, edge_color='gray')
    
    # 绘制标签
    nx.draw_networkx_labels(graph, pos, labels=node_labels, font_size=8)
    
    # 绘制边标签
    edge_labels = nx.get_edge_attributes(graph, 'relation')
    nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels, font_size=6)
    
    # 设置标题和图例
    plt.title("客户投诉知识图谱", fontsize=16, pad=20)
    
    # 创建图例
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=10, label='投诉'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=10, label='产品'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='green', markersize=10, label='人员'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='orange', markersize=10, label='根本原因'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='purple', markersize=10, label='纠正措施'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='brown', markersize=10, label='预防措施')
    ]
    plt.legend(handles=legend_elements, loc='upper right')
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图像
    plt.savefig(output_image, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"知识图谱可视化图像已保存为 {output_image}")

def main():
    """主函数：演示知识图谱可视化"""
    print("知识图谱可视化演示")
    print("=" * 20)
    
    try:
        # 可视化增强版知识图谱
        print("可视化增强版知识图谱...")
        visualize_knowledge_graph("knowledge_graph_for_training.gexf", "enhanced_knowledge_graph.png")
        
        print("知识图谱可视化完成！")
        
    except FileNotFoundError:
        print("未找到知识图谱文件，请先运行集成训练脚本生成图谱文件")
    except Exception as e:
        print(f"可视化过程中出现错误: {e}")

if __name__ == "__main__":
    main()