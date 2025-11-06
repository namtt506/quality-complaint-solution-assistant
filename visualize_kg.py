import streamlit as st
import json
import networkx as nx
import matplotlib.pyplot as plt

# Set page config
st.set_page_config(page_title="知识图谱可视化", layout="wide")

# Title
st.title("知识图谱可视化")

# Load JSON data
@st.cache_data
def load_json_data(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

# Create graph from JSON data
def create_graph_from_json(data):
    G = nx.DiGraph()
    
    # Add nodes
    for item in data.get('@graph', []):
        node_id = item.get('@id', '').split(':')[-1]
        node_type = item.get('@type', '').split(':')[-1]
        
        if node_id and node_type:
            # Extract properties
            properties = {}
            for key, value in item.items():
                if not key.startswith('@'):
                    if isinstance(value, list):
                        properties[key.split(':')[-1]] = ', '.join(map(str, value))
                    else:
                        properties[key.split(':')[-1]] = str(value)
            
            G.add_node(node_id, type=node_type, **properties)
    
    # Add edges (relationships)
    for item in data.get('@graph', []):
        node_id = item.get('@id', '').split(':')[-1]
        node_type = item.get('@type', '').split(':')[-1]
        
        if node_type == 'CustomerComplaint':
            # Add relationship to reporter
            if 'receivedBy' in item:
                reporter_id = item['receivedBy'].split(':')[-1]
                G.add_edge(node_id, reporter_id, relationship='REPORTED_BY')
            
            # Add relationship to product
            if 'product' in item:
                product_id = item['product'].split(':')[-1]
                G.add_edge(node_id, product_id, relationship='ABOUT')
        
        elif node_type in ['CorrectiveAction', 'PreventiveAction']:
            # Add relationship to owner
            if 'owner' in item:
                owner_id = item['owner'].split(':')[-1]
                G.add_edge(node_id, owner_id, relationship='ASSIGNED_TO')
    
    return G

# Visualize graph
def visualize_graph(G, node_types=None):
    if len(G.nodes()) == 0:
        st.warning("图中没有节点")
        return
    
    # Filter nodes by type if specified
    if node_types:
        nodes_to_show = [n for n, attr in G.nodes(data=True) if attr.get('type') in node_types]
        G = G.subgraph(nodes_to_show)
    
    # Create layout
    pos = nx.spring_layout(G, k=1, iterations=50)
    
    # Draw nodes
    plt.figure(figsize=(12, 8))
    
    # Color nodes by type
    node_colors = []
    type_colors = {
        'CustomerComplaint': 'red',
        'Product': 'blue',
        'Person': 'green',
        'RootCause': 'orange',
        'CorrectiveAction': 'purple',
        'PreventiveAction': 'brown'
    }
    
    for node in G.nodes():
        node_type = G.nodes[node].get('type', 'Unknown')
        node_colors.append(type_colors.get(node_type, 'gray'))
    
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=800, alpha=0.7)
    
    # Draw edges
    nx.draw_networkx_edges(G, pos, arrowstyle='->', arrowsize=20, edge_color='gray', alpha=0.5)
    
    # Draw labels
    labels = {node: f"{node}\n({G.nodes[node].get('type', 'Unknown')})" for node in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels, font_size=8)
    
    # Draw edge labels
    edge_labels = nx.get_edge_attributes(G, 'relationship')
    nx.draw_networkx_edge_labels(G, pos, edge_labels, font_size=6)
    
    plt.title("知识图谱")
    plt.axis('off')
    st.pyplot(plt)

# Main app
def main():
    # File selection
    file_options = {
        "graph1_sample.json": "样本数据 1",
        "graph2_sample.json": "样本数据 2"
    }
    
    selected_file = st.selectbox("选择数据文件", list(file_options.keys()), format_func=lambda x: file_options[x])
    
    try:
        # Load data
        data = load_json_data(selected_file)
        st.success(f"成功加载 {selected_file}")
        
        # Create graph
        G = create_graph_from_json(data)
        st.info(f"图中包含 {len(G.nodes())} 个节点和 {len(G.edges())} 条边")
        
        # Node type filter
        all_node_types = list(set(nx.get_node_attributes(G, 'type').values()))
        selected_types = st.multiselect("选择要显示的节点类型", all_node_types, default=all_node_types)
        
        # Visualize
        visualize_graph(G, selected_types if selected_types else None)
        
        # Show node details
        st.subheader("节点详情")
        for node in G.nodes():
            if not selected_types or G.nodes[node].get('type') in selected_types:
                with st.expander(f"{node} ({G.nodes[node].get('type', 'Unknown')})"):
                    for key, value in G.nodes[node].items():
                        if key != 'type':
                            st.write(f"**{key}:** {value}")
        
        # Show relationship details
        st.subheader("关系详情")
        for edge in G.edges(data=True):
            source, target, data = edge
            if (not selected_types or 
                (G.nodes[source].get('type') in selected_types and 
                 G.nodes[target].get('type') in selected_types)):
                st.write(f"{source} --{data.get('relationship', 'RELATED_TO')}--> {target}")
                
    except FileNotFoundError:
        st.error(f"文件 {selected_file} 未找到")
    except json.JSONDecodeError:
        st.error(f"文件 {selected_file} 不是有效的JSON格式")
    except Exception as e:
        st.error(f"处理文件时出错: {str(e)}")

if __name__ == "__main__":
    main()