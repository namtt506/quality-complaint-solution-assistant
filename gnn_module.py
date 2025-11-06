import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv
from torch_geometric.data import Data
import numpy as np
import networkx as nx
from typing import Dict, List, Tuple, Optional

class GraphNeuralNetwork(nn.Module):
    """图神经网络模块，用于捕捉投诉实体间的关系"""
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, 
                 num_layers: int = 2, gnn_type: str = 'gcn'):
        """
        初始化GNN模块
        
        Args:
            input_dim: 输入特征维度
            hidden_dim: 隐藏层维度
            output_dim: 输出维度
            num_layers: GNN层数
            gnn_type: GNN类型 ('gcn', 'gat', 'sage')
        """
        super(GraphNeuralNetwork, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.gnn_type = gnn_type
        
        # 根据类型选择GNN层
        if gnn_type == 'gcn':
            gnn_layer = GCNConv
        elif gnn_type == 'gat':
            gnn_layer = GATConv
        elif gnn_type == 'sage':
            gnn_layer = SAGEConv
        else:
            raise ValueError(f"Unsupported GNN type: {gnn_type}")
        
        # 构建GNN层
        self.layers = nn.ModuleList()
        
        # 输入层
        self.layers.append(gnn_layer(input_dim, hidden_dim))
        
        # 隐藏层
        for _ in range(num_layers - 2):
            self.layers.append(gnn_layer(hidden_dim, hidden_dim))
        
        # 输出层
        if num_layers > 1:
            self.layers.append(gnn_layer(hidden_dim, output_dim))
        
        # 批归一化
        self.batch_norms = nn.ModuleList()
        for _ in range(num_layers - 1):
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        # Dropout
        self.dropout = nn.Dropout(0.1)
        
        # 输出激活函数
        self.activation = nn.ReLU()
        
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 节点特征矩阵 [num_nodes, input_dim]
            edge_index: 边索引 [2, num_edges]
            
        Returns:
            节点表示 [num_nodes, output_dim]
        """
        # 逐层传播
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index)
            
            # 最后一层不需要激活和归一化
            if i < len(self.layers) - 1:
                x = self.batch_norms[i](x)
                x = self.activation(x)
                x = self.dropout(x)
                
        return x

class MultiHeadGNN(nn.Module):
    """多头GNN模块，融合不同类型的GNN"""
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, 
                 num_heads: int = 3):
        """
        初始化多头GNN模块
        
        Args:
            input_dim: 输入特征维度
            hidden_dim: 隐藏层维度
            output_dim: 输出维度
            num_heads: 头数
        """
        super(MultiHeadGNN, self).__init__()
        
        self.num_heads = num_heads
        self.output_dim = output_dim
        
        # 创建不同类型的GNN头
        self.gnn_heads = nn.ModuleList([
            GraphNeuralNetwork(input_dim, hidden_dim, hidden_dim, 
                             num_layers=2, gnn_type='gcn'),
            GraphNeuralNetwork(input_dim, hidden_dim, hidden_dim, 
                             num_layers=2, gnn_type='gat'),
            GraphNeuralNetwork(input_dim, hidden_dim, hidden_dim, 
                             num_layers=2, gnn_type='sage')
        ][:num_heads])
        
        # 融合层
        self.fusion_layer = nn.Linear(hidden_dim * num_heads, output_dim)
        self.activation = nn.ReLU()
        
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 节点特征矩阵 [num_nodes, input_dim]
            edge_index: 边索引 [2, num_edges]
            
        Returns:
            节点表示 [num_nodes, output_dim]
        """
        # 多头GNN计算
        head_outputs = []
        for gnn_head in self.gnn_heads:
            head_output = gnn_head(x, edge_index)
            head_outputs.append(head_output)
        
        # 拼接多头输出
        concatenated = torch.cat(head_outputs, dim=1)
        
        # 融合
        fused = self.fusion_layer(concatenated)
        fused = self.activation(fused)
        
        return fused

class GraphAttentionFusion(nn.Module):
    """图注意力融合模块"""
    
    def __init__(self, gnn_dim: int, text_dim: int, fusion_dim: int):
        """
        初始化图注意力融合模块
        
        Args:
            gnn_dim: GNN输出维度
            text_dim: 文本特征维度
            fusion_dim: 融合后维度
        """
        super(GraphAttentionFusion, self).__init__()
        
        self.gnn_dim = gnn_dim
        self.text_dim = text_dim
        self.fusion_dim = fusion_dim
        
        # 投影层
        self.gnn_projection = nn.Linear(gnn_dim, fusion_dim)
        self.text_projection = nn.Linear(text_dim, fusion_dim)
        
        # 注意力机制
        self.attention_weights = nn.Linear(fusion_dim * 2, 2)
        self.softmax = nn.Softmax(dim=1)
        
        # 融合层
        self.fusion_layer = nn.Linear(fusion_dim * 2, fusion_dim)
        self.activation = nn.ReLU()
        
    def forward(self, gnn_features: torch.Tensor, 
                text_features: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            gnn_features: GNN特征 [batch_size, gnn_dim]
            text_features: 文本特征 [batch_size, text_dim]
            
        Returns:
            融合特征 [batch_size, fusion_dim]
        """
        # 特征投影
        gnn_proj = self.gnn_projection(gnn_features)
        text_proj = self.text_projection(text_features)
        
        # 计算注意力权重
        attention_input = torch.cat([gnn_proj, text_proj], dim=1)
        attention_scores = self.attention_weights(attention_input)
        attention_weights = self.softmax(attention_scores)
        
        # 加权融合
        weighted_gnn = gnn_proj * attention_weights[:, 0:1]
        weighted_text = text_proj * attention_weights[:, 1:2]
        fused = torch.cat([weighted_gnn, weighted_text], dim=1)
        
        # 最终融合
        output = self.fusion_layer(fused)
        output = self.activation(output)
        
        return output

def networkx_to_torch_data(graph: nx.Graph, 
                          node_features: Dict[str, np.ndarray]) -> Data:
    """
    将NetworkX图转换为PyTorch Geometric Data对象
    
    Args:
        graph: NetworkX图
        node_features: 节点特征字典
        
    Returns:
        PyTorch Geometric Data对象
    """
    # 节点映射
    node_mapping = {node: i for i, node in enumerate(graph.nodes())}
    
    # 节点特征矩阵
    feature_list = []
    for node in graph.nodes():
        if node in node_features:
            feature_list.append(node_features[node])
        else:
            # 如果没有特征，使用零向量
            feature_list.append(np.zeros_like(list(node_features.values())[0]))
    
    x = torch.FloatTensor(np.array(feature_list))
    
    # 边索引
    edge_index = []
    for edge in graph.edges():
        src_idx = node_mapping[edge[0]]
        dst_idx = node_mapping[edge[1]]
        edge_index.append([src_idx, dst_idx])
    
    edge_index = torch.LongTensor(edge_index).t().contiguous()
    
    return Data(x=x, edge_index=edge_index)

class ComplaintGNN(nn.Module):
    """完整的投诉GNN模型"""
    
    def __init__(self, node_feature_dim: int, text_feature_dim: int,
                 gnn_hidden_dim: int = 128, gnn_output_dim: int = 64,
                 fusion_dim: int = 128, num_gnn_heads: int = 3):
        """
        初始化投诉GNN模型
        
        Args:
            node_feature_dim: 节点特征维度
            text_feature_dim: 文本特征维度
            gnn_hidden_dim: GNN隐藏层维度
            gnn_output_dim: GNN输出维度
            fusion_dim: 融合维度
            num_gnn_heads: GNN头数
        """
        super(ComplaintGNN, self).__init__()
        
        # 多头GNN模块
        self.multi_head_gnn = MultiHeadGNN(
            input_dim=node_feature_dim,
            hidden_dim=gnn_hidden_dim,
            output_dim=gnn_output_dim,
            num_heads=num_gnn_heads
        )
        
        # 图注意力融合模块
        self.fusion_module = GraphAttentionFusion(
            gnn_dim=gnn_output_dim,
            text_dim=text_feature_dim,
            fusion_dim=fusion_dim
        )
        
        # 分类层（用于节点分类任务）
        self.classifier = nn.Linear(fusion_dim, 10)  # 假设有10类节点类型
        
    def forward(self, data: Data, text_features: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            data: 图数据
            text_features: 文本特征 [batch_size, text_feature_dim]
            
        Returns:
            节点表示 [num_nodes, fusion_dim]
        """
        # GNN编码
        gnn_output = self.multi_head_gnn(data.x, data.edge_index)
        
        # 特征融合（这里简化处理，实际应用中需要根据具体任务调整）
        # 假设我们只关心与文本相关的节点
        batch_size = text_features.size(0)
        if gnn_output.size(0) >= batch_size:
            gnn_subset = gnn_output[:batch_size]
        else:
            # 如果GNN输出节点数少于批次大小，进行填充
            padding = torch.zeros(batch_size - gnn_output.size(0), gnn_output.size(1))
            gnn_subset = torch.cat([gnn_output, padding], dim=0)
        
        # 融合GNN和文本特征
        fused_features = self.fusion_module(gnn_subset, text_features)
        
        return fused_features

def main():
    """主函数：演示GNN模块使用"""
    print("GNN模块演示")
    
    # 创建示例图数据
    # 这里只是演示，实际应用中需要从真实数据构建
    edge_index = torch.tensor([[0, 1, 1, 2],
                              [1, 0, 2, 1]], dtype=torch.long)
    x = torch.randn(3, 10)  # 3个节点，每个节点10维特征
    
    data = Data(x=x, edge_index=edge_index)
    
    # 创建GNN模型
    model = GraphNeuralNetwork(input_dim=10, hidden_dim=20, output_dim=5)
    
    # 前向传播
    output = model(data.x, data.edge_index)
    print(f"GNN输出形状: {output.shape}")
    
    # 创建多头GNN模型
    multi_head_model = MultiHeadGNN(input_dim=10, hidden_dim=20, output_dim=5)
    multi_head_output = multi_head_model(data.x, data.edge_index)
    print(f"多头GNN输出形状: {multi_head_output.shape}")
    
    print("GNN模块演示完成")

if __name__ == "__main__":
    main()