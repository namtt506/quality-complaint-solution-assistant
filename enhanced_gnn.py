import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool
from torch_geometric.data import Data
import networkx as nx
import numpy as np
from typing import Dict, List, Tuple, Any
import json

class EnhancedComplaintGNN(nn.Module):
    """增强版投诉GNN模型，更好地利用知识图谱"""
    
    def __init__(self, node_feature_dim: int, text_feature_dim: int, 
                 gnn_hidden_dim: int, gnn_output_dim: int, num_heads: int = 4):
        """
        初始化增强版投诉GNN模型
        
        Args:
            node_feature_dim: 节点特征维度
            text_feature_dim: 文本特征维度
            gnn_hidden_dim: GNN隐藏层维度
            gnn_output_dim: GNN输出维度
            num_heads: 注意力头数（用于GAT）
        """
        super(EnhancedComplaintGNN, self).__init__()
        
        self.node_feature_dim = node_feature_dim
        self.text_feature_dim = text_feature_dim
        self.gnn_hidden_dim = gnn_hidden_dim
        self.gnn_output_dim = gnn_output_dim
        self.num_heads = num_heads
        
        # 多层GAT卷积层（比GCN更好的捕捉关系）
        self.conv1 = GATConv(node_feature_dim, gnn_hidden_dim, heads=num_heads, dropout=0.1)
        self.conv2 = GATConv(gnn_hidden_dim * num_heads, gnn_hidden_dim, heads=num_heads, dropout=0.1)
        self.conv3 = GATConv(gnn_hidden_dim * num_heads, gnn_output_dim, heads=1, dropout=0.1)
        
        # 批量归一化
        self.bn1 = nn.BatchNorm1d(gnn_hidden_dim * num_heads)
        self.bn2 = nn.BatchNorm1d(gnn_hidden_dim * num_heads)
        self.bn3 = nn.BatchNorm1d(gnn_output_dim)
        
        # 注意力机制用于融合节点特征
        self.attention = nn.MultiheadAttention(
            embed_dim=gnn_output_dim, 
            num_heads=1, 
            dropout=0.1
        )
        
        # 输出层
        self.output_layer = nn.Linear(gnn_output_dim, gnn_output_dim)
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, data: Data) -> torch.Tensor:
        """
        前向传播
        
        Args:
            data: 图数据
            
        Returns:
            节点嵌入表示
        """
        x, edge_index, batch = data.x, data.edge_index, data.batch
        
        # 第一层GAT
        x = self.conv1(x, edge_index)
        x = F.relu(self.bn1(x))
        x = self.dropout(x)
        
        # 第二层GAT
        x = self.conv2(x, edge_index)
        x = F.relu(self.bn2(x))
        x = self.dropout(x)
        
        # 第三层GAT
        x = self.conv3(x, edge_index)
        x = F.relu(self.bn3(x))
        
        # 全局池化获取图表示
        graph_embedding = global_mean_pool(x, batch)
        
        # 应用注意力机制
        graph_embedding = graph_embedding.unsqueeze(0)  # 添加序列维度
        attended_embedding, _ = self.attention(
            graph_embedding, graph_embedding, graph_embedding
        )
        attended_embedding = attended_embedding.squeeze(0)
        
        # 输出层
        output = self.output_layer(attended_embedding)
        output = F.relu(output)
        
        return output

class KnowledgeGraphEnhancedModel(nn.Module):
    """结合知识图谱的增强模型"""
    
    def __init__(self, gnn_model: EnhancedComplaintGNN, 
                 text_dim: int, graph_dim: int, fusion_dim: int, num_classes: int):
        """
        初始化知识图谱增强模型
        
        Args:
            gnn_model: 增强版GNN模型
            text_dim: 文本特征维度
            graph_dim: 图特征维度
            fusion_dim: 融合维度
            num_classes: 分类数
        """
        super(KnowledgeGraphEnhancedModel, self).__init__()
        
        self.gnn_model = gnn_model
        
        # 文本编码器
        self.text_encoder = nn.Linear(text_dim, fusion_dim // 2)
        
        # 图编码器
        self.graph_encoder = nn.Linear(graph_dim, fusion_dim // 2)
        
        # 特征融合层
        self.fusion_layer = nn.Linear(fusion_dim, fusion_dim)
        
        # 注意力机制融合文本和图特征
        self.text_graph_attention = nn.MultiheadAttention(
            embed_dim=fusion_dim // 2,
            num_heads=2,
            dropout=0.1
        )
        
        # 分类层
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(fusion_dim // 2, num_classes)
        )
        
    def forward(self, text_features: torch.Tensor, graph_data: Data) -> torch.Tensor:
        """
        前向传播
        
        Args:
            text_features: 文本特征
            graph_data: 图数据
            
        Returns:
            分类输出
        """
        # 获取图嵌入
        graph_embedding = self.gnn_model(graph_data)
        
        # 编码文本特征
        text_encoded = F.relu(self.text_encoder(text_features))
        
        # 编码图特征
        graph_encoded = F.relu(self.graph_encoder(graph_embedding))
        
        # 融合特征
        combined_features = torch.cat([text_encoded, graph_encoded], dim=-1)
        fused_features = F.relu(self.fusion_layer(combined_features))
        
        # 分类
        output = self.classifier(fused_features)
        
        return output

def networkx_to_torch_data_enhanced(graph: nx.DiGraph, 
                                   node_features: Dict[str, np.ndarray]) -> Data:
    """
    将NetworkX图转换为PyTorch Geometric数据（增强版）
    
    Args:
        graph: NetworkX图
        node_features: 节点特征字典
        
    Returns:
        PyTorch Geometric数据
    """
    # 节点映射
    node_mapping = {node: i for i, node in enumerate(graph.nodes())}
    
    # 节点特征矩阵
    num_nodes = len(graph.nodes())
    feature_dim = next(iter(node_features.values())).shape[0] if node_features else 0
    x = torch.zeros((num_nodes, feature_dim), dtype=torch.float)
    
    for node, idx in node_mapping.items():
        if node in node_features:
            x[idx] = torch.tensor(node_features[node], dtype=torch.float)
    
    # 边索引
    edge_index = []
    edge_attrs = []
    
    for u, v, attr in graph.edges(data=True):
        if u in node_mapping and v in node_mapping:
            edge_index.append([node_mapping[u], node_mapping[v]])
            # 可以添加边属性（如果需要）
            edge_attrs.append(1.0)  # 简化实现
    
    if edge_index:
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    
    # 创建PyTorch Geometric数据
    data = Data(x=x, edge_index=edge_index)
    
    return data

def main():
    """主函数：演示增强版GNN模型"""
    print("增强版GNN模型演示")
    print("=" * 30)
    
    try:
        # 创建示例数据
        print("创建增强版GNN模型...")
        gnn_model = EnhancedComplaintGNN(
            node_feature_dim=128,
            text_feature_dim=768,
            gnn_hidden_dim=64,
            gnn_output_dim=32
        )
        
        enhanced_model = KnowledgeGraphEnhancedModel(
            gnn_model=gnn_model,
            text_dim=768,
            graph_dim=32,
            fusion_dim=128,
            num_classes=10
        )
        
        print("增强版GNN模型创建成功")
        print(f"GNN模型参数数量: {sum(p.numel() for p in gnn_model.parameters())}")
        print(f"增强模型总参数数量: {sum(p.numel() for p in enhanced_model.parameters())}")
        
        # 测试前向传播
        print("\n测试前向传播...")
        text_features = torch.randn(1, 768)
        # 创建简单的图数据用于测试
        x = torch.randn(5, 128)
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
        graph_data = Data(x=x, edge_index=edge_index)
        
        with torch.no_grad():
            output = enhanced_model(text_features, graph_data)
            print(f"输出形状: {output.shape}")
        
        print("前向传播测试成功")
        
    except Exception as e:
        print(f"演示过程中出现错误: {e}")

if __name__ == "__main__":
    main()