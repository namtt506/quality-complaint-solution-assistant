import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertTokenizer, BertModel
from typing import List, Dict, Tuple, Optional
import numpy as np

class ComplaintTextEncoder(nn.Module):
    """投诉文本编码器，基于BERT的Transformer架构"""
    
    def __init__(self, model_name: str = 'bert-base-uncased', 
                 max_length: int = 512, freeze_bert: bool = False):
        """
        初始化文本编码器
        
        Args:
            model_name: 预训练BERT模型名称
            max_length: 最大序列长度
            freeze_bert: 是否冻结BERT参数
        """
        super(ComplaintTextEncoder, self).__init__()
        
        self.max_length = max_length
        
        # 加载预训练BERT模型和分词器
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.bert = BertModel.from_pretrained(model_name)
        
        # 冻结BERT参数（可选）
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
        
        # 分类头（用于文本分类任务）
        self.classifier = nn.Linear(self.bert.config.hidden_size, 128)
        self.activation = nn.ReLU()
        
    def forward(self, input_ids: torch.Tensor, 
                attention_mask: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            input_ids: 输入token ID [batch_size, seq_length]
            attention_mask: 注意力掩码 [batch_size, seq_length]
            
        Returns:
            文本表示 [batch_size, 128]
        """
        # BERT编码
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        
        # 使用[CLS]标记的表示
        cls_output = outputs.last_hidden_state[:, 0, :]  # [batch_size, hidden_size]
        
        # 分类头
        text_embedding = self.classifier(cls_output)
        text_embedding = self.activation(text_embedding)
        
        return text_embedding
    
    def encode_text(self, texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        编码文本列表
        
        Args:
            texts: 文本列表
            
        Returns:
            input_ids: 输入token ID [batch_size, seq_length]
            attention_mask: 注意力掩码 [batch_size, seq_length]
        """
        # 分词和编码
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return encoded['input_ids'], encoded['attention_mask']

class MultiHeadSelfAttention(nn.Module):
    """多头自注意力机制"""
    
    def __init__(self, d_model: int, num_heads: int):
        """
        初始化多头自注意力
        
        Args:
            d_model: 模型维度
            num_heads: 注意力头数
        """
        super(MultiHeadSelfAttention, self).__init__()
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # 线性变换
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入序列 [batch_size, seq_length, d_model]
            mask: 注意力掩码 [batch_size, seq_length, seq_length]
            
        Returns:
            注意力输出 [batch_size, seq_length, d_model]
        """
        batch_size, seq_length, _ = x.size()
        
        # 线性变换
        Q = self.W_q(x).view(batch_size, seq_length, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, seq_length, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, seq_length, self.num_heads, self.d_k).transpose(1, 2)
        
        # 计算注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.d_k)
        
        # 应用掩码
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # 注意力权重
        attention_weights = F.softmax(scores, dim=-1)
        
        # 加权求和
        attention_output = torch.matmul(attention_weights, V)
        
        # 重塑和输出变换
        attention_output = attention_output.transpose(1, 2).contiguous().view(
            batch_size, seq_length, self.d_model)
        output = self.W_o(attention_output)
        
        return output

class TransformerEncoderLayer(nn.Module):
    """Transformer编码器层"""
    
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        """
        初始化编码器层
        
        Args:
            d_model: 模型维度
            num_heads: 注意力头数
            d_ff: 前馈网络维度
            dropout: Dropout率
        """
        super(TransformerEncoderLayer, self).__init__()
        
        self.self_attention = MultiHeadSelfAttention(d_model, num_heads)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )
        
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入序列 [batch_size, seq_length, d_model]
            mask: 注意力掩码 [batch_size, seq_length, seq_length]
            
        Returns:
            编码器输出 [batch_size, seq_length, d_model]
        """
        # 自注意力子层
        attention_output = self.self_attention(x, mask)
        attention_output = self.dropout(attention_output)
        x = self.layer_norm1(x + attention_output)
        
        # 前馈子层
        ff_output = self.feed_forward(x)
        ff_output = self.dropout(ff_output)
        x = self.layer_norm2(x + ff_output)
        
        return x

class ComplaintTransformer(nn.Module):
    """完整的投诉Transformer模型"""
    
    def __init__(self, vocab_size: int, d_model: int = 512, num_heads: int = 8,
                 num_layers: int = 6, d_ff: int = 2048, max_length: int = 512,
                 num_classes: int = 10, dropout: float = 0.1):
        """
        初始化投诉Transformer模型
        
        Args:
            vocab_size: 词汇表大小
            d_model: 模型维度
            num_heads: 注意力头数
            num_layers: 编码器层数
            d_ff: 前馈网络维度
            max_length: 最大序列长度
            num_classes: 分类类别数
            dropout: Dropout率
        """
        super(ComplaintTransformer, self).__init__()
        
        self.d_model = d_model
        self.max_length = max_length
        
        # 词嵌入层
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = self.create_positional_encoding(max_length, d_model)
        
        # 编码器层
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # 输出层
        self.output_layer = nn.Linear(d_model, num_classes)
        self.dropout = nn.Dropout(dropout)
        
    def create_positional_encoding(self, max_length: int, d_model: int) -> torch.Tensor:
        """
        创建位置编码
        
        Args:
            max_length: 最大序列长度
            d_model: 模型维度
            
        Returns:
            位置编码 [max_length, d_model]
        """
        pe = torch.zeros(max_length, d_model)
        position = torch.arange(0, max_length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入序列 [batch_size, seq_length]
            mask: 注意力掩码 [batch_size, seq_length, seq_length]
            
        Returns:
            输出 [batch_size, num_classes]
        """
        batch_size, seq_length = x.size()
        
        # 词嵌入和位置编码
        x = self.embedding(x) * np.sqrt(self.d_model)
        x = x + self.positional_encoding[:, :seq_length, :].to(x.device)
        x = self.dropout(x)
        
        # 编码器层
        for layer in self.encoder_layers:
            x = layer(x, mask)
        
        # 使用第一个位置的输出进行分类
        output = self.output_layer(x[:, 0, :])
        return output

class TextGraphFusion(nn.Module):
    """文本和图结构特征融合模块"""
    
    def __init__(self, text_dim: int, graph_dim: int, fusion_dim: int):
        """
        初始化融合模块
        
        Args:
            text_dim: 文本特征维度
            graph_dim: 图特征维度
            fusion_dim: 融合后维度
        """
        super(TextGraphFusion, self).__init__()
        
        self.text_dim = text_dim
        self.graph_dim = graph_dim
        self.fusion_dim = fusion_dim
        
        # 投影层
        self.text_projection = nn.Linear(text_dim, fusion_dim)
        self.graph_projection = nn.Linear(graph_dim, fusion_dim)
        
        # 门控机制
        self.gate = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.Sigmoid()
        )
        
        # 融合层
        self.fusion_layer = nn.Linear(fusion_dim * 2, fusion_dim)
        self.activation = nn.ReLU()
        
    def forward(self, text_features: torch.Tensor, 
                graph_features: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            text_features: 文本特征 [batch_size, text_dim]
            graph_features: 图特征 [batch_size, graph_dim]
            
        Returns:
            融合特征 [batch_size, fusion_dim]
        """
        # 特征投影
        text_proj = self.text_projection(text_features)
        graph_proj = self.graph_projection(graph_features)
        
        # 门控机制
        gate_input = torch.cat([text_proj, graph_proj], dim=1)
        gate_weight = self.gate(gate_input)
        
        # 加权融合
        weighted_text = text_proj * gate_weight
        weighted_graph = graph_proj * (1 - gate_weight)
        fused = torch.cat([weighted_text, weighted_graph], dim=1)
        
        # 最终融合
        output = self.fusion_layer(fused)
        output = self.activation(output)
        
        return output

class ComplaintUnderstandingModel(nn.Module):
    """完整的投诉理解模型"""
    
    def __init__(self, bert_model_name: str = 'bert-base-uncased',
                 text_dim: int = 768, graph_dim: int = 128, 
                 fusion_dim: int = 256, num_classes: int = 10):
        """
        初始化投诉理解模型
        
        Args:
            bert_model_name: BERT模型名称
            text_dim: 文本特征维度
            graph_dim: 图特征维度
            fusion_dim: 融合维度
            num_classes: 分类类别数
        """
        super(ComplaintUnderstandingModel, self).__init__()
        
        # 文本编码器
        self.text_encoder = ComplaintTextEncoder(bert_model_name)
        
        # 图编码器（简化版本，实际应用中应该使用之前实现的GNN模块）
        self.graph_encoder = nn.Linear(graph_dim, graph_dim)
        
        # 特征融合模块
        self.fusion_module = TextGraphFusion(text_dim, graph_dim, fusion_dim)
        
        # 分类层
        self.classifier = nn.Linear(fusion_dim, num_classes)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                graph_features: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            input_ids: 输入token ID [batch_size, seq_length]
            attention_mask: 注意力掩码 [batch_size, seq_length]
            graph_features: 图特征 [batch_size, graph_dim]
            
        Returns:
            分类输出 [batch_size, num_classes]
        """
        # 文本编码
        text_features = self.text_encoder(input_ids, attention_mask)
        
        # 图编码
        graph_features = self.graph_encoder(graph_features)
        
        # 特征融合
        fused_features = self.fusion_module(text_features, graph_features)
        
        # 分类
        output = self.classifier(self.dropout(fused_features))
        
        return output

def main():
    """主函数：演示Transformer模块使用"""
    print("Transformer模块演示")
    
    # 创建示例数据
    batch_size = 2
    seq_length = 10
    vocab_size = 1000
    
    # 随机输入
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_length))
    attention_mask = torch.ones(batch_size, seq_length)
    
    # 创建Transformer编码器
    transformer = ComplaintTransformer(vocab_size=vocab_size, d_model=128, num_heads=4)
    
    # 前向传播
    output = transformer(input_ids)
    print(f"Transformer输出形状: {output.shape}")
    
    # 创建文本编码器（需要网络连接下载预训练模型）
    try:
        text_encoder = ComplaintTextEncoder()
        print("文本编码器创建成功")
    except Exception as e:
        print(f"文本编码器创建失败: {e}")
        print("请确保网络连接正常以下载预训练模型")
    
    print("Transformer模块演示完成")

if __name__ == "__main__":
    main()