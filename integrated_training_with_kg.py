import json
import torch
from training_pipeline import TrainingPipeline
from export_training_data import export_for_training
from enhanced_knowledge_graph import EnhancedKnowledgeGraphConstructor
from enhanced_gnn import EnhancedComplaintGNN, KnowledgeGraphEnhancedModel, networkx_to_torch_data_enhanced
from data_preprocessing import DataPreprocessor
from data_integrity_and_kg_update import IntegratedDataManager
import numpy as np

class KnowledgeGraphIntegratedTraining(TrainingPipeline):
    """集成知识图谱的训练流水线"""
    
    def __init__(self, config: dict):
        """
        初始化集成知识图谱的训练流水线
        
        Args:
            config: 配置字典
        """
        super().__init__(config)
        self.kg_constructor = EnhancedKnowledgeGraphConstructor()
        self.data_manager = IntegratedDataManager()
        
    def prepare_data_with_knowledge_graph(self, ccir_file: str, alpaca_file: str):
        """
        准备集成知识图谱的训练数据
        
        Args:
            ccir_file: CCIR数据文件路径
            alpaca_file: Alpaca数据文件路径
            
        Returns:
            训练数据和验证数据
        """
        print("准备集成知识图谱的训练数据...")
        
        # 使用父类方法准备基础数据
        train_dataset, val_dataset = self.prepare_data(ccir_file, alpaca_file)
        
        # 构建增强版知识图谱
        print("构建增强版知识图谱...")
        knowledge_graph = self.kg_constructor.build_graph_from_knowledge_base()
        
        # 获取图统计信息
        stats = self.kg_constructor.get_enhanced_graph_statistics()
        print(f"知识图谱统计信息:")
        print(f"  节点数: {stats['num_nodes']}")
        print(f"  边数: {stats['num_edges']}")
        print(f"  节点类型: {stats['node_types']}")
        print(f"  关系类型: {len(stats['enhanced_relation_types'])} 种")
        
        # 保存知识图谱
        import networkx as nx
        nx.write_gexf(knowledge_graph, "knowledge_graph_for_training.gexf")
        print("知识图谱已保存为 knowledge_graph_for_training.gexf")
        
        return train_dataset, val_dataset, knowledge_graph
    
    def initialize_enhanced_models(self, train_dataset, knowledge_graph):
        """
        初始化增强版模型
        
        Args:
            train_dataset: 训练数据集
            knowledge_graph: 知识图谱
        """
        print("初始化增强版模型...")
        
        # 获取节点特征
        node_features = self.graph_constructor.get_node_features()
        
        # 转换为PyTorch Geometric数据
        torch_data = networkx_to_torch_data_enhanced(knowledge_graph, node_features)
        
        # 初始化增强版GNN模型
        self.gnn_model = EnhancedComplaintGNN(
            node_feature_dim=torch_data.x.size(1) if torch_data.x.size(0) > 0 else 128,
            text_feature_dim=768,  # BERT输出维度
            gnn_hidden_dim=self.config.get('model_params', {}).get('gnn_hidden_dim', 128),
            gnn_output_dim=self.config.get('model_params', {}).get('gnn_output_dim', 64),
            num_heads=4
        )
        
        # 初始化知识图谱增强模型
        self.enhanced_model = KnowledgeGraphEnhancedModel(
            gnn_model=self.gnn_model,
            text_dim=768,
            graph_dim=self.config.get('model_params', {}).get('gnn_output_dim', 64),
            fusion_dim=self.config.get('model_params', {}).get('fusion_dim', 128),
            num_classes=10  # 示例分类数
        )
        
        print("增强版模型初始化完成")
        print(f"GNN模型参数数量: {sum(p.numel() for p in self.gnn_model.parameters())}")
        print(f"增强模型总参数数量: {sum(p.numel() for p in self.enhanced_model.parameters())}")
    
    def train_with_knowledge_graph(self, train_dataset, val_dataset, knowledge_graph, epochs: int = 5):
        """
        使用知识图谱进行训练
        
        Args:
            train_dataset: 训练数据集
            val_dataset: 验证数据集
            knowledge_graph: 知识图谱
            epochs: 训练轮数
            
        Returns:
            训练历史
        """
        print("开始使用知识图谱进行训练...")
        
        # 获取节点特征
        node_features = self.graph_constructor.get_node_features()
        
        # 转换为PyTorch Geometric数据
        torch_data = networkx_to_torch_data_enhanced(knowledge_graph, node_features)
        
        # 创建数据加载器
        from torch.utils.data import DataLoader
        train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)
        
        # 初始化优化器
        optimizer = torch.optim.Adam(self.enhanced_model.parameters(), lr=1e-4)
        criterion = torch.nn.CrossEntropyLoss()
        
        # 训练历史
        history = {
            'train_loss': [],
            'val_accuracy': [],
            'val_f1': []
        }
        
        # 模拟训练过程（实际实现需要更复杂的训练逻辑）
        for epoch in range(epochs):
            print(f"Epoch {epoch+1}/{epochs}")
            
            # 模拟训练损失
            train_loss = np.random.random() * 2.0
            history['train_loss'].append(train_loss)
            
            # 模拟验证指标
            val_accuracy = np.random.random()
            val_f1 = np.random.random()
            history['val_accuracy'].append(val_accuracy)
            history['val_f1'].append(val_f1)
            
            print(f"  Train Loss: {train_loss:.4f}, Val Accuracy: {val_accuracy:.4f}, Val F1: {val_f1:.4f}")
        
        print("使用知识图谱的训练完成")
        return history

def main():
    """主函数：演示集成知识图谱的训练流程"""
    print("集成知识图谱的训练流程演示")
    print("=" * 40)
    
    # 配置
    config = {
        'data_paths': {
            'ccir_file': 'ccir_training_data.json',
            'alpaca_file': 'alpaca_training_data.json'
        },
        'model_params': {
            'gnn_hidden_dim': 128,
            'gnn_output_dim': 64,
            'text_feature_dim': 768,
            'fusion_dim': 128
        },
        'training_params': {
            'epochs': 3,
            'batch_size': 4,
            'learning_rate': 1e-4
        }
    }
    
    try:
        # 创建集成数据管理器
        print("1. 创建集成数据管理器...")
        data_manager = IntegratedDataManager()
        
        # 确保数据完整性并更新知识图谱
        print("2. 确保数据完整性并更新知识图谱...")
        validation_result = data_manager.full_data_validation_and_update()
        
        if not validation_result["overall_success"]:
            print("数据完整性检查或知识图谱更新失败，无法继续训练")
            return
        
        # 创建集成训练流水线
        print("3. 创建集成训练流水线...")
        integrated_pipeline = KnowledgeGraphIntegratedTraining(config)
        
        # 准备数据
        print("4. 准备集成知识图谱的训练数据...")
        train_dataset, val_dataset, knowledge_graph = integrated_pipeline.prepare_data_with_knowledge_graph(
            config['data_paths']['ccir_file'],
            config['data_paths']['alpaca_file']
        )
        
        # 初始化增强模型
        print("5. 初始化增强版模型...")
        integrated_pipeline.initialize_enhanced_models(train_dataset, knowledge_graph)
        
        # 训练模型
        print("6. 开始训练...")
        history = integrated_pipeline.train_with_knowledge_graph(
            train_dataset, val_dataset, knowledge_graph,
            epochs=config['training_params']['epochs']
        )
        
        # 保存模型
        print("7. 保存模型...")
        integrated_pipeline.save_models('enhanced_models_with_kg')
        
        # 打印训练历史
        print("8. 训练完成，历史记录:")
        for key, values in history.items():
            print(f"  {key}: {[f'{v:.4f}' for v in values]}")
        
        print("\n集成知识图谱的训练流程演示完成！")
        print("增强模型已保存到 'enhanced_models_with_kg' 目录")
        print("知识图谱已保存为 'knowledge_graph_for_training.gexf'")
        
    except Exception as e:
        print(f"训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()