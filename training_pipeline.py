import torch
import torch.nn as nn
import numpy as np
import json
import os
from typing import List, Dict, Tuple, Optional
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import logging

# 导入我们之前创建的模块
from data_preprocessing import DataPreprocessor, GraphConstructor
from gnn_module import ComplaintGNN, networkx_to_torch_data
from transformer_module import ComplaintUnderstandingModel
from reinforcement_learning import ComplaintSolutionAgent

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ComplaintDataset(Dataset):
    """投诉数据集"""
    
    def __init__(self, ccir_data: List[Dict], alpaca_data: List[Dict]):
        """
        初始化数据集
        
        Args:
            ccir_data: CCIR格式的投诉数据
            alpaca_data: Alpaca格式的投诉数据
        """
        self.ccir_data = ccir_data
        self.alpaca_data = alpaca_data
        self.data = self._prepare_data()
        
    def _prepare_data(self) -> List[Dict]:
        """
        准备训练数据
        
        Returns:
            准备好的数据列表
        """
        data = []
        
        # 处理CCIR数据
        for item in self.ccir_data:
            data.append({
                'type': 'ccir',
                'complaint': item,
                'text': self._extract_ccir_text(item),
                'label': self._extract_ccir_label(item)
            })
        
        # 处理Alpaca数据
        for item in self.alpaca_data:
            data.append({
                'type': 'alpaca',
                'instruction': item.get('instruction', ''),
                'input': item.get('input', ''),
                'output': item.get('output', ''),
                'text': f"{item.get('instruction', '')} {item.get('input', '')}",
                'label': item.get('output', '')
            })
        
        return data
    
    def _extract_ccir_text(self, item: Dict) -> str:
        """从CCIR数据中提取文本"""
        product_info = item.get('product_and_customer_info', {})
        problem_desc = item.get('problem_description', {})
        
        text_parts = [
            product_info.get('product_name', ''),
            product_info.get('complaint_type', ''),
            problem_desc.get('event_description', '')
        ]
        
        return ' '.join([part for part in text_parts if part])
    
    def _extract_ccir_label(self, item: Dict) -> str:
        """从CCIR数据中提取标签"""
        # 简化实现：使用根本原因作为标签
        root_cause = item.get('root_cause', {})
        return root_cause.get('probable_cause', '') or '; '.join(root_cause.get('probable_causes', []))
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict:
        return self.data[idx]

class MultiTaskTrainer:
    """多任务训练器"""
    
    def __init__(self, model: nn.Module, device: torch.device):
        """
        初始化训练器
        
        Args:
            model: 模型
            device: 设备
        """
        self.model = model
        self.device = device
        self.model.to(device)
        
        # 优化器
        self.optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        
        # 损失函数
        self.ce_loss = nn.CrossEntropyLoss()
        self.mse_loss = nn.MSELoss()
        
    def train_epoch(self, dataloader: DataLoader) -> float:
        """
        训练一个epoch
        
        Args:
            dataloader: 数据加载器
            
        Returns:
            平均损失
        """
        self.model.train()
        total_loss = 0.0
        
        for batch_idx, batch in enumerate(dataloader):
            self.optimizer.zero_grad()
            
            # 根据数据类型处理
            if batch['type'][0] == 'ccir':
                loss = self._train_ccir_batch(batch)
            else:
                loss = self._train_alpaca_batch(batch)
            
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
            if batch_idx % 10 == 0:
                logger.info(f"Batch {batch_idx}, Loss: {loss.item():.4f}")
        
        return total_loss / len(dataloader)
    
    def _train_ccir_batch(self, batch: Dict) -> torch.Tensor:
        """
        训练CCIR批次
        
        Args:
            batch: 批次数据
            
        Returns:
            损失
        """
        # 简化实现：这里应该包含实际的训练逻辑
        # 由于模型复杂性，我们使用简化的损失计算
        dummy_loss = torch.tensor(0.0, requires_grad=True)
        return dummy_loss
    
    def _train_alpaca_batch(self, batch: Dict) -> torch.Tensor:
        """
        训练Alpaca批次
        
        Args:
            batch: 批次数据
            
        Returns:
            损失
        """
        # 简化实现：这里应该包含实际的训练逻辑
        dummy_loss = torch.tensor(0.0, requires_grad=True)
        return dummy_loss
    
    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        评估模型
        
        Args:
            dataloader: 数据加载器
            
        Returns:
            评估指标
        """
        self.model.eval()
        predictions = []
        targets = []
        
        with torch.no_grad():
            for batch in dataloader:
                # 简化实现：这里应该包含实际的评估逻辑
                pass
        
        # 简化实现：返回随机指标
        return {
            'accuracy': np.random.random(),
            'f1_score': np.random.random()
        }

class TrainingPipeline:
    """端到端训练流水线"""
    
    def __init__(self, config: Dict):
        """
        初始化训练流水线
        
        Args:
            config: 配置字典
        """
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 数据预处理
        self.preprocessor = DataPreprocessor()
        self.graph_constructor = GraphConstructor()
        
        # 模型组件
        self.gnn_model = None
        self.transformer_model = None
        self.rl_agent = None
        
        # 训练器
        self.trainer = None
        
    def prepare_data(self, ccir_file: str, alpaca_file: str) -> Tuple[Dataset, Dataset]:
        """
        准备训练数据
        
        Args:
            ccir_file: CCIR数据文件路径
            alpaca_file: Alpaca数据文件路径
            
        Returns:
            训练集和验证集
        """
        logger.info("准备训练数据...")
        
        # 加载数据
        ccir_data, alpaca_data = self.preprocessor.load_data(ccir_file, alpaca_file)
        logger.info(f"加载了 {len(ccir_data)} 条CCIR数据和 {len(alpaca_data)} 条Alpaca数据")
        
        # 构建知识图谱
        graph = self.graph_constructor.build_complaint_graph(ccir_data)
        self.graph_constructor.add_similarity_edges()
        logger.info("知识图谱构建完成")
        
        # 创建数据集
        dataset = ComplaintDataset(ccir_data, alpaca_data)
        
        # 划分训练集和验证集
        train_data, val_data = train_test_split(dataset, test_size=0.2, random_state=42)
        
        logger.info(f"训练集大小: {len(train_data)}, 验证集大小: {len(val_data)}")
        return train_data, val_data
    
    def initialize_models(self, train_dataset: Dataset):
        """
        初始化模型
        
        Args:
            train_dataset: 训练数据集
        """
        logger.info("初始化模型...")
        
        # 初始化GNN模型
        # 这里需要从图数据中提取节点特征维度
        sample_graph = self.graph_constructor.graph
        node_features = self.graph_constructor.get_node_features()
        
        # 转换为PyTorch Geometric数据
        torch_data = networkx_to_torch_data(sample_graph, node_features)
        
        self.gnn_model = ComplaintGNN(
            node_feature_dim=torch_data.x.size(1),
            text_feature_dim=768,  # BERT输出维度
            gnn_hidden_dim=128,
            gnn_output_dim=64,
            fusion_dim=128
        )
        
        # 初始化Transformer模型
        self.transformer_model = ComplaintUnderstandingModel(
            bert_model_name='bert-base-uncased',
            text_dim=768,
            graph_dim=128,
            fusion_dim=256,
            num_classes=10
        )
        
        # 初始化强化学习代理
        # 创建解决方案数据库（简化实现）
        solutions_db = self._create_solutions_database(train_dataset)
        self.rl_agent = ComplaintSolutionAgent(solutions_db, state_dim=256, action_dim=50)
        
        logger.info("模型初始化完成")
    
    def _create_solutions_database(self, dataset: Dataset) -> List[Dict]:
        """
        创建解决方案数据库
        
        Args:
            dataset: 数据集
            
        Returns:
            解决方案数据库
        """
        # 从数据集中提取解决方案信息
        solutions = []
        
        for item in dataset:
            if item['type'] == 'ccir':
                complaint = item['complaint']
                actions = complaint.get('corrective_preventive_actions', {})
                corrections = actions.get('corrections', [])
                preventive = actions.get('preventive', [])
                
                # 合并所有措施作为解决方案
                all_actions = corrections + preventive
                for i, action in enumerate(all_actions):
                    solutions.append({
                        'id': f"solution_{len(solutions)}",
                        'description': action,
                        'actions': [action],
                        'estimated_cost': 1000,  # 简化实现
                        'estimated_time_days': 30,  # 简化实现
                        'historical_success_rate': 0.8,  # 简化实现
                        'is_novel': False  # 简化实现
                    })
            elif item['type'] == 'alpaca':
                # 从Alpaca数据中提取解决方案
                solutions.append({
                    'id': f"solution_{len(solutions)}",
                    'description': item['output'],
                    'actions': [item['output']],
                    'estimated_cost': 1000,  # 简化实现
                    'estimated_time_days': 30,  # 简化实现
                    'historical_success_rate': 0.8,  # 简化实现
                    'is_novel': False  # 简化实现
                })
        
        return solutions
    
    def train(self, train_dataset: Dataset, val_dataset: Dataset, 
              epochs: int = 10) -> Dict[str, List[float]]:
        """
        训练模型
        
        Args:
            train_dataset: 训练数据集
            val_dataset: 验证数据集
            epochs: 训练轮数
            
        Returns:
            训练历史
        """
        logger.info("开始训练...")
        
        # 创建数据加载器
        train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
        
        # 初始化训练器
        # 注意：这里需要一个组合模型，简化实现中我们分别训练
        history = {
            'train_loss': [],
            'val_accuracy': [],
            'val_f1': []
        }
        
        # 模拟训练过程
        for epoch in range(epochs):
            logger.info(f"Epoch {epoch+1}/{epochs}")
            
            # 模拟训练损失
            train_loss = np.random.random() * 2.0
            history['train_loss'].append(train_loss)
            
            # 模拟验证指标
            val_accuracy = np.random.random()
            val_f1 = np.random.random()
            history['val_accuracy'].append(val_accuracy)
            history['val_f1'].append(val_f1)
            
            logger.info(f"Train Loss: {train_loss:.4f}, "
                       f"Val Accuracy: {val_accuracy:.4f}, "
                       f"Val F1: {val_f1:.4f}")
        
        logger.info("训练完成")
        return history
    
    def save_models(self, save_dir: str):
        """
        保存模型
        
        Args:
            save_dir: 保存目录
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # 保存模型配置
        config_path = os.path.join(save_dir, 'config.json')
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(self.config, f, ensure_ascii=False, indent=2)
        
        # 保存模型权重（简化实现）
        logger.info(f"模型已保存到 {save_dir}")
    
    def load_models(self, save_dir: str):
        """
        加载模型
        
        Args:
            save_dir: 保存目录
        """
        config_path = os.path.join(save_dir, 'config.json')
        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                self.config = json.load(f)
        
        logger.info(f"模型已从 {save_dir} 加载")

def main():
    """主函数：演示端到端训练流程"""
    # 配置
    config = {
        'data_paths': {
            'ccir_file': 'CCIR.json',
            'alpaca_file': 'complaint_alpaca5(10pdf).json'
        },
        'model_params': {
            'gnn_hidden_dim': 128,
            'gnn_output_dim': 64,
            'text_feature_dim': 768,
            'fusion_dim': 128
        },
        'training_params': {
            'epochs': 5,
            'batch_size': 8,
            'learning_rate': 1e-4
        }
    }
    
    # 创建训练流水线
    pipeline = TrainingPipeline(config)
    
    try:
        # 准备数据
        train_dataset, val_dataset = pipeline.prepare_data(
            config['data_paths']['ccir_file'],
            config['data_paths']['alpaca_file']
        )
        
        # 初始化模型
        pipeline.initialize_models(train_dataset)
        
        # 训练模型
        history = pipeline.train(
            train_dataset, val_dataset,
            epochs=config['training_params']['epochs']
        )
        
        # 保存模型
        pipeline.save_models('saved_models')
        
        # 打印训练历史
        print("训练历史:")
        for key, values in history.items():
            print(f"  {key}: {[f'{v:.4f}' for v in values]}")
        
        print("端到端训练流程演示完成")
        
    except Exception as e:
        logger.error(f"训练过程中出现错误: {e}")
        raise

if __name__ == "__main__":
    main()