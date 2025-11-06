import os
import time
import json
import threading
from datetime import datetime
from training_pipeline import TrainingPipeline
from export_training_data import export_for_training
from knowledge_base import KnowledgeBase
from data_integrity_and_kg_update import IntegratedDataManager
from integrated_training_with_kg import KnowledgeGraphIntegratedTraining

class AutoTrainScheduler:
    """自动训练调度器"""
    
    def __init__(self, check_interval: int = 300, min_training_samples: int = 5):
        """
        初始化自动训练调度器
        
        Args:
            check_interval: 检查间隔（秒）
            min_training_samples: 最小训练样本数
        """
        self.check_interval = check_interval
        self.min_training_samples = min_training_samples
        self.kb = KnowledgeBase()
        self.data_manager = IntegratedDataManager()
        self.last_training_time = None
        self.last_training_count = 0
        self.is_running = False
        
    def get_training_data_count(self) -> int:
        """
        获取可用于训练的数据数量
        
        Returns:
            可用于训练的数据数量
        """
        try:
            training_data = self.kb.get_parsed_data_for_training()
            return len(training_data)
        except Exception as e:
            print(f"获取训练数据数量时出错: {e}")
            return 0
    
    def should_train(self) -> bool:
        """
        判断是否应该进行训练
        
        Returns:
            是否应该进行训练
        """
        current_count = self.get_training_data_count()
        
        # 如果数据量不足，不训练
        if current_count < self.min_training_samples:
            return False
        
        # 如果还没有进行过训练，且数据量足够，应该训练
        if self.last_training_time is None:
            return True
        
        # 如果数据量增加了，应该训练
        if current_count > self.last_training_count:
            return True
        
        return False
    
    def train_model(self):
        """训练模型"""
        try:
            print(f"[{datetime.now()}] 开始自动训练模型...")
            
            # 确保数据完整性并更新知识图谱
            print("1. 确保数据完整性并更新知识图谱...")
            validation_result = self.data_manager.full_data_validation_and_update()
            
            if not validation_result["overall_success"]:
                print("数据完整性检查或知识图谱更新失败，无法继续训练")
                return False
            
            # 配置训练参数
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
                    'epochs': 3,  # 减少训练轮数用于演示
                    'batch_size': 4,
                    'learning_rate': 1e-4
                }
            }
            
            # 创建集成知识图谱训练流水线
            print("2. 初始化集成知识图谱训练流水线...")
            integrated_pipeline = KnowledgeGraphIntegratedTraining(config)
            
            # 准备数据
            print("3. 准备集成知识图谱的训练数据...")
            train_dataset, val_dataset, knowledge_graph = integrated_pipeline.prepare_data_with_knowledge_graph(
                config['data_paths']['ccir_file'],
                config['data_paths']['alpaca_file']
            )
            
            print(f"   训练集已准备")
            print(f"   验证集已准备")
            
            # 初始化增强模型
            print("4. 初始化增强版模型...")
            integrated_pipeline.initialize_enhanced_models(train_dataset, knowledge_graph)
            
            # 训练模型
            print("5. 开始训练模型...")
            history = integrated_pipeline.train_with_knowledge_graph(
                train_dataset, val_dataset, knowledge_graph,
                epochs=config['training_params']['epochs']
            )
            
            # 保存模型
            print("6. 保存训练模型...")
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_dir = f"trained_models_auto_{timestamp}"
            integrated_pipeline.save_models(model_dir)
            
            # 更新训练状态
            self.last_training_time = datetime.now()
            self.last_training_count = self.get_training_data_count()
            
            print(f"[{datetime.now()}] 模型训练成功完成！")
            print(f"训练模型已保存到 '{model_dir}' 目录")
            
            return True
            
        except Exception as e:
            print(f"[{datetime.now()}] 训练过程中出现错误: {e}")
            return False
    
    def start_monitoring(self):
        """开始监控"""
        print(f"[{datetime.now()}] 启动自动训练监控...")
        print(f"检查间隔: {self.check_interval} 秒")
        print(f"最小训练样本数: {self.min_training_samples}")
        
        self.is_running = True
        
        while self.is_running:
            try:
                print(f"[{datetime.now()}] 检查是否需要训练...")
                
                if self.should_train():
                    print(f"[{datetime.now()}] 检测到新的训练数据，开始训练...")
                    success = self.train_model()
                    if success:
                        print(f"[{datetime.now()}] 训练完成")
                    else:
                        print(f"[{datetime.now()}] 训练失败")
                else:
                    print(f"[{datetime.now()}] 暂时不需要训练")
                
                # 等待下次检查
                time.sleep(self.check_interval)
                
            except KeyboardInterrupt:
                print(f"[{datetime.now()}] 收到停止信号，停止监控...")
                self.stop_monitoring()
                break
            except Exception as e:
                print(f"[{datetime.now()}] 监控过程中出现错误: {e}")
                time.sleep(self.check_interval)
    
    def stop_monitoring(self):
        """停止监控"""
        self.is_running = False
        print(f"[{datetime.now()}] 自动训练监控已停止")

def main():
    """主函数"""
    # 创建自动训练调度器
    scheduler = AutoTrainScheduler(check_interval=60, min_training_samples=1)  # 每分钟检查一次，至少1个样本就训练
    
    # 启动监控
    scheduler.start_monitoring()

if __name__ == "__main__":
    main()