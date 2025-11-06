import json
import os
from training_pipeline import TrainingPipeline
from export_training_data import export_for_training

def train_model_with_knowledge_base():
    """使用知识库数据训练模型"""
    print("使用知识库数据训练垂直深度学习大模型")
    print("=" * 50)
    
    # 导出知识库数据为训练格式
    print("1. 导出知识库数据为训练格式...")
    export_for_training("ccir_training_data.json", "alpaca_training_data.json")
    
    # 检查导出的文件是否存在
    if not os.path.exists("ccir_training_data.json") or not os.path.exists("alpaca_training_data.json"):
        print("错误: 训练数据文件未生成")
        return
    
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
    
    # 创建训练流水线
    print("2. 初始化训练流水线...")
    pipeline = TrainingPipeline(config)
    
    try:
        # 准备数据
        print("3. 准备训练数据...")
        train_dataset, val_dataset = pipeline.prepare_data(
            config['data_paths']['ccir_file'],
            config['data_paths']['alpaca_file']
        )
        
        print(f"   训练集大小: {len(train_dataset)}")
        print(f"   验证集大小: {len(val_dataset)}")
        
        # 显示数据样本
        if len(train_dataset) > 0:
            sample = train_dataset[0]
            print(f"   数据样本类型: {sample['type']}")
            if sample['type'] == 'ccir':
                print(f"   投诉产品: {sample['complaint'].get('product_and_customer_info', {}).get('product_name', 'N/A')}")
            else:
                print(f"   指令: {sample['instruction'][:50]}...")
        
        # 初始化模型
        print("4. 初始化模型...")
        pipeline.initialize_models(train_dataset)
        
        # 训练模型
        print("5. 开始训练模型...")
        history = pipeline.train(
            train_dataset, val_dataset,
            epochs=config['training_params']['epochs']
        )
        
        # 保存模型
        print("6. 保存训练模型...")
        pipeline.save_models('trained_models_kb')
        
        # 打印训练历史
        print("7. 训练完成，历史记录:")
        for key, values in history.items():
            print(f"   {key}: {[f'{v:.4f}' for v in values]}")
        
        print("\n模型训练成功完成！")
        print("训练模型已保存到 'trained_models_kb' 目录")
        
    except Exception as e:
        print(f"训练过程中出现错误: {e}")
        raise

def main():
    """主函数"""
    train_model_with_knowledge_base()

if __name__ == "__main__":
    main()