import json
import os
from datetime import datetime
from knowledge_base import KnowledgeBase
from data_integrity_and_kg_update import IntegratedDataManager
from integrated_training_with_kg import KnowledgeGraphIntegratedTraining
from auto_train_scheduler import AutoTrainScheduler

def test_complete_system():
    """测试完整系统功能"""
    print("测试完整系统功能")
    print("=" * 50)
    
    try:
        # 1. 测试知识库功能
        print("1. 测试知识库功能...")
        kb = KnowledgeBase()
        stats = kb.get_statistics()
        print(f"   知识库统计: {stats}")
        
        # 2. 测试数据完整性检查
        print("2. 测试数据完整性检查...")
        data_manager = IntegratedDataManager()
        completeness_stats = data_manager.integrity_checker.check_data_completeness()
        print(f"   数据完整性: {completeness_stats['total_files']} 个文件, "
              f"内容完整率: {completeness_stats['content_completeness_percentage']}%")
        
        # 3. 测试训练数据验证
        print("3. 测试训练数据验证...")
        validation_result = data_manager.integrity_checker.validate_training_data()
        print(f"   CCIR数据: {validation_result['ccir_record_count']} 条记录")
        print(f"   Alpaca数据: {validation_result['alpaca_record_count']} 条记录")
        
        # 4. 测试知识图谱更新
        print("4. 测试知识图谱更新...")
        kg_updated = data_manager.update_knowledge_graph_if_needed()
        print(f"   知识图谱更新: {'成功' if kg_updated else '失败'}")
        
        # 5. 测试完整数据验证和更新流程
        print("5. 测试完整数据验证和更新流程...")
        full_result = data_manager.full_data_validation_and_update()
        print(f"   完整流程: {'成功' if full_result['overall_success'] else '失败'}")
        
        # 6. 测试集成训练
        print("6. 测试集成知识图谱训练...")
        config = {
            'data_paths': {
                'ccir_file': 'ccir_training_data.json',
                'alpaca_file': 'alpaca_training_data.json'
            },
            'model_params': {
                'gnn_hidden_dim': 64,
                'gnn_output_dim': 32,
                'text_feature_dim': 768,
                'fusion_dim': 64
            },
            'training_params': {
                'epochs': 1,  # 减少训练轮数用于测试
                'batch_size': 2,
                'learning_rate': 1e-4
            }
        }
        
        # 创建集成训练流水线
        integrated_pipeline = KnowledgeGraphIntegratedTraining(config)
        
        # 准备数据
        train_dataset, val_dataset, knowledge_graph = integrated_pipeline.prepare_data_with_knowledge_graph(
            config['data_paths']['ccir_file'],
            config['data_paths']['alpaca_file']
        )
        
        # 初始化增强模型
        integrated_pipeline.initialize_enhanced_models(train_dataset, knowledge_graph)
        
        # 训练模型
        history = integrated_pipeline.train_with_knowledge_graph(
            train_dataset, val_dataset, knowledge_graph,
            epochs=config['training_params']['epochs']
        )
        
        print(f"   训练完成，历史记录长度: {len(history.get('train_loss', []))}")
        
        # 7. 测试自动训练调度器
        print("7. 测试自动训练调度器...")
        scheduler = AutoTrainScheduler(check_interval=30, min_training_samples=1)
        current_count = scheduler.get_training_data_count()
        should_train = scheduler.should_train()
        print(f"   当前训练数据数量: {current_count}")
        print(f"   是否应该训练: {should_train}")
        
        print("\n完整系统测试完成!")
        
    except Exception as e:
        print(f"测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

def demonstrate_system_capabilities():
    """演示系统能力"""
    print("\n演示系统能力")
    print("=" * 50)
    
    print("本系统具备以下核心能力:")
    print("1. 知识库管理:")
    print("   - 支持PDF文件上传和内容提取")
    print("   - 支持多文件批量上传")
    print("   - 支持基于内容的精确搜索")
    print("   - 支持文件标签管理")
    
    print("\n2. 数据完整性保障:")
    print("   - 自动检查知识库数据完整性")
    print("   - 验证训练数据格式和质量")
    print("   - 确保用于训练的数据是完全完整的")
    
    print("\n3. 知识图谱增强:")
    print("   - 自动构建和更新知识图谱")
    print("   - 基于知识库数据增强图谱关系")
    print("   - 提升垂直深度学习模型的理解能力")
    
    print("\n4. 集成训练流程:")
    print("   - 支持CCIR和Alpaca格式数据训练")
    print("   - 集成知识图谱的GNN-Transformer混合模型")
    print("   - 自动训练调度和模型保存")
    
    print("\n5. 自动化能力:")
    print("   - 自动检测新数据并触发训练")
    print("   - 定期更新知识图谱以提升模型性能")
    print("   - 完整的训练流水线自动化")

if __name__ == "__main__":
    test_complete_system()
    demonstrate_system_capabilities()