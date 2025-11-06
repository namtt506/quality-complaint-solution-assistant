import json
import os
from enhanced_knowledge_graph import EnhancedKnowledgeGraphConstructor
from integrated_training_with_kg import KnowledgeGraphIntegratedTraining
from export_training_data import export_for_training

def test_knowledge_graph_enhancement():
    """测试知识图谱增强功能"""
    print("知识图谱增强功能测试")
    print("=" * 30)
    
    try:
        # 1. 导出训练数据
        print("1. 导出训练数据...")
        export_for_training("ccir_training_data.json", "alpaca_training_data.json")
        
        # 检查导出的文件
        if not os.path.exists("ccir_training_data.json") or not os.path.exists("alpaca_training_data.json"):
            print("❌ 训练数据文件未生成")
            return False
        
        print("✅ 训练数据导出成功")
        
        # 2. 构建增强版知识图谱
        print("\n2. 构建增强版知识图谱...")
        kg_constructor = EnhancedKnowledgeGraphConstructor()
        knowledge_graph = kg_constructor.build_graph_from_knowledge_base()
        
        # 检查图谱
        if knowledge_graph.number_of_nodes() == 0:
            print("❌ 知识图谱未构建成功")
            return False
        
        stats = kg_constructor.get_enhanced_graph_statistics()
        print(f"✅ 知识图谱构建成功")
        print(f"   节点数: {stats['num_nodes']}")
        print(f"   边数: {stats['num_edges']}")
        print(f"   节点类型: {len(stats['node_types'])} 种")
        print(f"   关系类型: {len(stats['enhanced_relation_types'])} 种")
        
        # 3. 集成训练测试
        print("\n3. 测试集成训练流程...")
        config = {
            'data_paths': {
                'ccir_file': 'ccir_training_data.json',
                'alpaca_file': 'alpaca_training_data.json'
            },
            'model_params': {
                'gnn_hidden_dim': 64,
                'gnn_output_dim': 32,
                'text_feature_dim': 768,
                'fusion_dim': 128
            },
            'training_params': {
                'epochs': 1,
                'batch_size': 2,
                'learning_rate': 1e-4
            }
        }
        
        # 创建集成训练流水线
        integrated_pipeline = KnowledgeGraphIntegratedTraining(config)
        
        # 准备数据
        train_dataset, val_dataset, kg = integrated_pipeline.prepare_data_with_knowledge_graph(
            config['data_paths']['ccir_file'],
            config['data_paths']['alpaca_file']
        )
        
        print("✅ 数据准备完成")
        
        # 初始化增强模型
        integrated_pipeline.initialize_enhanced_models(train_dataset, kg)
        print("✅ 模型初始化完成")
        
        # 训练模型
        history = integrated_pipeline.train_with_knowledge_graph(
            train_dataset, val_dataset, kg,
            epochs=1
        )
        print("✅ 模型训练完成")
        
        # 保存模型
        integrated_pipeline.save_models('test_enhanced_models')
        print("✅ 模型保存完成")
        
        print("\n🎉 知识图谱增强功能测试全部通过！")
        print("\n生成的文件:")
        print("  - ccir_training_data.json: CCIR训练数据")
        print("  - alpaca_training_data.json: Alpaca训练数据")
        print("  - knowledge_graph_for_training.gexf: 知识图谱文件")
        print("  - test_enhanced_models/: 增强模型目录")
        print("  - enhanced_knowledge_graph.png: 知识图谱可视化图像")
        
        return True
        
    except Exception as e:
        print(f"❌ 测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数"""
    success = test_knowledge_graph_enhancement()
    
    if success:
        print("\n✅ 知识图谱增强功能已成功实现并验证！")
        print("\n功能特点:")
        print("  1. 从知识库数据构建增强版知识图谱")
        print("  2. 包含产品-根本原因、产品-解决方案等丰富关系")
        print("  3. 支持时间序列和解决方案模式关系")
        print("  4. 集成到深度学习模型中提升理解能力")
        print("  5. 提供可视化功能便于分析和调试")
    else:
        print("\n❌ 知识图谱增强功能测试失败，请检查实现")

if __name__ == "__main__":
    main()