"""
客户投诉解决方案助手演示脚本
融合GNN、Transformer和强化学习的垂直领域大模型
"""

import json
import numpy as np
import torch
from typing import List, Dict, Any
import time

# 导入我们创建的模块
from data_preprocessing import DataPreprocessor, GraphConstructor
from gnn_module import GraphNeuralNetwork
from transformer_module import ComplaintTextEncoder
from reinforcement_learning import ComplaintSolutionAgent
from inference_deployment import ComplaintInferenceEngine

def load_sample_data() -> tuple:
    """加载示例数据"""
    # 创建示例CCIR数据
    ccir_data = [
        {
            "report_id": "MDCC-2023-001",
            "product_and_customer_info": {
                "product_name": "Scoop 18.1cc Light Blue Film Wrapped",
                "complaint_type": "Micro test (SPC) result out of specification",
                "event_description": "SPC Result: 730 cfu/25 scoops; Specification: <500 cfu/25 scoops"
            },
            "problem_description": {
                "event_description": "SPC Result: 730 cfu/25 scoops; Specification: <500 cfu/25 scoops",
                "sample_available": True
            },
            "root_cause": {
                "probable_causes": [
                    "Packer hand gloves cross-contamination",
                    "Roll film changing process – contact with inner surface"
                ]
            },
            "corrective_preventive_actions": {
                "corrections": [
                    "Issue Quality Alert",
                    "Update WIs to require glove change every 2 hours",
                    "Swab test roll film inventory"
                ],
                "preventive": [
                    "Adopt AMS filtration method for micro testing"
                ]
            }
        }
    ]
    
    # 创建示例Alpaca数据
    alpaca_data = [
        {
            "instruction": "Generate a concise English summary of the customer complaint, including root cause and CAPA.",
            "input": "Complaint ID: MDCC-2023-001, Product: Scoop 18.1cc Light Blue Film Wrapped, Issue: Micro test result 730 cfu/25 scoops vs spec <500 cfu/25 scoops",
            "output": "Customer received product with microbiological test results exceeding specification. Root cause: packer glove contamination and roll film handling issues. CAPA: issue quality alert, update procedures for glove changes, test roll film inventory, adopt AMS filtration method."
        }
    ]
    
    return ccir_data, alpaca_data

def demonstrate_data_preprocessing():
    """演示数据预处理模块"""
    print("=" * 60)
    print("1. 数据预处理模块演示")
    print("=" * 60)
    
    # 加载示例数据
    ccir_data, alpaca_data = load_sample_data()
    print(f"加载了 {len(ccir_data)} 条CCIR数据和 {len(alpaca_data)} 条Alpaca数据")
    
    # 初始化预处理模块
    preprocessor = DataPreprocessor()
    graph_constructor = GraphConstructor()
    
    # 构建知识图谱
    graph = graph_constructor.build_complaint_graph(ccir_data)
    print(f"构建了包含 {graph.number_of_nodes()} 个节点和 {graph.number_of_edges()} 条边的知识图谱")
    
    # 获取图统计信息
    stats = graph_constructor.get_graph_statistics()
    print("图统计信息:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    return ccir_data, alpaca_data, graph

def demonstrate_gnn_module():
    """演示GNN模块"""
    print("\n" + "=" * 60)
    print("2. GNN模块演示")
    print("=" * 60)
    
    # 创建示例图数据
    edge_index = torch.tensor([[0, 1, 1, 2],
                              [1, 0, 2, 1]], dtype=torch.long)
    x = torch.randn(3, 10)  # 3个节点，每个节点10维特征
    
    # 创建GNN模型
    gnn_model = GraphNeuralNetwork(input_dim=10, hidden_dim=20, output_dim=5)
    
    # 前向传播
    output = gnn_model(x, edge_index)
    print(f"GNN输入形状: {x.shape}")
    print(f"GNN输出形状: {output.shape}")
    print(f"GNN输出示例: {output[0][:3]}")  # 显示第一个节点的前3个输出值

def demonstrate_transformer_module():
    """演示Transformer模块"""
    print("\n" + "=" * 60)
    print("3. Transformer模块演示")
    print("=" * 60)
    
    # 创建示例文本
    sample_texts = [
        "SPC Result: 730 cfu/25 scoops; Specification: <500 cfu/25 scoops",
        "Product defect found during incoming inspection",
        "Customer complaint about packaging quality issue"
    ]
    
    print(f"示例文本: {sample_texts}")
    print("注意: 完整的Transformer模块需要网络连接下载预训练模型")

def demonstrate_reinforcement_learning():
    """演示强化学习模块"""
    print("\n" + "=" * 60)
    print("4. 强化学习模块演示")
    print("=" * 60)
    
    # 创建示例解决方案数据库
    solutions_db = [
        {
            'id': f'solution_{i}',
            'description': f'解决方案 {i} 描述',
            'actions': [f'措施 {j}' for j in range(i % 5 + 1)],
            'estimated_cost': np.random.randint(100, 5000),
            'estimated_time_days': np.random.randint(1, 60),
            'historical_success_rate': np.random.random(),
            'is_novel': np.random.random() > 0.7
        }
        for i in range(20)
    ]
    
    # 创建强化学习代理
    rl_agent = ComplaintSolutionAgent(solutions_db, state_dim=256, action_dim=10)
    print(f"创建了包含 {len(solutions_db)} 个解决方案的数据库")
    
    # 创建示例投诉
    complaint = {
        'report_id': 'MDCC-2023-001',
        'product_and_customer_info': {
            'product_name': 'Scoop 18.1cc Light Blue Film Wrapped',
            'complaint_type': 'Micro test (SPC) result out of specification'
        },
        'problem_description': {
            'event_description': 'SPC Result: 730 cfu/25 scoops; Specification: <500 cfu/25 scoops'
        }
    }
    
    # 推荐解决方案
    recommended_solutions = rl_agent.recommend_solutions(complaint, top_k=3)
    print(f"为投诉推荐了 {len(recommended_solutions)} 个解决方案:")
    for i, solution in enumerate(recommended_solutions):
        print(f"  {i+1}. {solution['description']}")

def demonstrate_inference_engine():
    """演示推理引擎"""
    print("\n" + "=" * 60)
    print("5. 推理引擎演示")
    print("=" * 60)
    
    # 创建推理引擎
    inference_engine = ComplaintInferenceEngine()
    print("推理引擎初始化完成")
    
    # 创建示例投诉
    sample_complaint = {
        'report_id': 'MDCC-2023-001',
        'product_and_customer_info': {
            'product_name': 'Scoop 18.1cc Light Blue Film Wrapped',
            'complaint_type': 'Micro test (SPC) result out of specification',
            'customer_complaint_no': 'SEN-21-17',
            'lot_number': '210217'
        },
        'problem_description': {
            'event_description': 'SPC Result: 730 cfu/25 scoops; Specification: <500 cfu/25 scoops',
            'sample_available': True,
            'similar_complaint': False
        },
        'team_members': [
            {'name': '张三', 'department': 'QA', 'function': '质量工程师'},
            {'name': '李四', 'department': 'Production', 'function': '生产经理'}
        ]
    }
    
    # 处理投诉
    start_time = time.time()
    result = inference_engine.process_complaint(sample_complaint)
    end_time = time.time()
    
    print(f"投诉处理完成，耗时: {end_time - start_time:.2f}秒")
    print("处理结果:")
    print(f"  状态: {result['status']}")
    print(f"  处理时间: {result.get('processing_time', 'N/A'):.2f}秒")
    print(f"  投诉分类: {result.get('complaint_analysis', {}).get('complaint_category', 'N/A')}")
    print(f"  推荐解决方案数: {len(result.get('recommended_solutions', []))}")

def demonstrate_system_integration():
    """演示系统集成"""
    print("\n" + "=" * 60)
    print("6. 系统集成演示")
    print("=" * 60)
    
    print("整个系统的工作流程:")
    print("  1. 数据预处理: 解析和清洗客户投诉数据")
    print("  2. 知识图谱构建: 基于投诉数据构建实体关系图")
    print("  3. GNN编码: 捕捉实体间的复杂关系")
    print("  4. Transformer编码: 理解投诉文本的语义")
    print("  5. 特征融合: 结合图结构和文本语义特征")
    print("  6. 强化学习: 基于历史数据和奖励机制优化解决方案推荐")
    print("  7. 推理部署: 提供API接口供实际应用调用")
    
    print("\n系统优势:")
    print("  • 多模态融合: 结合结构化知识和文本语义")
    print("  • 智能推荐: 基于强化学习优化解决方案质量")
    print("  • 可解释性: 提供清晰的决策依据")
    print("  • 持续学习: 根据用户反馈不断优化性能")
    print("  • 领域适应: 专门针对质量管理领域设计")

def main():
    """主函数"""
    print("客户投诉解决方案助手演示")
    print("融合GNN、Transformer和强化学习的垂直领域大模型")
    print("\n本演示将展示系统的各个模块功能")
    
    try:
        # 演示各个模块
        demonstrate_data_preprocessing()
        demonstrate_gnn_module()
        demonstrate_transformer_module()
        demonstrate_reinforcement_learning()
        demonstrate_inference_engine()
        demonstrate_system_integration()
        
        print("\n" + "=" * 60)
        print("演示完成!")
        print("=" * 60)
        print("\n要实际运行系统，请执行以下步骤:")
        print("  1. 确保所有依赖库已安装")
        print("  2. 准备真实的CCIR.json和complaint_alpaca5(10pdf).json数据文件")
        print("  3. 运行 training_pipeline.py 进行模型训练")
        print("  4. 运行 inference_deployment.py 启动推理服务")
        print("  5. 通过API接口提交投诉数据获取解决方案")
        
    except Exception as e:
        print(f"\n演示过程中出现错误: {e}")
        print("请确保所有依赖库已正确安装，并且数据文件存在")

if __name__ == "__main__":
    main()