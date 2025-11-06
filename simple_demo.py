"""
简化版客户投诉解决方案助手演示脚本
"""

import json
import numpy as np
import torch
from typing import List, Dict, Any

# 导入我们创建的模块
from data_preprocessing import DataPreprocessor, GraphConstructor
from gnn_module import GraphNeuralNetwork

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

def demonstrate_system():
    """演示系统核心功能"""
    print("=" * 60)
    print("客户投诉解决方案助手演示")
    print("=" * 60)
    
    # 1. 数据预处理模块
    print("\n1. 数据预处理模块")
    print("-" * 30)
    
    # 加载示例数据
    ccir_data, alpaca_data = load_sample_data()
    print(f"   • 加载了 {len(ccir_data)} 条CCIR数据和 {len(alpaca_data)} 条Alpaca数据")
    
    # 初始化预处理模块
    preprocessor = DataPreprocessor()
    graph_constructor = GraphConstructor()
    
    # 构建知识图谱
    graph = graph_constructor.build_complaint_graph(ccir_data)
    print(f"   • 构建了包含 {graph.number_of_nodes()} 个节点和 {graph.number_of_edges()} 条边的知识图谱")
    
    # 获取图统计信息
    stats = graph_constructor.get_graph_statistics()
    print(f"   • 节点类型分布: {stats['node_types']}")
    print(f"   • 边类型分布: {stats['edge_types']}")
    
    # 2. GNN模块
    print("\n2. GNN模块")
    print("-" * 30)
    
    # 创建示例图数据
    edge_index = torch.tensor([[0, 1, 1, 2],
                              [1, 0, 2, 1]], dtype=torch.long)
    x = torch.randn(3, 10)  # 3个节点，每个节点10维特征
    
    # 创建GNN模型
    gnn_model = GraphNeuralNetwork(input_dim=10, hidden_dim=20, output_dim=5)
    
    # 前向传播
    output = gnn_model(x, edge_index)
    print(f"   • GNN输入形状: {x.shape}")
    print(f"   • GNN输出形状: {output.shape}")
    print(f"   • GNN输出示例: {output[0][:3]}")  # 显示第一个节点的前3个输出值
    
    # 3. 系统架构概述
    print("\n3. 系统架构概述")
    print("-" * 30)
    print("   融合GNN、Transformer和强化学习的垂直领域大模型:")
    print("   • 数据预处理: 解析和清洗客户投诉数据")
    print("   • 知识图谱构建: 基于投诉数据构建实体关系图")
    print("   • GNN编码: 捕捉实体间的复杂关系")
    print("   • Transformer编码: 理解投诉文本的语义")
    print("   • 特征融合: 结合图结构和文本语义特征")
    print("   • 强化学习: 基于历史数据和奖励机制优化解决方案推荐")
    print("   • 推理部署: 提供API接口供实际应用调用")
    
    # 4. 系统优势
    print("\n4. 系统优势")
    print("-" * 30)
    print("   • 多模态融合: 结合结构化知识和文本语义")
    print("   • 智能推荐: 基于强化学习优化解决方案质量")
    print("   • 可解释性: 提供清晰的决策依据")
    print("   • 持续学习: 根据用户反馈不断优化性能")
    print("   • 领域适应: 专门针对质量管理领域设计")
    
    print("\n" + "=" * 60)
    print("演示完成!")
    print("=" * 60)

def main():
    """主函数"""
    try:
        demonstrate_system()
    except Exception as e:
        print(f"演示过程中出现错误: {e}")

if __name__ == "__main__":
    main()