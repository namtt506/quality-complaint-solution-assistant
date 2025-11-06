import networkx as nx
import json
import numpy as np
from typing import Dict, List, Any, Optional
import jieba
from knowledge_base import KnowledgeBase
from data_preprocessing import GraphConstructor

class EnhancedKnowledgeGraphConstructor(GraphConstructor):
    """增强版知识图谱构建器，支持从知识库构建更丰富的知识图谱"""
    
    def __init__(self):
        super().__init__()
        self.kb = KnowledgeBase()
        
    def build_graph_from_knowledge_base(self) -> nx.DiGraph:
        """
        从知识库构建增强版知识图谱
        
        Returns:
            构建的知识图谱
        """
        # 获取知识库中的解析数据
        training_data = self.kb.get_parsed_data_for_training()
        
        # 转换为CCIR格式数据
        ccir_data = self._convert_kb_data_to_ccir(training_data)
        
        # 使用父类方法构建基础图谱
        self.build_complaint_graph(ccir_data)
        
        # 添加增强功能
        self._add_enhanced_edges()
        self._add_temporal_edges()
        self._add_solution_pattern_edges()
        
        return self.graph
    
    def _convert_kb_data_to_ccir(self, training_data: List[Dict]) -> List[Dict]:
        """
        将知识库数据转换为CCIR格式
        
        Args:
            training_data: 知识库训练数据
            
        Returns:
            CCIR格式数据列表
        """
        ccir_data = []
        
        for item in training_data:
            data = item.get('data', {})
            complaint_data = data.get('complaint_data', {})
            solution_data = data.get('solution_data', {})
            
            # 构建CCIR格式数据
            ccir_item = {
                "report_id": complaint_data.get("report_id", f"KB_{item.get('file_id', 'unknown')}"),
                "product_and_customer_info": complaint_data.get("product_and_customer_info", {
                    "product_name": "未知产品",
                    "complaint_type": "未知类型"
                }),
                "problem_description": complaint_data.get("problem_description", {
                    "event_description": "问题描述未提供"
                }),
                "root_cause": complaint_data.get("root_cause_analysis", {
                    "probable_causes": ["根本原因未提供"]
                }),
                "corrective_preventive_actions": {
                    "corrections": [],
                    "preventive": []
                },
                "team_members": [],
                "solution_data": solution_data  # 保留解决方案数据用于增强
            }
            
            # 添加解决方案信息
            if solution_data:
                if "solutions" in solution_data:
                    corrections = []
                    for solution in solution_data["solutions"]:
                        corrections.extend(solution.get("actions", []))
                    ccir_item["corrective_preventive_actions"]["corrections"] = corrections
                
                if "prevention_measures" in solution_data:
                    ccir_item["corrective_preventive_actions"]["preventive"] = solution_data["prevention_measures"]
            
            ccir_data.append(ccir_item)
        
        return ccir_data
    
    def _add_enhanced_edges(self):
        """添加增强的边关系"""
        # 添加产品-根本原因关系
        self._add_product_cause_edges()
        
        # 添加产品-解决方案关系
        self._add_product_solution_edges()
        
        # 添加根本原因-解决方案关系
        self._add_cause_solution_edges()
    
    def _add_product_cause_edges(self):
        """添加产品-根本原因关系边"""
        # 获取所有产品节点和根本原因节点
        product_nodes = [(n, attr) for n, attr in self.graph.nodes(data=True) if attr.get('type') == 'product']
        cause_nodes = [(n, attr) for n, attr in self.graph.nodes(data=True) if attr.get('type') == 'root_cause']
        
        # 基于投诉关系连接产品和根本原因
        for complaint_node, complaint_attr in self.graph.nodes(data=True):
            if complaint_attr.get('type') == 'complaint':
                # 找到与该投诉相关的產品节点
                product_edges = [(u, v) for u, v, attr in self.graph.edges(data=True) 
                               if u == complaint_node and attr.get('relation') == 'INVOLVES']
                
                # 找到与该投诉相关的根本原因节点
                cause_edges = [(u, v) for u, v, attr in self.graph.edges(data=True) 
                             if u == complaint_node and attr.get('relation') == 'HAS_ROOT_CAUSE']
                
                # 连接产品和根本原因
                for _, product_node in product_edges:
                    for _, cause_node in cause_edges:
                        if not self.graph.has_edge(product_node, cause_node):
                            self.graph.add_edge(product_node, cause_node, relation="MAY_CAUSE")
    
    def _add_product_solution_edges(self):
        """添加产品-解决方案关系边"""
        # 获取所有产品节点和解决方案节点
        product_nodes = [(n, attr) for n, attr in self.graph.nodes(data=True) if attr.get('type') == 'product']
        action_nodes = [(n, attr) for n, attr in self.graph.nodes(data=True) 
                       if attr.get('type') in ['corrective_action', 'preventive_action']]
        
        # 基于投诉关系连接产品和解决方案
        for complaint_node, complaint_attr in self.graph.nodes(data=True):
            if complaint_attr.get('type') == 'complaint':
                # 找到与该投诉相关的產品节点
                product_edges = [(u, v) for u, v, attr in self.graph.edges(data=True) 
                               if u == complaint_node and attr.get('relation') == 'INVOLVES']
                
                # 找到与该投诉相关的解决方案节点
                solution_edges = [(u, v) for u, v, attr in self.graph.edges(data=True) 
                                if u == complaint_node and attr.get('relation') in ['HAS_CORRECTIVE_ACTION', 'HAS_PREVENTIVE_ACTION']]
                
                # 连接产品和解决方案
                for _, product_node in product_edges:
                    for _, action_node in solution_edges:
                        if not self.graph.has_edge(product_node, action_node):
                            self.graph.add_edge(product_node, action_node, relation="MAY_SOLVE")
    
    def _add_cause_solution_edges(self):
        """添加根本原因-解决方案关系边"""
        # 基于投诉关系连接根本原因和解决方案
        for complaint_node, complaint_attr in self.graph.nodes(data=True):
            if complaint_attr.get('type') == 'complaint':
                # 找到与该投诉相关的根本原因节点
                cause_edges = [(u, v) for u, v, attr in self.graph.edges(data=True) 
                             if u == complaint_node and attr.get('relation') == 'HAS_ROOT_CAUSE']
                
                # 找到与该投诉相关的解决方案节点
                solution_edges = [(u, v) for u, v, attr in self.graph.edges(data=True) 
                                if u == complaint_node and attr.get('relation') in ['HAS_CORRECTIVE_ACTION', 'HAS_PREVENTIVE_ACTION']]
                
                # 连接根本原因和解决方案
                for _, cause_node in cause_edges:
                    for _, action_node in solution_edges:
                        if not self.graph.has_edge(cause_node, action_node):
                            self.graph.add_edge(cause_node, action_node, relation="SOLVED_BY")
    
    def _add_temporal_edges(self):
        """添加时间序列关系边"""
        # 基于投诉时间添加时间序列边
        complaint_nodes = [(n, attr) for n, attr in self.graph.nodes(data=True) if attr.get('type') == 'complaint']
        
        # 按时间排序投诉
        sorted_complaints = sorted(complaint_nodes, key=lambda x: x[1].get('complaint_id', ''))
        
        # 添加时间序列边
        for i in range(len(sorted_complaints) - 1):
            current_node = sorted_complaints[i][0]
            next_node = sorted_complaints[i + 1][0]
            self.graph.add_edge(current_node, next_node, relation="TEMPORAL_SEQUENCE")
    
    def _add_solution_pattern_edges(self):
        """添加解决方案模式关系边"""
        # 基于解决方案相似性添加边
        action_nodes = [(n, attr) for n, attr in self.graph.nodes(data=True) 
                       if attr.get('type') in ['corrective_action', 'preventive_action']]
        
        # 简单的文本相似性判断
        for i, (node1, attr1) in enumerate(action_nodes):
            for j, (node2, attr2) in enumerate(action_nodes):
                if i < j:
                    desc1 = attr1.get('description', '')
                    desc2 = attr2.get('description', '')
                    
                    # 计算文本相似性（简化实现）
                    if desc1 and desc2:
                        words1 = set(jieba.cut(desc1))
                        words2 = set(jieba.cut(desc2))
                        intersection = len(words1.intersection(words2))
                        union = len(words1.union(words2))
                        
                        if union > 0 and intersection / union > 0.3:  # 相似度阈值
                            self.graph.add_edge(node1, node2, relation="SIMILAR_SOLUTION")

    def get_enhanced_graph_statistics(self) -> Dict[str, Any]:
        """
        获取增强版图统计信息
        
        Returns:
            增强的统计信息
        """
        basic_stats = self.get_graph_statistics()
        
        # 添加增强统计信息
        enhanced_stats = basic_stats.copy()
        
        # 计算特定关系类型
        relation_types = {}
        for u, v, attr in self.graph.edges(data=True):
            relation = attr.get('relation', 'unknown')
            relation_types[relation] = relation_types.get(relation, 0) + 1
        
        enhanced_stats['enhanced_relation_types'] = relation_types
        enhanced_stats['total_enhanced_edges'] = sum(relation_types.values())
        
        return enhanced_stats

def main():
    """主函数：演示增强版知识图谱构建"""
    print("增强版知识图谱构建演示")
    print("=" * 30)
    
    try:
        # 创建增强版知识图谱构建器
        enhanced_constructor = EnhancedKnowledgeGraphConstructor()
        
        # 从知识库构建知识图谱
        print("正在从知识库构建增强版知识图谱...")
        graph = enhanced_constructor.build_graph_from_knowledge_base()
        
        # 获取统计信息
        stats = enhanced_constructor.get_enhanced_graph_statistics()
        print("增强版知识图谱统计信息:")
        for key, value in stats.items():
            if key == 'node_types' or key == 'edge_types' or key == 'enhanced_relation_types':
                print(f"  {key}:")
                for k, v in value.items():
                    print(f"    {k}: {v}")
            else:
                print(f"  {key}: {value}")
        
        # 保存图谱
        nx.write_gexf(graph, "enhanced_knowledge_graph.gexf")
        print("\n增强版知识图谱已保存为 enhanced_knowledge_graph.gexf")
        
    except Exception as e:
        print(f"构建过程中出现错误: {e}")

if __name__ == "__main__":
    main()