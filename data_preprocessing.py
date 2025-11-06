import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
import networkx as nx
from typing import Dict, List, Tuple, Any
import jieba
import re

class DataPreprocessor:
    """数据预处理模块"""
    
    def __init__(self):
        self.tfidf_vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        self.label_encoders = {}
        
    def load_data(self, ccir_file: str, alpaca_file: str) -> Tuple[List[Dict], List[Dict]]:
        """加载CCIR和Alpaca格式的数据"""
        with open(ccir_file, 'r', encoding='utf-8') as f:
            ccir_data = json.load(f)
        
        with open(alpaca_file, 'r', encoding='utf-8') as f:
            alpaca_data = json.load(f)
            
        return ccir_data, alpaca_data
    
    def preprocess_text(self, text: str) -> str:
        """文本预处理"""
        # 去除特殊字符
        text = re.sub(r'[^\w\s]', '', text)
        # 转换为小写
        text = text.lower()
        # 去除多余空格
        text = ' '.join(text.split())
        return text
    
    def extract_text_features(self, texts: List[str]) -> np.ndarray:
        """提取文本特征"""
        processed_texts = [self.preprocess_text(text) for text in texts]
        tfidf_features = self.tfidf_vectorizer.fit_transform(processed_texts)
        return tfidf_features.toarray()
    
    def encode_categorical_features(self, data: List[Dict], categorical_columns: List[str]) -> Dict[str, np.ndarray]:
        """编码分类特征"""
        encoded_features = {}
        
        for col in categorical_columns:
            values = [item.get(col, '') for item in data]
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                encoded_features[col] = self.label_encoders[col].fit_transform(values)
            else:
                encoded_features[col] = self.label_encoders[col].transform(values)
                
        return encoded_features

class GraphConstructor:
    """知识图谱构建模块"""
    
    def __init__(self):
        self.graph = nx.DiGraph()
        
    def build_complaint_graph(self, ccir_data: List[Dict]) -> nx.DiGraph:
        """构建投诉知识图谱"""
        # 添加投诉节点
        for complaint in ccir_data:
            complaint_id = complaint.get('report_id', '')
            if complaint_id:
                # 添加投诉节点
                self.graph.add_node(
                    f"complaint_{complaint_id}",
                    type="complaint",
                    complaint_id=complaint_id,
                    product_name=complaint.get('product_and_customer_info', {}).get('product_name', ''),
                    complaint_type=complaint.get('problem_description', {}).get('complaint_type', ''),
                    description=complaint.get('problem_description', {}).get('event_description', '')
                )
                
                # 添加产品节点
                product_name = complaint.get('product_and_customer_info', {}).get('product_name', '')
                if product_name:
                    self.graph.add_node(f"product_{product_name}", type="product", name=product_name)
                    self.graph.add_edge(f"complaint_{complaint_id}", f"product_{product_name}", relation="INVOLVES")
                
                # 添加人员节点
                team_members = complaint.get('team_members', [])
                for member in team_members:
                    member_name = member.get('name', '')
                    if member_name:
                        node_id = f"person_{member_name}"
                        if not self.graph.has_node(node_id):
                            self.graph.add_node(node_id, type="person", name=member_name, 
                                              department=member.get('department', ''), 
                                              function=member.get('function', ''))
                        self.graph.add_edge(f"complaint_{complaint_id}", node_id, relation="REPORTED_BY")
                
                # 添加根本原因节点
                root_cause = complaint.get('root_cause', {}).get('probable_cause', '') or \
                            complaint.get('root_cause', {}).get('probable_causes', [])
                if root_cause:
                    if isinstance(root_cause, list):
                        root_cause = '; '.join(root_cause)
                    cause_id = f"cause_{complaint_id}"
                    self.graph.add_node(cause_id, type="root_cause", description=root_cause)
                    self.graph.add_edge(f"complaint_{complaint_id}", cause_id, relation="HAS_ROOT_CAUSE")
                
                # 添加纠正措施节点
                corrective_actions = complaint.get('corrective_preventive_actions', {}).get('corrections', [])
                for i, action in enumerate(corrective_actions):
                    action_id = f"action_{complaint_id}_{i}"
                    self.graph.add_node(action_id, type="corrective_action", description=action)
                    self.graph.add_edge(f"complaint_{complaint_id}", action_id, relation="HAS_CORRECTIVE_ACTION")
                
                # 添加预防措施节点
                preventive_actions = complaint.get('corrective_preventive_actions', {}).get('preventive', [])
                for i, action in enumerate(preventive_actions):
                    action_id = f"preventive_{complaint_id}_{i}"
                    self.graph.add_node(action_id, type="preventive_action", description=action)
                    self.graph.add_edge(f"complaint_{complaint_id}", action_id, relation="HAS_PREVENTIVE_ACTION")
        
        return self.graph
    
    def add_similarity_edges(self):
        """添加基于相似性的边"""
        # 获取所有产品节点
        product_nodes = [n for n, attr in self.graph.nodes(data=True) if attr.get('type') == 'product']
        
        # 简单的相似性判断（实际应用中可以使用更复杂的相似性计算）
        for i, product1 in enumerate(product_nodes):
            for j, product2 in enumerate(product_nodes):
                if i < j:
                    # 基于名称的简单相似性判断
                    name1 = self.graph.nodes[product1].get('name', '')
                    name2 = self.graph.nodes[product2].get('name', '')
                    
                    # 如果产品名称包含相同关键词，则认为相似
                    if name1 and name2:
                        words1 = set(jieba.cut(name1))
                        words2 = set(jieba.cut(name2))
                        if len(words1.intersection(words2)) > 0:
                            self.graph.add_edge(product1, product2, relation="SIMILAR_TO")
    
    def get_graph_statistics(self) -> Dict[str, Any]:
        """获取图统计信息"""
        return {
            'num_nodes': self.graph.number_of_nodes(),
            'num_edges': self.graph.number_of_edges(),
            'node_types': dict(pd.Series([attr.get('type', 'unknown') 
                                        for _, attr in self.graph.nodes(data=True)]).value_counts()),
            'edge_types': dict(pd.Series([attr.get('relation', 'unknown') 
                                        for _, _, attr in self.graph.edges(data=True)]).value_counts())
        }
    
    def get_node_features(self) -> Dict[str, np.ndarray]:
        """获取节点特征"""
        node_features = {}
        
        # 为每种节点类型计算特征
        for node, attr in self.graph.nodes(data=True):
            node_type = attr.get('type', 'unknown')
            
            if node_type == 'complaint':
                # 投诉节点特征：基于描述文本的TF-IDF特征
                description = attr.get('description', '')
                if description:
                    # 这里简化处理，实际应用中需要更复杂的特征提取
                    feature_vector = np.array([len(description), 
                                             description.count(' '), 
                                             len(set(description.split()))])
                    node_features[node] = feature_vector
                else:
                    node_features[node] = np.zeros(3)
                    
            elif node_type == 'product':
                # 产品节点特征：基于名称的简单特征
                name = attr.get('name', '')
                feature_vector = np.array([len(name), 
                                         len(set(jieba.cut(name))), 
                                         name.count(' ')])
                node_features[node] = feature_vector
                
            elif node_type == 'person':
                # 人员节点特征：基于部门和职位的特征
                department = attr.get('department', '')
                function = attr.get('function', '')
                feature_vector = np.array([len(department), 
                                         len(function), 
                                         len(set((department + ' ' + function).split()))])
                node_features[node] = feature_vector
                
            else:
                # 其他节点类型：默认特征
                node_features[node] = np.zeros(3)
                
        return node_features

def main():
    """主函数：演示数据预处理和图构建"""
    # 初始化预处理和图构建模块
    preprocessor = DataPreprocessor()
    graph_constructor = GraphConstructor()
    
    try:
        # 加载数据
        ccir_data, alpaca_data = preprocessor.load_data(
            'CCIR.json', 
            'complaint_alpaca5(10pdf).json'
        )
        print(f"加载了 {len(ccir_data)} 条CCIR数据和 {len(alpaca_data)} 条Alpaca数据")
        
        # 构建知识图谱
        graph = graph_constructor.build_complaint_graph(ccir_data)
        print("知识图谱构建完成")
        
        # 添加相似性边
        graph_constructor.add_similarity_edges()
        print("相似性边添加完成")
        
        # 获取图统计信息
        stats = graph_constructor.get_graph_statistics()
        print("图统计信息:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
        
        # 获取节点特征
        node_features = graph_constructor.get_node_features()
        print(f"节点特征已提取，共 {len(node_features)} 个节点")
        
        # 保存图结构
        nx.write_gexf(graph, "complaint_knowledge_graph.gexf")
        print("知识图谱已保存为 complaint_knowledge_graph.gexf")
        
    except FileNotFoundError as e:
        print(f"文件未找到: {e}")
    except Exception as e:
        print(f"处理过程中出现错误: {e}")

if __name__ == "__main__":
    main()