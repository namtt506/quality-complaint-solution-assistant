import torch
import torch.nn as nn
import numpy as np
import json
import os
from typing import List, Dict, Tuple, Optional, Any
from flask import Flask, request, jsonify
from flask_cors import CORS
import logging
from datetime import datetime

# 导入我们之前创建的模块
from data_preprocessing import DataPreprocessor, GraphConstructor
from gnn_module import ComplaintGNN, networkx_to_torch_data
from transformer_module import ComplaintUnderstandingModel
from reinforcement_learning import ComplaintSolutionAgent
from training_pipeline import TrainingPipeline

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ComplaintInferenceEngine:
    """投诉推理引擎"""
    
    def __init__(self, model_path: str = 'saved_models'):
        """
        初始化推理引擎
        
        Args:
            model_path: 模型保存路径
        """
        self.model_path = model_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 加载模型组件
        self._load_models()
        
        # 初始化数据预处理器
        self.preprocessor = DataPreprocessor()
        self.graph_constructor = GraphConstructor()
        
    def _load_models(self):
        """加载模型"""
        logger.info("加载模型...")
        
        # 加载配置
        config_path = os.path.join(self.model_path, 'config.json')
        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                self.config = json.load(f)
        else:
            # 使用默认配置
            self.config = {
                'model_params': {
                    'gnn_hidden_dim': 128,
                    'gnn_output_dim': 64,
                    'text_feature_dim': 768,
                    'fusion_dim': 128
                }
            }
        
        # 初始化模型组件（简化实现）
        self.gnn_model = ComplaintGNN(
            node_feature_dim=10,  # 简化实现
            text_feature_dim=self.config['model_params']['text_feature_dim'],
            gnn_hidden_dim=self.config['model_params']['gnn_hidden_dim'],
            gnn_output_dim=self.config['model_params']['gnn_output_dim'],
            fusion_dim=self.config['model_params']['fusion_dim']
        )
        
        self.transformer_model = ComplaintUnderstandingModel(
            bert_model_name='bert-base-uncased',
            text_dim=self.config['model_params']['text_feature_dim'],
            graph_dim=self.config['model_params']['gnn_output_dim'],
            fusion_dim=self.config['model_params']['fusion_dim'],
            num_classes=10
        )
        
        # 初始化解决方案代理
        solutions_db = self._load_solutions_database()
        self.solution_agent = ComplaintSolutionAgent(
            solutions_db, 
            state_dim=256, 
            action_dim=min(50, len(solutions_db))
        )
        
        logger.info("模型加载完成")
    
    def _load_solutions_database(self) -> List[Dict]:
        """
        加载解决方案数据库
        
        Returns:
            解决方案数据库
        """
        # 简化实现：创建示例解决方案数据库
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
            for i in range(100)
        ]
        return solutions_db
    
    def process_complaint(self, complaint_data: Dict) -> Dict[str, Any]:
        """
        处理投诉并生成解决方案
        
        Args:
            complaint_data: 投诉数据
            
        Returns:
            处理结果
        """
        try:
            logger.info("开始处理投诉...")
            
            # 记录处理开始时间
            start_time = datetime.now()
            
            # 1. 数据预处理
            processed_data = self._preprocess_complaint(complaint_data)
            
            # 2. 构建知识图谱
            graph_data = self._build_knowledge_graph(complaint_data)
            
            # 3. 特征提取
            features = self._extract_features(complaint_data, graph_data)
            
            # 4. 模型推理
            predictions = self._model_inference(features)
            
            # 5. 解决方案推荐
            solutions = self._recommend_solutions(complaint_data, predictions)
            
            # 记录处理结束时间
            end_time = datetime.now()
            processing_time = (end_time - start_time).total_seconds()
            
            # 构建响应
            result = {
                'status': 'success',
                'processing_time': processing_time,
                'complaint_analysis': predictions,
                'recommended_solutions': solutions,
                'timestamp': datetime.now().isoformat()
            }
            
            logger.info(f"投诉处理完成，耗时: {processing_time:.2f}秒")
            return result
            
        except Exception as e:
            logger.error(f"处理投诉时出现错误: {e}")
            return {
                'status': 'error',
                'error_message': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    def _preprocess_complaint(self, complaint_data: Dict) -> Dict:
        """
        预处理投诉数据
        
        Args:
            complaint_data: 投诉数据
            
        Returns:
            预处理后的数据
        """
        # 提取关键信息
        product_info = complaint_data.get('product_and_customer_info', {})
        problem_desc = complaint_data.get('problem_description', {})
        
        processed = {
            'complaint_id': complaint_data.get('report_id', ''),
            'product_name': product_info.get('product_name', ''),
            'complaint_type': problem_desc.get('complaint_type', ''),
            'description': problem_desc.get('event_description', ''),
            'text_for_encoding': f"{product_info.get('product_name', '')} {problem_desc.get('complaint_type', '')} {problem_desc.get('event_description', '')}"
        }
        
        return processed
    
    def _build_knowledge_graph(self, complaint_data: Dict):
        """
        构建知识图谱
        
        Args:
            complaint_data: 投诉数据
            
        Returns:
            图数据
        """
        # 简化实现：这里应该包含实际的图构建逻辑
        # 在实际应用中，会基于投诉数据更新知识图谱
        return {'status': 'graph_built'}
    
    def _extract_features(self, complaint_data: Dict, graph_data: Dict) -> Dict:
        """
        提取特征
        
        Args:
            complaint_data: 投诉数据
            graph_data: 图数据
            
        Returns:
            特征字典
        """
        # 简化实现：这里应该包含实际的特征提取逻辑
        return {
            'text_features': np.random.randn(768),  # BERT特征维度
            'graph_features': np.random.randn(64),  # GNN输出维度
            'complaint_embedding': np.random.randn(256)  # 投诉嵌入
        }
    
    def _model_inference(self, features: Dict) -> Dict:
        """
        模型推理
        
        Args:
            features: 特征字典
            
        Returns:
            预测结果
        """
        # 简化实现：这里应该包含实际的模型推理逻辑
        return {
            'complaint_category': '质量缺陷',
            'root_cause_probability': np.random.random(),
            'severity_level': np.random.choice(['低', '中', '高']),
            'confidence': np.random.random()
        }
    
    def _recommend_solutions(self, complaint_data: Dict, predictions: Dict) -> List[Dict]:
        """
        推荐解决方案
        
        Args:
            complaint_data: 投诉数据
            predictions: 预测结果
            
        Returns:
            推荐的解决方案列表
        """
        # 使用强化学习代理推荐解决方案
        try:
            recommended_solutions = self.solution_agent.recommend_solutions(
                complaint_data, top_k=5)
            return recommended_solutions
        except Exception as e:
            logger.warning(f"解决方案推荐失败，使用默认方案: {e}")
            # 返回默认解决方案
            return [
                {
                    'id': 'default_solution',
                    'description': '默认解决方案',
                    'actions': ['请提供更多详细信息以便提供更准确的解决方案'],
                    'estimated_cost': 0,
                    'estimated_time_days': 0,
                    'confidence': 0.0
                }
            ]

class ComplaintAPI:
    """投诉处理API服务"""
    
    def __init__(self, inference_engine: ComplaintInferenceEngine):
        """
        初始化API服务
        
        Args:
            inference_engine: 推理引擎
        """
        self.inference_engine = inference_engine
        self.app = Flask(__name__)
        CORS(self.app)  # 启用CORS
        self._setup_routes()
    
    def _setup_routes(self):
        """设置API路由"""
        @self.app.route('/health', methods=['GET'])
        def health_check():
            """健康检查"""
            return jsonify({
                'status': 'healthy',
                'timestamp': datetime.now().isoformat()
            })
        
        @self.app.route('/process_complaint', methods=['POST'])
        def process_complaint():
            """处理投诉"""
            try:
                # 获取请求数据
                complaint_data = request.get_json()
                
                if not complaint_data:
                    return jsonify({
                        'status': 'error',
                        'error_message': '缺少投诉数据'
                    }), 400
                
                # 处理投诉
                result = self.inference_engine.process_complaint(complaint_data)
                
                # 返回结果
                status_code = 200 if result['status'] == 'success' else 500
                return jsonify(result), status_code
                
            except Exception as e:
                logger.error(f"API处理错误: {e}")
                return jsonify({
                    'status': 'error',
                    'error_message': str(e),
                    'timestamp': datetime.now().isoformat()
                }), 500
        
        @self.app.route('/batch_process', methods=['POST'])
        def batch_process():
            """批量处理投诉"""
            try:
                # 获取请求数据
                batch_data = request.get_json()
                
                if not batch_data or 'complaints' not in batch_data:
                    return jsonify({
                        'status': 'error',
                        'error_message': '缺少投诉数据列表'
                    }), 400
                
                # 批量处理
                results = []
                for i, complaint in enumerate(batch_data['complaints']):
                    result = self.inference_engine.process_complaint(complaint)
                    result['complaint_index'] = i
                    results.append(result)
                
                return jsonify({
                    'status': 'success',
                    'results': results,
                    'total_processed': len(results),
                    'timestamp': datetime.now().isoformat()
                })
                
            except Exception as e:
                logger.error(f"批量处理错误: {e}")
                return jsonify({
                    'status': 'error',
                    'error_message': str(e),
                    'timestamp': datetime.now().isoformat()
                }), 500
    
    def run(self, host: str = '0.0.0.0', port: int = 5000, debug: bool = False):
        """
        运行API服务
        
        Args:
            host: 主机地址
            port: 端口号
            debug: 是否启用调试模式
        """
        logger.info(f"启动API服务: http://{host}:{port}")
        self.app.run(host=host, port=port, debug=debug)

class ModelMonitor:
    """模型监控"""
    
    def __init__(self):
        """初始化模型监控"""
        self.metrics = {
            'total_requests': 0,
            'successful_requests': 0,
            'failed_requests': 0,
            'average_processing_time': 0.0,
            'error_rates': {}
        }
    
    def log_request(self, success: bool, processing_time: float, error: Optional[str] = None):
        """
        记录请求
        
        Args:
            success: 是否成功
            processing_time: 处理时间
            error: 错误信息（如果有）
        """
        self.metrics['total_requests'] += 1
        
        if success:
            self.metrics['successful_requests'] += 1
        else:
            self.metrics['failed_requests'] += 1
            if error:
                self.metrics['error_rates'][error] = self.metrics['error_rates'].get(error, 0) + 1
        
        # 更新平均处理时间
        total_time = self.metrics['average_processing_time'] * (self.metrics['total_requests'] - 1)
        self.metrics['average_processing_time'] = (total_time + processing_time) / self.metrics['total_requests']
    
    def get_metrics(self) -> Dict:
        """
        获取监控指标
        
        Returns:
            监控指标字典
        """
        return {
            'total_requests': self.metrics['total_requests'],
            'successful_requests': self.metrics['successful_requests'],
            'failed_requests': self.metrics['failed_requests'],
            'success_rate': self.metrics['successful_requests'] / max(self.metrics['total_requests'], 1),
            'average_processing_time': self.metrics['average_processing_time'],
            'error_rates': self.metrics['error_rates']
        }

def main():
    """主函数：演示推理和部署"""
    print("推理和部署模块演示")
    
    # 创建推理引擎
    inference_engine = ComplaintInferenceEngine()
    
    # 创建示例投诉数据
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
    result = inference_engine.process_complaint(sample_complaint)
    print("投诉处理结果:")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    
    # 创建API服务并启动
    print("\n启动API服务...")
    api_service = ComplaintAPI(inference_engine)
    api_service.run(host='127.0.0.1', port=5000, debug=True)
    
    # 注释掉演示部分以避免重复执行
    # print("推理和部署模块演示完成")

if __name__ == "__main__":
    main()