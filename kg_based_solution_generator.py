import networkx as nx
import json
from typing import Dict, List, Optional
from knowledge_base import KnowledgeBase
from enhanced_knowledge_graph import EnhancedKnowledgeGraphConstructor

class KGBasedSolutionGenerator:
    """基于知识图谱的解决方案生成器"""
    
    def __init__(self):
        """初始化知识图谱解决方案生成器"""
        try:
            self.kb = KnowledgeBase()
            self.graph_constructor = EnhancedKnowledgeGraphConstructor()
            self.knowledge_graph = self.graph_constructor.build_graph_from_knowledge_base()
        except Exception as e:
            print(f"知识图谱初始化失败: {str(e)}")
            self.kb = None
            self.graph_constructor = None
            self.knowledge_graph = None
    
    def generate_targeted_solutions(self, complaint_data: Dict) -> Dict:
        """
        基于知识图谱生成针对性解决方案
        
        Args:
            complaint_data: 投诉数据
            
        Returns:
            针对性的解决方案
        """
        if not self.knowledge_graph:
            return self._fallback_solution(complaint_data)
        
        try:
            # 提取关键信息
            product_name = complaint_data.get("product_and_customer_info", {}).get("product_name", "")
            complaint_type = complaint_data.get("product_and_customer_info", {}).get("complaint_type", "")
            problem_description = complaint_data.get("problem_description", {}).get("event_description", "")
            
            # 在知识图谱中查找相关信息
            related_products = self._find_related_products(product_name)
            related_causes = self._find_related_causes(complaint_type, problem_description)
            proven_solutions = self._find_proven_solutions(related_products, related_causes)
            
            # 构建解决方案
            solutions = self._build_solutions(related_products, related_causes, proven_solutions)
            
            return {
                "solutions": solutions,
                "root_cause_analysis": self._analyze_root_causes(related_causes),
                "prevention_measures": self._generate_prevention_measures(related_products, related_causes),
                "knowledge_graph_insights": {
                    "related_products": related_products,
                    "related_causes": related_causes,
                    "proven_solutions": proven_solutions
                }
            }
        except Exception as e:
            print(f"基于知识图谱生成解决方案失败: {str(e)}")
            return self._fallback_solution(complaint_data)
    
    def _find_related_products(self, product_name: str) -> List[Dict]:
        """
        查找相关产品
        
        Args:
            product_name: 产品名称
            
        Returns:
            相关产品列表
        """
        if not self.knowledge_graph:
            return []
        
        related_products = []
        for node, attr in self.knowledge_graph.nodes(data=True):
            if attr.get('type') == 'product' and product_name in node:
                related_products.append({
                    "product_id": node,
                    "product_name": attr.get('name', node),
                    "attributes": attr
                })
        
        return related_products
    
    def _find_related_causes(self, complaint_type: str, problem_description: str) -> List[Dict]:
        """
        查找相关根本原因
        
        Args:
            complaint_type: 投诉类型
            problem_description: 问题描述
            
        Returns:
            相关根本原因列表
        """
        if not self.knowledge_graph:
            return []
        
        related_causes = []
        for node, attr in self.knowledge_graph.nodes(data=True):
            if attr.get('type') == 'root_cause':
                # 检查投诉类型或问题描述是否与根本原因相关
                cause_description = attr.get('description', '').lower()
                if complaint_type.lower() in cause_description or \
                   any(word in problem_description.lower() for word in cause_description.split()):
                    related_causes.append({
                        "cause_id": node,
                        "description": attr.get('description', ''),
                        "attributes": attr
                    })
        
        return related_causes
    
    def _find_proven_solutions(self, related_products: List[Dict], related_causes: List[Dict]) -> List[Dict]:
        """
        查找已验证的解决方案
        
        Args:
            related_products: 相关产品列表
            related_causes: 相关根本原因列表
            
        Returns:
            已验证的解决方案列表
        """
        if not self.knowledge_graph:
            return []
        
        proven_solutions = []
        
        # 基于产品和根本原因查找解决方案
        for product in related_products:
            product_id = product["product_id"]
            # 查找与产品相关的解决方案
            for _, target, edge_attr in self.knowledge_graph.edges(product_id, data=True):
                if edge_attr.get('relation') == 'MAY_SOLVE':
                    target_node = self.knowledge_graph.nodes[target]
                    if target_node.get('type') in ['corrective_action', 'preventive_action']:
                        proven_solutions.append({
                            "solution_id": target,
                            "description": target_node.get('description', ''),
                            "type": target_node.get('type', ''),
                            "confidence": edge_attr.get('weight', 0.5)
                        })
        
        # 基于根本原因查找解决方案
        for cause in related_causes:
            cause_id = cause["cause_id"]
            # 查找与根本原因相关的解决方案
            for _, target, edge_attr in self.knowledge_graph.edges(cause_id, data=True):
                if edge_attr.get('relation') == 'SOLVED_BY':
                    target_node = self.knowledge_graph.nodes[target]
                    if target_node.get('type') in ['corrective_action', 'preventive_action']:
                        proven_solutions.append({
                            "solution_id": target,
                            "description": target_node.get('description', ''),
                            "type": target_node.get('type', ''),
                            "confidence": edge_attr.get('weight', 0.5)
                        })
        
        return proven_solutions
    
    def _build_solutions(self, related_products: List[Dict], related_causes: List[Dict], 
                        proven_solutions: List[Dict]) -> List[Dict]:
        """
        构建解决方案
        
        Args:
            related_products: 相关产品列表
            related_causes: 相关根本原因列表
            proven_solutions: 已验证的解决方案列表
            
        Returns:
            解决方案列表
        """
        solutions = []
        
        # 基于已验证的解决方案构建具体方案
        for i, solution in enumerate(proven_solutions[:3]):  # 限制最多3个解决方案
            solutions.append({
                "id": f"solution_{i+1}",
                "description": solution["description"],
                "actions": self._generate_specific_actions(solution["description"]),
                "estimated_cost": self._estimate_cost(solution["type"]),
                "estimated_time_days": self._estimate_time(solution["type"]),
                "confidence": solution["confidence"],
                "based_on_knowledge_graph": True,
                "related_products": [p["product_name"] for p in related_products[:2]],
                "related_causes": [c["description"] for c in related_causes[:2]]
            })
        
        # 如果没有足够的解决方案，添加通用解决方案
        while len(solutions) < 2:
            solutions.append({
                "id": f"generic_solution_{len(solutions)+1}",
                "description": "通用质量改进措施",
                "actions": [
                    "加强质量控制检查",
                    "对相关人员进行再培训",
                    "更新标准作业程序"
                ],
                "estimated_cost": 5000,
                "estimated_time_days": 30,
                "confidence": 0.7,
                "based_on_knowledge_graph": False
            })
        
        return solutions
    
    def _generate_specific_actions(self, solution_description: str) -> List[str]:
        """
        生成具体的操作措施
        
        Args:
            solution_description: 解决方案描述
            
        Returns:
            具体操作措施列表
        """
        # 基于解决方案描述生成具体措施
        actions = []
        
        if "培训" in solution_description:
            actions.extend([
                "组织专项培训课程",
                "制定培训考核标准",
                "跟踪培训效果"
            ])
        elif "检查" in solution_description:
            actions.extend([
                "增加检查频次",
                "制定检查清单",
                "建立检查记录系统"
            ])
        elif "程序" in solution_description or "流程" in solution_description:
            actions.extend([
                "修订标准作业程序",
                "更新作业指导书",
                "实施程序变更管理"
            ])
        else:
            # 通用措施
            actions.extend([
                "制定详细实施计划",
                "分配责任人和时间节点",
                "建立进度跟踪机制"
            ])
        
        return actions
    
    def _estimate_cost(self, solution_type: str) -> int:
        """
        估算成本
        
        Args:
            solution_type: 解决方案类型
            
        Returns:
            估算成本
        """
        cost_map = {
            "corrective_action": 10000,
            "preventive_action": 15000,
            "培训": 5000,
            "检查": 3000,
            "程序": 8000
        }
        
        return cost_map.get(solution_type, 7500)
    
    def _estimate_time(self, solution_type: str) -> int:
        """
        估算时间
        
        Args:
            solution_type: 解决方案类型
            
        Returns:
            估算时间（天数）
        """
        time_map = {
            "corrective_action": 45,
            "preventive_action": 60,
            "培训": 30,
            "检查": 20,
            "程序": 40
        }
        
        return time_map.get(solution_type, 35)
    
    def _analyze_root_causes(self, related_causes: List[Dict]) -> str:
        """
        分析根本原因
        
        Args:
            related_causes: 相关根本原因列表
            
        Returns:
            根本原因分析
        """
        if not related_causes:
            return "未找到明确的根本原因，请进一步调查。"
        
        analysis = "基于历史数据分析，可能的根本原因包括：\n"
        for i, cause in enumerate(related_causes[:3], 1):
            analysis += f"{i}. {cause['description']}\n"
        
        return analysis.strip()
    
    def _generate_prevention_measures(self, related_products: List[Dict], 
                                    related_causes: List[Dict]) -> List[str]:
        """
        生成预防措施
        
        Args:
            related_products: 相关产品列表
            related_causes: 相关根本原因列表
            
        Returns:
            预防措施列表
        """
        prevention_measures = [
            "建立定期质量审核机制",
            "实施持续改进计划",
            "加强员工技能培训"
        ]
        
        # 基于产品和原因添加特定预防措施
        if related_products:
            prevention_measures.append(f"针对{related_products[0]['product_name']}建立专项质量控制计划")
        
        if related_causes:
            prevention_measures.append(f"针对'{related_causes[0]['description']}'制定预防措施")
        
        return prevention_measures
    
    def _fallback_solution(self, complaint_data: Dict) -> Dict:
        """
        备用解决方案（当知识图谱不可用时）
        
        Args:
            complaint_data: 投诉数据
            
        Returns:
            备用解决方案
        """
        return {
            "solutions": [
                {
                    "id": "fallback_solution_1",
                    "description": "基于经验的质量改进方案",
                    "actions": [
                        "加强生产过程质量控制",
                        "对相关人员进行专项培训",
                        "完善质量检查程序"
                    ],
                    "estimated_cost": 8000,
                    "estimated_time_days": 40,
                    "confidence": 0.75,
                    "based_on_knowledge_graph": False
                }
            ],
            "root_cause_analysis": "基于类似问题的经验分析",
            "prevention_measures": [
                "建立定期质量评估机制",
                "实施预防性维护计划",
                "加强供应商质量管理"
            ],
            "knowledge_graph_insights": {
                "related_products": [],
                "related_causes": [],
                "proven_solutions": [],
                "note": "知识图谱不可用，使用经验性解决方案"
            }
        }

def main():
    """主函数：演示基于知识图谱的解决方案生成器使用"""
    print("基于知识图谱的解决方案生成器演示")
    
    # 创建生成器实例
    generator = KGBasedSolutionGenerator()
    print("基于知识图谱的解决方案生成器初始化完成")
    
    # 模拟投诉数据
    sample_complaint_data = {
        "report_id": "CC-2023-001",
        "product_and_customer_info": {
            "product_name": "Scoop 18.1cc Light Blue Film Wrapped",
            "complaint_type": "微生物检测超标",
            "customer_name": "某制药公司",
            "event_description": "客户在收货检验时发现产品微生物检测结果超标"
        },
        "problem_description": {
            "event_description": "SPC检测结果: 730 cfu/25 scoops，规格要求: <500 cfu/25 scoops",
            "sample_available": True,
            "similar_complaint": False
        },
        "root_cause_analysis": {
            "probable_causes": [
                "包装工人手套交叉污染",
                "卷膜更换过程中接触内表面"
            ]
        }
    }
    
    # 生成针对性解决方案
    print("\n正在生成针对性解决方案...")
    targeted_solutions = generator.generate_targeted_solutions(sample_complaint_data)
    print("针对性解决方案生成完成:")
    print(json.dumps(targeted_solutions, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()