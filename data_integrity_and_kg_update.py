import json
import os
import sqlite3
from typing import Dict, List, Any, Tuple
from knowledge_base import KnowledgeBase
from enhanced_knowledge_graph import EnhancedKnowledgeGraphConstructor
from export_training_data import export_for_training
import networkx as nx

class DataIntegrityChecker:
    """数据完整性检查器，确保用于训练的数据是完整的"""
    
    def __init__(self, knowledge_base: KnowledgeBase):
        """
        初始化数据完整性检查器
        
        Args:
            knowledge_base: 知识库实例
        """
        self.kb = knowledge_base
    
    def check_data_completeness(self) -> Dict[str, Any]:
        """
        检查知识库数据的完整性
        
        Returns:
            完整性检查结果
        """
        print("正在检查知识库数据完整性...")
        
        # 获取所有文件
        all_files = self.kb.list_all_files()
        total_files = len(all_files)
        
        # 统计信息
        stats = {
            "total_files": total_files,
            "files_with_content": 0,
            "files_with_parsed_data": 0,
            "files_without_content": 0,
            "files_without_parsed_data": 0,
            "duplicate_files": 0,
            "invalid_files": 0,
            "content_completeness_percentage": 0.0,
            "parsed_data_completeness_percentage": 0.0
        }
        
        # 用于检测重复文件的集合
        file_hashes = set()
        duplicate_hashes = set()
        
        # 检查每个文件
        for file_info in all_files:
            file_id = file_info["id"]
            file_hash = file_info["file_hash"]
            
            # 检查是否有重复文件
            if file_hash in file_hashes:
                stats["duplicate_files"] += 1
                duplicate_hashes.add(file_hash)
            else:
                file_hashes.add(file_hash)
            
            # 获取完整文件信息
            full_file = self.kb.get_file_by_id(file_id)
            if not full_file:
                stats["invalid_files"] += 1
                continue
            
            # 检查内容
            if full_file.get("content"):
                stats["files_with_content"] += 1
            else:
                stats["files_without_content"] += 1
            
            # 检查解析数据
            if full_file.get("parsed_data"):
                stats["files_with_parsed_data"] += 1
            else:
                stats["files_without_parsed_data"] += 1
        
        # 计算完整性百分比
        content_completeness = (stats["files_with_content"] / total_files * 100) if total_files > 0 else 0
        parsed_completeness = (stats["files_with_parsed_data"] / total_files * 100) if total_files > 0 else 0
        
        stats["content_completeness_percentage"] = float(round(content_completeness, 2))
        stats["parsed_data_completeness_percentage"] = float(round(parsed_completeness, 2))
        
        print(f"数据完整性检查完成:")
        print(f"  总文件数: {total_files}")
        print(f"  有内容的文件: {stats['files_with_content']} ({stats['content_completeness_percentage']}%)")
        print(f"  有解析数据的文件: {stats['files_with_parsed_data']} ({stats['parsed_data_completeness_percentage']}%)")
        print(f"  重复文件: {stats['duplicate_files']}")
        print(f"  无效文件: {stats['invalid_files']}")
        
        return stats
    
    def validate_training_data(self, ccir_file: str = "ccir_training_data.json", 
                              alpaca_file: str = "alpaca_training_data.json") -> Dict[str, Any]:
        """
        验证导出的训练数据完整性
        
        Args:
            ccir_file: CCIR格式文件路径
            alpaca_file: Alpaca格式文件路径
            
        Returns:
            训练数据验证结果
        """
        print("正在验证导出的训练数据完整性...")
        
        validation_result = {
            "ccir_file_exists": os.path.exists(ccir_file),
            "alpaca_file_exists": os.path.exists(alpaca_file),
            "ccir_record_count": 0,
            "alpaca_record_count": 0,
            "ccir_valid_records": 0,
            "alpaca_valid_records": 0,
            "issues": []
        }
        
        # 验证CCIR文件
        if validation_result["ccir_file_exists"]:
            try:
                with open(ccir_file, 'r', encoding='utf-8') as f:
                    ccir_data = json.load(f)
                    validation_result["ccir_record_count"] = len(ccir_data)
                    
                    # 验证每条记录的完整性
                    valid_count = 0
                    for record in ccir_data:
                        if self._is_valid_ccir_record(record):
                            valid_count += 1
                        else:
                            validation_result["issues"].append(f"CCIR记录不完整: {record.get('report_id', 'unknown')}")
                    
                    validation_result["ccir_valid_records"] = valid_count
            except Exception as e:
                validation_result["issues"].append(f"读取CCIR文件失败: {str(e)}")
        
        # 验证Alpaca文件
        if validation_result["alpaca_file_exists"]:
            try:
                with open(alpaca_file, 'r', encoding='utf-8') as f:
                    alpaca_data = json.load(f)
                    validation_result["alpaca_record_count"] = len(alpaca_data)
                    
                    # 验证每条记录的完整性
                    valid_count = 0
                    for record in alpaca_data:
                        if self._is_valid_alpaca_record(record):
                            valid_count += 1
                        else:
                            validation_result["issues"].append(f"Alpaca记录不完整: {record.get('instruction', '')[:50]}...")
                    
                    validation_result["alpaca_valid_records"] = valid_count
            except Exception as e:
                validation_result["issues"].append(f"读取Alpaca文件失败: {str(e)}")
        
        print(f"训练数据验证完成:")
        print(f"  CCIR文件存在: {validation_result['ccir_file_exists']}")
        print(f"  Alpaca文件存在: {validation_result['alpaca_file_exists']}")
        print(f"  CCIR记录数: {validation_result['ccir_record_count']} (有效: {validation_result['ccir_valid_records']})")
        print(f"  Alpaca记录数: {validation_result['alpaca_record_count']} (有效: {validation_result['alpaca_valid_records']})")
        
        if validation_result["issues"]:
            print(f"  发现问题:")
            for issue in validation_result["issues"][:5]:  # 只显示前5个问题
                print(f"    - {issue}")
            if len(validation_result["issues"]) > 5:
                print(f"    ... 还有 {len(validation_result['issues']) - 5} 个问题")
        
        return validation_result
    
    def _is_valid_ccir_record(self, record: Dict[str, Any]) -> bool:
        """
        检查CCIR记录是否有效
        
        Args:
            record: CCIR记录
            
        Returns:
            是否有效
        """
        required_fields = ["report_id", "product_and_customer_info", "problem_description", "root_cause"]
        for field in required_fields:
            if field not in record or not record[field]:
                return False
        
        # 检查嵌套字段
        product_info = record["product_and_customer_info"]
        if not isinstance(product_info, dict) or "product_name" not in product_info:
            return False
        
        problem_desc = record["problem_description"]
        if not isinstance(problem_desc, dict) or "event_description" not in problem_desc:
            return False
        
        root_cause = record["root_cause"]
        if not isinstance(root_cause, dict) or "probable_causes" not in root_cause:
            return False
        
        return True
    
    def _is_valid_alpaca_record(self, record: Dict[str, Any]) -> bool:
        """
        检查Alpaca记录是否有效
        
        Args:
            record: Alpaca记录
            
        Returns:
            是否有效
        """
        required_fields = ["instruction", "input", "output"]
        for field in required_fields:
            if field not in record or not isinstance(record[field], str):
                return False
            
            # 检查字段是否为空或过于简短
            if len(record[field].strip()) < 3:
                return False
        
        return True


class KnowledgeGraphUpdater:
    """知识图谱更新器，自动更新知识图谱以提升模型能力"""
    
    def __init__(self, knowledge_base: KnowledgeBase):
        """
        初始化知识图谱更新器
        
        Args:
            knowledge_base: 知识库实例
        """
        self.kb = knowledge_base
        self.kg_constructor = EnhancedKnowledgeGraphConstructor()
    
    def check_if_update_needed(self, kg_file: str = "knowledge_graph_for_training.gexf") -> bool:
        """
        检查是否需要更新知识图谱
        
        Args:
            kg_file: 知识图谱文件路径
            
        Returns:
            是否需要更新
        """
        # 检查知识图谱文件是否存在
        if not os.path.exists(kg_file):
            print("知识图谱文件不存在，需要更新")
            return True
        
        # 获取知识库最新更新时间
        kb_stats = self.kb.get_statistics()
        latest_upload = kb_stats.get("last_upload")
        if not latest_upload:
            print("知识库没有文件，无需更新")
            return False
        
        # 获取知识图谱文件修改时间
        kg_mtime = os.path.getmtime(kg_file)
        
        # 比较时间
        from datetime import datetime
        try:
            latest_upload_time = datetime.fromisoformat(latest_upload.replace('Z', '+00:00'))
            kg_mod_time = datetime.fromtimestamp(kg_mtime)
            
            if latest_upload_time > kg_mod_time:
                print("知识库有新文件，需要更新知识图谱")
                return True
            else:
                print("知识图谱是最新的，无需更新")
                return False
        except Exception as e:
            print(f"时间比较失败，假设需要更新: {e}")
            return True
    
    def update_knowledge_graph(self, output_file: str = "knowledge_graph_for_training.gexf") -> bool:
        """
        更新知识图谱
        
        Args:
            output_file: 输出文件路径
            
        Returns:
            更新是否成功
        """
        print("正在更新知识图谱...")
        
        try:
            # 从知识库构建增强版知识图谱
            print("构建增强版知识图谱...")
            graph = self.kg_constructor.build_graph_from_knowledge_base()
            
            # 获取统计信息
            stats = self.kg_constructor.get_enhanced_graph_statistics()
            print(f"知识图谱统计信息:")
            print(f"  节点数: {stats['num_nodes']}")
            print(f"  边数: {stats['num_edges']}")
            print(f"  节点类型: {stats['node_types']}")
            print(f"  关系类型: {len(stats['enhanced_relation_types'])} 种")
            
            # 保存图谱
            nx.write_gexf(graph, output_file)
            print(f"知识图谱已保存为 {output_file}")
            
            return True
        except Exception as e:
            print(f"更新知识图谱失败: {e}")
            return False


class IntegratedDataManager:
    """集成数据管理器，确保数据完整性和知识图谱更新"""
    
    def __init__(self, db_path: str = "knowledge_base.db"):
        """
        初始化集成数据管理器
        
        Args:
            db_path: 数据库文件路径
        """
        self.kb = KnowledgeBase(db_path)
        self.integrity_checker = DataIntegrityChecker(self.kb)
        self.kg_updater = KnowledgeGraphUpdater(self.kb)
    
    def ensure_complete_training_data(self) -> bool:
        """
        确保用于训练的数据是完整的
        
        Returns:
            是否成功确保数据完整性
        """
        print("确保训练数据完整性...")
        
        # 1. 检查知识库数据完整性
        completeness_stats = self.integrity_checker.check_data_completeness()
        
        # 2. 导出训练数据
        print("导出训练数据...")
        try:
            export_for_training("ccir_training_data.json", "alpaca_training_data.json")
        except Exception as e:
            print(f"导出训练数据失败: {e}")
            return False
        
        # 3. 验证导出的训练数据
        validation_result = self.integrity_checker.validate_training_data(
            "ccir_training_data.json", "alpaca_training_data.json"
        )
        
        # 4. 检查是否有严重问题
        if validation_result["issues"]:
            print("发现数据完整性问题:")
            for issue in validation_result["issues"][:10]:
                print(f"  - {issue}")
            if len(validation_result["issues"]) > 10:
                print(f"  ... 还有 {len(validation_result['issues']) - 10} 个问题")
        
        # 5. 判断数据是否足够完整用于训练
        if (validation_result["ccir_valid_records"] > 0 or 
            validation_result["alpaca_valid_records"] > 0):
            print("训练数据完整性检查通过")
            return True
        else:
            print("训练数据完整性不足，无法用于训练")
            return False
    
    def update_knowledge_graph_if_needed(self) -> bool:
        """
        如果需要，更新知识图谱以提升模型能力
        
        Returns:
            更新是否成功
        """
        print("检查是否需要更新知识图谱...")
        
        if self.kg_updater.check_if_update_needed():
            return self.kg_updater.update_knowledge_graph()
        else:
            print("知识图谱不需要更新")
            return True
    
    def full_data_validation_and_update(self) -> Dict[str, Any]:
        """
        完整的数据验证和更新流程
        
        Returns:
            验证和更新结果
        """
        print("开始完整数据验证和更新流程...")
        print("=" * 50)
        
        result = {
            "data_completeness_check": None,
            "training_data_validation": None,
            "knowledge_graph_updated": False,
            "overall_success": False
        }
        
        try:
            # 1. 检查数据完整性
            result["data_completeness_check"] = self.integrity_checker.check_data_completeness()
            
            # 2. 确保训练数据完整性
            training_data_complete = self.ensure_complete_training_data()
            if not training_data_complete:
                print("训练数据不完整，无法继续")
                return result
            
            # 3. 验证训练数据
            result["training_data_validation"] = self.integrity_checker.validate_training_data()
            
            # 4. 更新知识图谱
            result["knowledge_graph_updated"] = self.update_knowledge_graph_if_needed()
            
            # 5. 整体成功标志
            result["overall_success"] = (
                training_data_complete and 
                result["knowledge_graph_updated"]
            )
            
            print("=" * 50)
            print("完整数据验证和更新流程完成")
            print(f"整体成功: {result['overall_success']}")
            
        except Exception as e:
            print(f"完整数据验证和更新流程失败: {e}")
            import traceback
            traceback.print_exc()
        
        return result


def main():
    """主函数：演示集成数据管理和知识图谱更新"""
    print("集成数据管理和知识图谱更新演示")
    print("=" * 40)
    
    try:
        # 创建集成数据管理器
        data_manager = IntegratedDataManager()
        
        # 执行完整验证和更新流程
        result = data_manager.full_data_validation_and_update()
        
        # 显示结果
        print("\n最终结果:")
        print(f"  数据完整性检查完成: {result['data_completeness_check'] is not None}")
        print(f"  训练数据验证完成: {result['training_data_validation'] is not None}")
        print(f"  知识图谱更新成功: {result['knowledge_graph_updated']}")
        print(f"  整体流程成功: {result['overall_success']}")
        
    except Exception as e:
        print(f"演示过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()