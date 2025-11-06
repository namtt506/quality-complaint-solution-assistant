import json
from knowledge_base import KnowledgeBase
from typing import List, Dict, Any

def export_training_data(output_file: str = "training_data.json"):
    """
    从知识库导出训练数据
    
    Args:
        output_file: 输出文件名
    """
    try:
        # 初始化知识库
        kb = KnowledgeBase()
        
        # 获取解析后的数据
        training_data = kb.get_parsed_data_for_training()
        
        if not training_data:
            print("知识库中没有可用于训练的数据")
            return
        
        # 保存到文件
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(training_data, f, ensure_ascii=False, indent=2)
        
        print(f"成功导出 {len(training_data)} 条训练数据到 {output_file}")
        
        # 显示统计信息
        print("\n导出数据统计:")
        print(f"- 总记录数: {len(training_data)}")
        
        # 分析数据类型
        complaint_types = {}
        for item in training_data:
            data = item.get('data', {})
            product_info = data.get('product_and_customer_info', {})
            complaint_type = product_info.get('complaint_type', '未知类型')
            complaint_types[complaint_type] = complaint_types.get(complaint_type, 0) + 1
        
        print("- 投诉类型分布:")
        for ctype, count in complaint_types.items():
            print(f"  {ctype}: {count} 条记录")
            
    except Exception as e:
        print(f"导出训练数据失败: {str(e)}")

def convert_to_ccir_format(kb_training_data: List[Dict[str, Any]]) -> List[Dict]:
    """
    将知识库数据转换为CCIR格式
    
    Args:
        kb_training_data: 知识库训练数据
        
    Returns:
        CCIR格式的数据列表
    """
    ccir_data = []
    
    for item in kb_training_data:
        data = item.get('data', {})
        
        # 检查数据结构
        complaint_data = data.get('complaint_data', {})
        solution_data = data.get('solution_data', {})
        
        # 构建CCIR格式的数据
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
            "team_members": []
        }
        
        # 如果有解决方案数据，添加到纠正措施中
        if solution_data and "solutions" in solution_data:
            corrections = []
            for solution in solution_data["solutions"]:
                corrections.extend(solution.get("actions", []))
            ccir_item["corrective_preventive_actions"]["corrections"] = corrections
        
        # 如果有预防措施数据，添加到预防措施中
        if solution_data and "prevention_measures" in solution_data:
            ccir_item["corrective_preventive_actions"]["preventive"] = solution_data["prevention_measures"]
        
        ccir_data.append(ccir_item)
    
    return ccir_data

def convert_to_alpaca_format(kb_training_data: List[Dict[str, Any]]) -> List[Dict]:
    """
    将知识库数据转换为Alpaca格式
    
    Args:
        kb_training_data: 知识库训练数据
        
    Returns:
        Alpaca格式的数据列表
    """
    alpaca_data = []
    
    for item in kb_training_data:
        data = item.get('data', {})
        
        # 检查数据结构
        complaint_data = data.get('complaint_data', {})
        solution_data = data.get('solution_data', {})
        
        # 构建Alpaca格式的数据
        product_info = complaint_data.get("product_and_customer_info", {})
        problem_desc = complaint_data.get("problem_description", {})
        root_cause = complaint_data.get("root_cause_analysis", {})
        solutions = solution_data.get("solutions", []) if solution_data else []
        prevention = solution_data.get("prevention_measures", []) if solution_data else []
        
        # 构建指令
        instruction = f"分析关于{product_info.get('product_name', '某产品')}的客户投诉并提供解决方案"
        
        # 构建输入
        input_text = f"投诉类型: {product_info.get('complaint_type', '未知类型')}\n"
        input_text += f"问题描述: {problem_desc.get('event_description', '无描述')}\n"
        input_text += f"可能原因: {'; '.join(root_cause.get('probable_causes', ['无']))}"
        
        # 构建输出
        output_text = ""
        if solutions:
            output_text += "建议解决方案:\n"
            for i, solution in enumerate(solutions, 1):
                output_text += f"{i}. {solution.get('description', '无描述')}\n"
                output_text += f"   具体措施: {'; '.join(solution.get('actions', ['无']))}\n"
        
        if prevention:
            output_text += "\n预防措施:\n"
            for i, measure in enumerate(prevention, 1):
                output_text += f"{i}. {measure}\n"
        
        alpaca_item = {
            "instruction": instruction,
            "input": input_text,
            "output": output_text
        }
        
        alpaca_data.append(alpaca_item)
    
    return alpaca_data

def export_for_training(ccir_file: str = "ccir_training_data.json", 
                       alpaca_file: str = "alpaca_training_data.json"):
    """
    导出用于训练的数据
    
    Args:
        ccir_file: CCIR格式输出文件名
        alpaca_file: Alpaca格式输出文件名
    """
    try:
        # 初始化知识库
        kb = KnowledgeBase()
        
        # 获取解析后的数据
        training_data = kb.get_parsed_data_for_training()
        
        if not training_data:
            print("知识库中没有可用于训练的数据")
            return
        
        # 转换为CCIR格式
        ccir_data = convert_to_ccir_format(training_data)
        
        # 转换为Alpaca格式
        alpaca_data = convert_to_alpaca_format(training_data)
        
        # 保存CCIR格式数据
        with open(ccir_file, 'w', encoding='utf-8') as f:
            json.dump(ccir_data, f, ensure_ascii=False, indent=2)
        
        # 保存Alpaca格式数据
        with open(alpaca_file, 'w', encoding='utf-8') as f:
            json.dump(alpaca_data, f, ensure_ascii=False, indent=2)
        
        print(f"成功导出 {len(ccir_data)} 条CCIR格式数据到 {ccir_file}")
        print(f"成功导出 {len(alpaca_data)} 条Alpaca格式数据到 {alpaca_file}")
        
        # 显示统计信息
        print("\n导出数据统计:")
        print(f"- CCIR格式: {len(ccir_data)} 条记录")
        print(f"- Alpaca格式: {len(alpaca_data)} 条记录")
            
    except Exception as e:
        print(f"导出训练数据失败: {str(e)}")

def main():
    """主函数"""
    print("训练数据导出工具")
    print("=" * 30)
    
    # 导出原始格式数据
    export_training_data("training_data.json")
    
    # 导出训练格式数据
    export_for_training("ccir_training_data.json", "alpaca_training_data.json")
    
    print("\n导出完成!")

if __name__ == "__main__":
    main()