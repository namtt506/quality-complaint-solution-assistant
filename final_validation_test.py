import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from knowledge_base import KnowledgeBase

def final_validation_test():
    """最终验证测试"""
    print("=== 最终验证测试 ===")
    
    kb = KnowledgeBase()
    
    # 测试原始问题
    print("1. 测试原始问题:")
    query = "MDCC-2023-005的 Root Cause Identification & Evaluation"
    print(f"   查询: {query}")
    
    # 搜索结果
    results = kb.search_files_by_content(query)
    print(f"   搜索结果: {len(results)} 个匹配文件")
    
    if results:
        file = results[0]
        print(f"   匹配文件: {file['filename']}")
        print(f"   匹配次数: {file['match_count']}")
        
        # 显示匹配的详细信息
        if file['matches']:
            print("   匹配详情:")
            for i, match in enumerate(file['matches'][:3], 1):
                print(f"     {i}. 位置: {match['position']}")
                print(f"        匹配文本: {match['matched_text']}")
                print(f"        上下文: {match['context'][:150]}...")
        
        # 获取完整文件内容
        file_detail = kb.get_file_by_id(file['id'])
        if file_detail and file_detail['content']:
            content = file_detail['content']
            
            # 查找Root Cause Identification部分
            root_cause_start = content.find("Root Cause Identification")
            if root_cause_start != -1:
                # 查找该部分的结束位置（下一个大标题或文件结尾）
                next_section = content.find("\n\nE)", root_cause_start)
                if next_section == -1:
                    next_section = len(content)
                
                root_cause_section = content[root_cause_start:next_section]
                print(f"\n   Root Cause Identification 部分内容:")
                print(f"   {root_cause_section[:500]}...")
            
            # 查找Evaluation部分
            evaluation_start = content.find("Evaluation")
            if evaluation_start != -1 and evaluation_start != root_cause_start:
                # 查找该部分的结束位置
                next_section = content.find("\n\nF)", evaluation_start)
                if next_section == -1:
                    next_section = len(content)
                
                evaluation_section = content[evaluation_start:next_section]
                print(f"\n   Evaluation 部分内容:")
                print(f"   {evaluation_section[:500]}...")
    
    # 测试其他相关查询
    print("\n2. 测试其他相关查询:")
    related_queries = [
        "MDCC-2023-005根本原因",
        "MDCC-2023-005评估",
        "Root Cause Identification MDCC-2023-005"
    ]
    
    for query in related_queries:
        results = kb.search_files_by_content(query)
        print(f"   查询 '{query}': {len(results)} 个匹配文件")
        if results:
            print(f"     匹配文件: {results[0]['filename']}")

def test_data_integrity():
    """测试数据完整性"""
    print("\n=== 数据完整性测试 ===")
    
    kb = KnowledgeBase()
    
    # 检查知识库统计信息
    stats = kb.get_statistics()
    print(f"知识库统计:")
    print(f"  总文件数: {stats['total_files']}")
    print(f"  总大小: {stats['total_size']//1024//1024} MB")
    print(f"  文件类型: {stats['file_types']}")
    
    # 检查文件完整性
    files = kb.list_all_files()
    files_with_content = 0
    files_with_parsed_data = 0
    
    for file in files[:10]:  # 检查前10个文件
        file_detail = kb.get_file_by_id(file['id'])
        if file_detail:
            if file_detail.get('content'):
                files_with_content += 1
            if file_detail.get('parsed_data'):
                files_with_parsed_data += 1
    
    print(f"\n前10个文件完整性检查:")
    print(f"  有内容的文件: {files_with_content}/10")
    print(f"  有解析数据的文件: {files_with_parsed_data}/10")

if __name__ == "__main__":
    final_validation_test()
    test_data_integrity()
    print("\n=== 最终验证测试完成 ===")
