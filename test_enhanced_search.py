import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from knowledge_base import KnowledgeBase

def test_enhanced_search():
    """测试增强的搜索功能"""
    print("=== 测试增强的搜索功能 ===")
    
    # 初始化知识库
    kb = KnowledgeBase()
    
    # 测试用例
    test_cases = [
        "MDCC-2023-005的 Root Cause Identification & Evaluation",
        "MDCC-2023-005根本原因分析",
        "Root Cause Identification for MDCC-2023-005",
        "MDCC-2023-005的解决方案评估",
        "Evaluation of MDCC-2023-005 corrective actions"
    ]
    
    for i, query in enumerate(test_cases, 1):
        print(f"\n{i}. 测试查询: '{query}'")
        
        # 测试知识库直接搜索
        kb_result = kb.search_files_by_content(query)
        print(f"   知识库搜索结果: {len(kb_result)} 个匹配文件")
        
        # 显示匹配的文件名
        if kb_result:
            print(f"   匹配文件: {[f['filename'] for f in kb_result[:3]]}")

def test_specific_content_retrieval():
    """测试特定内容获取能力"""
    print("\n\n=== 测试特定内容获取能力 ===")
    
    # 获取特定文件的详细信息
    kb = KnowledgeBase()
    target_file = kb.get_file_by_id(33)  # MDCC-2023-005 Rev 00.pdf
    
    if target_file:
        print(f"目标文件: {target_file['filename']}")
        print(f"内容长度: {len(target_file['content'])} 字符")
        
        # 检查是否包含关键内容
        key_content = [
            "Root Cause Identification",
            "Evaluation",
            "Corrective",
            "Preventive"
        ]
        
        for content in key_content:
            found = content in target_file['content']
            print(f"包含 '{content}': {found}")
        
        # 测试精确位置检索
        print("\n测试精确位置检索:")
        content_matches = kb.search_files_by_content("Root Cause Identification & Evaluation")
        if content_matches:
            file = content_matches[0]
            print(f"文件: {file['filename']}")
            print(f"匹配次数: {file['match_count']}")
            if file['matches']:
                for i, match in enumerate(file['matches'][:3], 1):
                    print(f"  匹配 {i}: 位置 {match['position']}")
                    print(f"    上下文: {match['context'][:100]}...")

if __name__ == "__main__":
    test_enhanced_search()
    test_specific_content_retrieval()
    print("\n=== 测试完成 ===")