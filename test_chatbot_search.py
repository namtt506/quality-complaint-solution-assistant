import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from knowledge_base import KnowledgeBase

def test_chatbot_search():
    """测试聊天机器人搜索功能"""
    kb = KnowledgeBase()
    
    print("=== 测试聊天机器人搜索功能 ===")
    
    # 模拟聊天机器人的搜索查询
    test_queries = [
        "MDCC-2023-005的 Root Cause Identification & Evaluation",
        "MDCC-2023-005的根因分析和评估",
        "Root Cause Identification for MDCC-2023-005",
        "MDCC-2023-005根本原因识别与评估"
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n{i}. 测试查询: '{query}'")
        content_matches = kb.search_files_by_content(query)
        
        if content_matches:
            print(f"   ✓ 找到 {len(content_matches)} 个匹配文件")
            for j, file in enumerate(content_matches[:2], 1):
                print(f"     {j}. 文件名: {file['filename']}")
                print(f"        匹配次数: {file['match_count']}")
                if file['matches']:
                    print(f"        第一个匹配上下文: {file['matches'][0]['context'][:100]}...")
        else:
            print(f"   ✗ 未找到匹配文件")

if __name__ == "__main__":
    test_chatbot_search()