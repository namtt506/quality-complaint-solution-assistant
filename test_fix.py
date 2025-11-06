from knowledge_base import KnowledgeBase

def test_fix():
    """测试修复后的搜索功能"""
    kb = KnowledgeBase()
    
    print("=== 测试修复后的搜索功能 ===")
    
    # 测试原始问题查询
    print("1. 测试原始问题查询:")
    query = "MDCC-2023-005的 Root Cause Identification & Evaluation"
    result = kb.search_files_by_content(query)
    print(f"   查询: '{query}'")
    print(f"   匹配文件数: {len(result)}")
    if result:
        print(f"   匹配文件: {result[0]['filename']}")
        if result[0]['matches']:
            print(f"   第一个匹配上下文: {result[0]['matches'][0]['context'][:100]}...")
    
    print()
    
    # 测试分段查询
    print("2. 测试分段查询:")
    queries = [
        "MDCC-2023-005",
        "Root Cause Identification", 
        "Evaluation",
        "Root Cause Identification & Evaluation"
    ]
    
    for query in queries:
        result = kb.search_files_by_content(query)
        print(f"   查询: '{query}' -> 匹配文件数: {len(result)}")
        if result:
            print(f"     匹配文件: {result[0]['filename']}")
    
    print()
    
    # 测试文件内容验证
    print("3. 验证文件内容:")
    file_detail = kb.get_file_by_id(33)  # MDCC-2023-005 Rev 00.pdf
    if file_detail:
        content = file_detail['content']
        print(f"   文件名: {file_detail['filename']}")
        print(f"   内容长度: {len(content)} 字符")
        
        # 检查关键内容
        checks = [
            "Root Cause Identification",
            "Evaluation",
            "MDCC-2023-005",
            "MDCC -2023-005"
        ]
        
        for check in checks:
            found = check in content
            print(f"   包含 '{check}': {found}")

if __name__ == "__main__":
    test_fix()