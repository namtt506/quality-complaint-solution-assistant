from knowledge_base import KnowledgeBase

def analyze_search_issue():
    """分析搜索问题"""
    kb = KnowledgeBase()
    
    # 查找所有包含"MDCC-2023-005"的文件
    print("=== 查找包含'MDCC-2023-005'的文件 ===")
    files = kb.list_all_files()
    mdcc_005_files = []
    for file in files:
        if "MDCC-2023-005" in file['filename']:
            mdcc_005_files.append(file)
    
    print(f"找到 {len(mdcc_005_files)} 个包含'MDCC-2023-005'的文件:")
    for file in mdcc_005_files:
        print(f"  - {file['filename']}")
        
        # 获取文件详细信息
        file_detail = kb.get_file_by_id(file['id'])
        if file_detail:
            print(f"    ID: {file_detail['id']}")
            print(f"    内容长度: {len(file_detail.get('content', '') or '')}")
            if file_detail.get('content'):
                content = file_detail['content']
                print(f"    内容预览: {content[:200]}...")
                
                # 检查是否包含特定内容
                if "Root Cause Identification" in content:
                    print("    ✓ 包含 'Root Cause Identification'")
                else:
                    print("    ✗ 不包含 'Root Cause Identification'")
                    
                if "Evaluation" in content:
                    print("    ✓ 包含 'Evaluation'")
                else:
                    print("    ✗ 不包含 'Evaluation'")
        print()
    
    # 测试精确搜索
    print("=== 测试精确搜索 ===")
    # 1. 搜索完整的查询
    print("1. 搜索 'MDCC-2023-005的 Root Cause Identification & Evaluation':")
    result1 = kb.search_files_by_content("MDCC-2023-005的 Root Cause Identification & Evaluation")
    print(f"   匹配文件数: {len(result1)}")
    
    # 2. 分别搜索各个部分
    print("2. 分别搜索各个部分:")
    result2 = kb.search_files_by_content("MDCC-2023-005")
    print(f"   'MDCC-2023-005' 匹配文件数: {len(result2)}")
    
    result3 = kb.search_files_by_content("Root Cause Identification")
    print(f"   'Root Cause Identification' 匹配文件数: {len(result3)}")
    
    result4 = kb.search_files_by_content("Evaluation")
    print(f"   'Evaluation' 匹配文件数: {len(result4)}")
    
    # 3. 搜索部分匹配
    print("3. 搜索部分匹配:")
    result5 = kb.search_files_by_content("Root Cause")
    print(f"   'Root Cause' 匹配文件数: {len(result5)}")
    
    # 4. 检查文件名搜索
    print("4. 文件名搜索:")
    result6 = kb.search_files("MDCC-2023-005")
    print(f"   文件名包含 'MDCC-2023-005' 的文件数: {len(result6)}")
    for file in result6[:3]:  # 显示前3个
        print(f"     - {file['filename']}")

if __name__ == "__main__":
    analyze_search_issue()