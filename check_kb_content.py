from knowledge_base import KnowledgeBase

def check_kb_content():
    """检查知识库内容"""
    kb = KnowledgeBase()
    
    # 获取所有文件
    files = kb.list_all_files()
    print(f"总文件数: {len(files)}")
    
    print("所有文件:")
    for i, file in enumerate(files[:10]):  # 只显示前10个
        print(f"  {i+1}. {file['filename']}")
    
    # 检查是否有MDCC-2023-005相关文件
    print("\n搜索MDCC-2023-005相关文件:")
    mdcc_files = kb.search_files("MDCC-2023-005")
    if mdcc_files:
        print(f"找到 {len(mdcc_files)} 个相关文件:")
        for file in mdcc_files:
            print(f"  - {file['filename']}")
            
            # 获取文件详细信息
            file_detail = kb.get_file_by_id(file['id'])
            if file_detail and file_detail['content']:
                print(f"    内容长度: {len(file_detail['content'])} 字符")
                # 显示前200个字符
                print(f"    内容预览: {file_detail['content'][:200]}...")
    else:
        print("未找到MDCC-2023-005相关文件")
    
    # 测试基于内容的搜索
    print("\n测试基于内容的搜索 'Root Cause Identification':")
    content_matches = kb.search_files_by_content("Root Cause Identification")
    if content_matches:
        print(f"找到 {len(content_matches)} 个匹配文件:")
        for file in content_matches[:3]:  # 只显示前3个
            print(f"  - {file['filename']}")
            print(f"    匹配次数: {file['match_count']}")
            if file['matches']:
                print(f"    第一个匹配上下文: {file['matches'][0]['context'][:100]}...")
    else:
        print("未找到包含'Root Cause Identification'的内容")

if __name__ == "__main__":
    check_kb_content()