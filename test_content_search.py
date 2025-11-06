from knowledge_base import KnowledgeBase

def test_content_search():
    """测试基于内容的搜索功能"""
    print("基于内容的搜索功能测试")
    print("=" * 30)
    
    # 初始化知识库
    kb = KnowledgeBase()
    
    # 显示知识库统计
    stats = kb.get_statistics()
    print(f"知识库统计:")
    print(f"- 总文件数: {stats['total_files']}")
    print(f"- 总大小: {stats['total_size']//1024//1024} MB")
    
    # 测试不同的搜索查询
    test_queries = [
        "微生物检测",
        "短塑",
        "手套交叉污染",
        "排气不足"
    ]
    
    for query in test_queries:
        print(f"\n搜索查询: '{query}'")
        files = kb.search_files(query)
        print(f"找到 {len(files)} 个匹配文件:")
        
        for i, file in enumerate(files[:3], 1):
            print(f"  {i}. {file['filename']}")
            
            # 获取文件详细信息以查看内容
            file_detail = kb.get_file_by_id(file['id'])
            if file_detail and file_detail['content']:
                # 在内容中查找查询词的位置
                content = file_detail['content']
                if query in content:
                    # 找到查询词的位置并显示上下文
                    pos = content.find(query)
                    start_pos = max(0, pos - 50)
                    end_pos = min(len(content), pos + len(query) + 50)
                    context = content[start_pos:end_pos]
                    print(f"     匹配上下文: ...{context}...")
                else:
                    print(f"     内容预览: {content[:100]}...")

if __name__ == "__main__":
    test_content_search()