import os
from knowledge_base import KnowledgeBase

def test_knowledge_retrieval():
    """测试知识库检索功能"""
    print("知识库检索功能测试")
    print("=" * 30)
    
    # 初始化知识库
    kb = KnowledgeBase()
    
    # 显示知识库统计
    stats = kb.get_statistics()
    print(f"知识库统计:")
    print(f"- 总文件数: {stats['total_files']}")
    print(f"- 总大小: {stats['total_size']//1024//1024} MB")
    
    # 列出所有文件
    print("\n所有文件:")
    all_files = kb.list_all_files()
    for i, file in enumerate(all_files[:5], 1):
        print(f"{i}. {file['filename']} - 标签: {file['tags']}")
    
    # 搜索测试
    print("\n搜索测试:")
    
    # 测试1: 按标签搜索
    print("\n1. 按标签搜索 '客户投诉':")
    files = kb.search_files("", ["客户投诉"])
    print(f"找到 {len(files)} 个文件")
    for i, file in enumerate(files[:3], 1):
        print(f"  {i}. {file['filename']}")
    
    # 测试2: 按内容搜索
    print("\n2. 按内容搜索 '投诉':")
    files = kb.search_files("投诉")
    print(f"找到 {len(files)} 个文件")
    
    # 测试3: 按文件名搜索
    print("\n3. 按文件名搜索 'test_complaint':")
    files = kb.search_files("test_complaint")
    print(f"找到 {len(files)} 个文件")
    for i, file in enumerate(files[:3], 1):
        print(f"  {i}. {file['filename']}")
        
        # 获取文件详细信息
        file_detail = kb.get_file_by_id(file['id'])
        if file_detail and file_detail['content']:
            content_preview = file_detail['content'][:200]
            if len(file_detail['content']) > 200:
                content_preview += "..."
            print(f"     内容预览: {content_preview}")

if __name__ == "__main__":
    test_knowledge_retrieval()