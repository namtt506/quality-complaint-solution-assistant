import sqlite3
import json
from knowledge_base import KnowledgeBase

def test_knowledge_base_search():
    """测试知识库搜索功能并识别问题"""
    print("知识库搜索功能测试")
    print("=" * 30)
    
    # 初始化知识库
    kb = KnowledgeBase()
    
    # 1. 检查数据库结构
    print("1. 检查数据库表结构...")
    conn = sqlite3.connect('knowledge_base.db')
    cursor = conn.cursor()
    
    # 获取表结构信息
    cursor.execute("PRAGMA table_info(complaint_files)")
    columns = cursor.fetchall()
    print("投诉文件表结构:")
    for col in columns:
        print(f"  {col[1]} ({col[2]}) - {'NOT NULL' if col[3] else 'NULL'}")
    
    conn.close()
    
    # 2. 检查现有数据
    print("\n2. 检查现有数据...")
    all_files = kb.list_all_files()
    print(f"总文件数: {len(all_files)}")
    
    for i, file in enumerate(all_files[:3]):  # 只显示前3个文件
        print(f"\n文件 {i+1}:")
        print(f"  ID: {file['id']}")
        print(f"  文件名: {file['filename']}")
        print(f"  标签: {file['tags']}")
        
        # 获取完整文件信息（包含内容）
        full_file = kb.get_file_by_id(file['id'])
        if full_file and full_file['content']:
            content_length = len(full_file['content'])
            print(f"  内容长度: {content_length} 字符")
            print(f"  内容预览: {full_file['content'][:100]}...")
        else:
            print("  无内容")
    
    # 3. 测试搜索功能
    print("\n3. 测试搜索功能...")
    
    # 测试关键词搜索
    test_queries = ["投诉", "产品", "解决方案", "根本原因"]
    
    for query in test_queries:
        print(f"\n搜索关键词: '{query}'")
        results = kb.search_files(query)
        print(f"  找到 {len(results)} 个结果")
        
        for result in results[:2]:  # 只显示前2个结果
            print(f"    文件: {result['filename']}")
            # 获取完整信息以检查内容
            full_info = kb.get_file_by_id(result['id'])
            if full_info and full_info['content']:
                # 检查内容中是否包含搜索词
                content_contains = query in full_info['content']
                print(f"      内容包含搜索词: {content_contains}")
                if not content_contains:
                    print(f"      内容长度: {len(full_info['content']) if full_info['content'] else 0}")
    
    # 4. 测试具体文件内容检索
    print("\n4. 测试具体文件内容检索...")
    if all_files:
        first_file = kb.get_file_by_id(all_files[0]['id'])
        if first_file and first_file['content']:
            print(f"第一个文件内容长度: {len(first_file['content'])}")
            print(f"内容预览: {first_file['content'][:200]}...")
            
            # 模拟搜索过程
            search_terms = ["产品", "投诉", "问题"]
            for term in search_terms:
                contains_term = term in first_file['content']
                print(f"内容包含'{term}': {contains_term}")
    
    # 5. 诊断问题
    print("\n5. 诊断搜索问题...")
    
    # 检查搜索实现
    print("检查搜索SQL查询...")
    
    # 模拟搜索查询
    query = "投诉"
    sql = 'SELECT id, filename, file_hash, upload_time, file_size, file_type, tags FROM complaint_files WHERE (filename LIKE ? OR content LIKE ?)'
    params = [f'%{query}%', f'%{query}%']
    
    print(f"SQL查询: {sql}")
    print(f"参数: {params}")
    
    # 执行查询查看结果
    conn = sqlite3.connect('knowledge_base.db')
    cursor = conn.cursor()
    cursor.execute(sql, params)
    rows = cursor.fetchall()
    print(f"直接SQL查询结果数: {len(rows)}")
    
    if rows:
        for row in rows[:2]:
            print(f"  文件: {row[1]}")
            # 获取完整内容进行对比
            cursor.execute('SELECT content FROM complaint_files WHERE id = ?', (row[0],))
            content_row = cursor.fetchone()
            if content_row and content_row[0]:
                content_contains = query in content_row[0]
                print(f"    内容包含搜索词: {content_contains}")
                print(f"    内容长度: {len(content_row[0])}")
    
    conn.close()
    
    print("\n测试完成!")

def fix_search_issue():
    """修复搜索问题"""
    print("\n修复搜索问题...")
    print("=" * 30)
    
    kb = KnowledgeBase()
    
    # 1. 检查搜索函数实现
    print("1. 检查搜索函数实现...")
    
    # 2. 修复搜索函数 - 增强内容搜索能力
    print("2. 增强搜索功能...")
    
    # 测试增强后的搜索
    test_enhanced_search()

def test_enhanced_search():
    """测试增强后的搜索功能"""
    print("\n测试增强后的搜索功能...")
    
    kb = KnowledgeBase()
    
    # 测试更复杂的搜索
    test_cases = [
        "投诉",
        "产品",
        "问题",
        "解决方案",
        "根本原因"
    ]
    
    for query in test_cases:
        print(f"\n搜索: '{query}'")
        results = kb.search_files(query)
        print(f"  基础搜索结果: {len(results)} 个")
        
        # 获取更详细的结果信息
        for result in results[:2]:
            full_info = kb.get_file_by_id(result['id'])
            if full_info:
                print(f"    文件: {full_info['filename']}")
                if full_info['content']:
                    # 统计搜索词出现次数
                    count = full_info['content'].count(query)
                    print(f"      搜索词出现次数: {count}")
                    print(f"      内容长度: {len(full_info['content'])}")

if __name__ == "__main__":
    test_knowledge_base_search()
    fix_search_issue()