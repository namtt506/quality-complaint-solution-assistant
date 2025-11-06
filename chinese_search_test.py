import sqlite3
from knowledge_base import KnowledgeBase
import jieba

def test_chinese_encoding():
    """测试中文编码和搜索问题"""
    print("中文编码和搜索测试")
    print("=" * 30)
    
    # 检查数据库中的中文内容
    conn = sqlite3.connect('knowledge_base.db')
    cursor = conn.cursor()
    
    # 获取几个文件的内容进行分析
    cursor.execute('SELECT id, filename, content FROM complaint_files LIMIT 5')
    rows = cursor.fetchall()
    
    print("数据库中的文件内容分析:")
    for row in rows:
        file_id, filename, content = row
        print(f"\n文件 ID: {file_id}")
        print(f"文件名: {filename}")
        if content:
            print(f"内容长度: {len(content)} 字符")
            print(f"内容预览: {content[:100]}")
            
            # 检查是否包含中文
            has_chinese = any('\u4e00' <= char <= '\u9fff' for char in content)
            print(f"包含中文字符: {has_chinese}")
            
            # 尝试分词
            if has_chinese:
                terms = list(jieba.cut(content[:50]))  # 只对前50个字符分词
                print(f"分词结果: {terms[:5]}")
        else:
            print("无内容")
    
    conn.close()

def test_search_with_chinese_terms():
    """测试中文搜索词"""
    print("\n\n中文搜索词测试")
    print("=" * 30)
    
    kb = KnowledgeBase()
    
    # 测试常见的中文搜索词
    chinese_terms = [
        "投诉",
        "产品",
        "问题",
        "客户",
        "解决方案",
        "根本原因",
        "微生物",
        "包装",
        "短射"
    ]
    
    for term in chinese_terms:
        print(f"\n搜索 '{term}':")
        results = kb.search_files(term)
        print(f"  找到 {len(results)} 个结果")
        
        # 显示结果详情
        for result in results[:2]:
            print(f"    - {result['filename']}")

def test_content_retrieval():
    """测试内容检索完整性"""
    print("\n\n内容检索完整性测试")
    print("=" * 30)
    
    kb = KnowledgeBase()
    
    # 获取所有文件
    all_files = kb.list_all_files()
    print(f"总文件数: {len(all_files)}")
    
    # 检查前10个文件的内容检索
    for i, file_info in enumerate(all_files[:10]):
        full_file = kb.get_file_by_id(file_info['id'])
        if full_file:
            print(f"\n文件 {i+1}: {full_file['filename']}")
            print(f"  ID: {full_file['id']}")
            if full_file['content']:
                content_length = len(full_file['content'])
                print(f"  内容长度: {content_length}")
                # 检查是否包含中文
                has_chinese = any('\u4e00' <= char <= '\u9fff' for char in full_file['content'])
                print(f"  包含中文: {has_chinese}")
                
                # 尝试搜索一些关键词
                test_keywords = ["投诉", "产品", "问题"]
                for keyword in test_keywords:
                    if keyword in full_file['content']:
                        count = full_file['content'].count(keyword)
                        print(f"    包含'{keyword}': 是 ({count}次)")
                    else:
                        print(f"    包含'{keyword}': 否")
            else:
                print("  无内容")

def create_test_file_with_chinese():
    """创建包含中文的测试文件"""
    print("\n\n创建中文测试文件")
    print("=" * 30)
    
    kb = KnowledgeBase()
    
    # 创建一个包含完整中文内容的测试文件
    test_content = """
    客户投诉报告样本
    ==================
    
    报告编号: CC-2023-007
    日期: 2023年11月10日
    
    产品信息:
    - 产品名称: Medical Scoop 22.5cc Clear
    - 批号: 230520
    - 数量: 15000件
    
    投诉详情:
    客户在收货检验时发现产品存在以下问题:
    1. 产品表面有明显的划痕
    2. 部分产品出现变色现象
    3. 包装破损率超过标准要求
    
    根本原因分析:
    初步调查发现可能的原因包括:
    1. 生产过程中设备磨损导致产品表面划伤
    2. 储存环境温度过高引起产品变色
    3. 包装线操作不当造成包装破损
    
    建议措施:
    1. 立即停止相关批次产品的发货
    2. 对生产设备进行全面检查和维护
    3. 改善仓储环境温控系统
    4. 加强包装操作员培训
    """
    
    # 添加到知识库
    success = kb.add_test_file(
        filename="chinese_test_complaint.txt",
        content=test_content,
        tags=["测试", "中文", "客户投诉"]
    )
    
    if success:
        print("中文测试文件创建成功")
        
        # 测试搜索
        print("\n测试搜索:")
        results = kb.search_files("客户投诉")
        print(f"搜索'客户投诉'找到 {len(results)} 个结果")
        
        for result in results:
            print(f"  - {result['filename']}")
    else:
        print("中文测试文件创建失败")

if __name__ == "__main__":
    test_chinese_encoding()
    test_search_with_chinese_terms()
    test_content_retrieval()
    create_test_file_with_chinese()