import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from knowledge_base import KnowledgeBase

def comprehensive_search_test():
    """全面搜索测试"""
    print("=== 全面搜索测试 ===")
    
    kb = KnowledgeBase()
    
    # 测试原始问题
    query = "MDCC-2023-005的Root Cause Identification & Evaluation"
    print(f"查询: {query}")
    
    # 使用基于内容的搜索
    content_matches = kb.search_files_by_content(query)
    print(f"基于内容的搜索结果: {len(content_matches)} 个匹配文件")
    
    if content_matches:
        file = content_matches[0]
        print(f"匹配文件: {file['filename']}")
        print(f"匹配次数: {file['match_count']}")
        
        # 获取完整文件内容
        file_detail = kb.get_file_by_id(file['id'])
        if file_detail:
            print(f"文件总长度: {len(file_detail['content'])} 字符")
            
            # 查找Root Cause Identification & Evaluation部分
            content = file_detail['content']
            section_start = content.find("Root Cause Identification & Evaluation")
            if section_start != -1:
                # 查找该部分的结束位置
                # 查找下一个大标题（通常以大写字母开头并后跟)）
                next_section = content.find("\n\n", section_start + 50)  # 跳过标题本身
                if next_section == -1:
                    next_section = len(content)
                else:
                    # 查找下一个大标题
                    next_title = content.find("\n\n", next_section + 2)
                    if next_title != -1:
                        next_section = next_title
                
                section_content = content[section_start:next_section]
                print(f"\nRoot Cause Identification & Evaluation 部分内容 ({len(section_content)} 字符):")
                print("=" * 50)
                print(section_content)
                print("=" * 50)
            
            # 使用get_file_content_with_context获取更多上下文
            context_result = kb.get_file_content_with_context(file['id'], "Root Cause Identification & Evaluation", 1000)
            if context_result.get('matches'):
                print(f"\n使用get_file_content_with_context获取的匹配:")
                for i, match in enumerate(context_result['matches'][:2], 1):
                    print(f"  匹配 {i}:")
                    print(f"    位置: {match['position']}")
                    print(f"    上下文 ({len(match['context'])} 字符):")
                    print(f"    {match['context'][:200]}...")
    
    # 测试更精确的搜索
    print("\n=== 更精确的搜索测试 ===")
    precise_query = "Root Cause Identification & Evaluation"
    precise_matches = kb.search_files_by_content(precise_query)
    print(f"精确查询 '{precise_query}' 的结果: {len(precise_matches)} 个匹配文件")
    
    if precise_matches:
        file = precise_matches[0]
        print(f"匹配文件: {file['filename']}")
        if file['matches']:
            print("前3个匹配:")
            for i, match in enumerate(file['matches'][:3], 1):
                print(f"  {i}. 位置: {match['position']}")
                print(f"     匹配文本: '{match['matched_text']}'")
                print(f"     上下文: {match['context'][:100]}...")

def test_get_complete_section():
    """测试获取完整部分"""
    print("\n=== 测试获取完整部分 ===")
    
    kb = KnowledgeBase()
    
    # 获取目标文件
    target_file = kb.get_file_by_id(33)  # MDCC-2023-005 Rev 00.pdf
    if target_file and target_file['content']:
        content = target_file['content']
        print(f"文件: {target_file['filename']}")
        print(f"总长度: {len(content)} 字符")
        
        # 查找Root Cause Identification & Evaluation部分
        start_marker = "Root Cause Identification & Evaluation"
        start_pos = content.find(start_marker)
        
        if start_pos != -1:
            print(f"找到起始标记，位置: {start_pos}")
            
            # 查找结束位置（下一个主要部分）
            # 查找类似 "F) Corrective" 或 "F) Preventive" 的模式
            end_patterns = [
                "\n\nF) Corrective",
                "\n\nF) Preventive", 
                "\n\nF) ",
                "\n\nG) ",
                "\n\nH) "
            ]
            
            end_pos = len(content)  # 默认到文件末尾
            for pattern in end_patterns:
                pattern_pos = content.find(pattern, start_pos + len(start_marker))
                if pattern_pos != -1 and pattern_pos < end_pos:
                    end_pos = pattern_pos
            
            print(f"结束位置: {end_pos}")
            
            # 提取完整部分
            complete_section = content[start_pos:end_pos]
            print(f"完整部分长度: {len(complete_section)} 字符")
            print("\n完整部分内容:")
            print("=" * 50)
            print(complete_section)
            print("=" * 50)

if __name__ == "__main__":
    comprehensive_search_test()
    test_get_complete_section()
    print("\n=== 测试完成 ===")