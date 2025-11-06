import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from knowledge_base import KnowledgeBase

def enhanced_search_test():
    """增强搜索测试"""
    print("=== 增强搜索测试 ===")
    
    kb = KnowledgeBase()
    
    # 模拟聊天机器人的搜索过程
    query = "MDCC-2023-005的Root Cause Identification & Evaluation"
    print(f"查询: {query}")
    
    # 使用增强的搜索功能
    content_matches = kb.search_files_by_content(query)
    print(f"搜索结果: {len(content_matches)} 个匹配文件")
    
    if content_matches:
        file = content_matches[0]
        print(f"匹配文件: {file['filename']}")
        
        # 检查是否能获取完整的内容
        file_detail = kb.get_file_by_id(file['id'])
        if file_detail and file_detail['content']:
            content = file_detail['content']
            
            # 查找Root Cause Identification & Evaluation部分
            section_start = content.find("Root Cause Identification & Evaluation")
            if section_start != -1:
                # 查找结束位置
                end_patterns = [
                    "\n\nF) Corrective",
                    "\n\nF) Preventive", 
                    "\n\nF) ",
                    "\n\nG) ",
                    "\n\nH) "
                ]
                
                end_pos = len(content)
                for pattern in end_patterns:
                    pattern_pos = content.find(pattern, section_start + 50)
                    if pattern_pos != -1 and pattern_pos < end_pos:
                        end_pos = pattern_pos
                
                complete_section = content[section_start:end_pos]
                print(f"完整部分长度: {len(complete_section)} 字符")
                
                # 验证内容完整性
                if "5-Why" in complete_section and "1st Why" in complete_section and "5th Why" in complete_section:
                    print("✓ 完整的5-Why分析内容已获取")
                else:
                    print("⚠ 5-Why分析内容可能不完整")
                
                # 显示关键内容
                lines = complete_section.split('\n')
                key_lines = []
                for line in lines:
                    if any(keyword in line for keyword in ["Why:", "→", "5-Why", "root cause"]):
                        key_lines.append(line.strip())
                
                print("\n关键内容:")
                for line in key_lines[:10]:  # 显示前10行关键内容
                    print(f"  {line}")

def test_specific_content_extraction():
    """测试特定内容提取"""
    print("\n=== 特定内容提取测试 ===")
    
    kb = KnowledgeBase()
    target_file = kb.get_file_by_id(33)  # MDCC-2023-005 Rev 00.pdf
    
    if target_file and target_file['content']:
        content = target_file['content']
        
        # 提取Root Cause Identification & Evaluation部分
        start_marker = "Root Cause Identification & Evaluation"
        start_pos = content.find(start_marker)
        
        if start_pos != -1:
            # 查找结束位置
            end_patterns = ["\n\nF) Corrective", "\n\nF) Preventive", "\n\nF) ", "\n\nG) ", "\n\nH) "]
            end_pos = len(content)
            for pattern in end_patterns:
                pattern_pos = content.find(pattern, start_pos + len(start_marker))
                if pattern_pos != -1 and pattern_pos < end_pos:
                    end_pos = pattern_pos
            
            section_content = content[start_pos:end_pos]
            
            # 验证内容完整性
            print("内容完整性检查:")
            checks = [
                ("包含标题", start_marker in section_content),
                ("包含5-Why分析", "5-Why" in section_content),
                ("包含1st Why", "1st Why" in section_content),
                ("包含5th Why", "5th Why" in section_content),
                ("包含根本原因", "root cause" in section_content.lower()),
                ("包含验证信息", "QA interviewed" in section_content or "simulation" in section_content.lower())
            ]
            
            for check_name, result in checks:
                status = "✓" if result else "✗"
                print(f"  {status} {check_name}: {result}")
            
            # 统计内容
            print(f"\n统计信息:")
            print(f"  总字符数: {len(section_content)}")
            print(f"  行数: {len(section_content.split(chr(10)))}")
            print(f"  Why问题数: {section_content.count('Why:')}")

if __name__ == "__main__":
    enhanced_search_test()
    test_specific_content_extraction()
    print("\n=== 增强搜索测试完成 ===")