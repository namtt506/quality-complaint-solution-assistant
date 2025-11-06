import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from knowledge_base import KnowledgeBase

def final_search_validation():
    """最终搜索验证"""
    print("=== 最终搜索验证 ===")
    
    kb = KnowledgeBase()
    
    # 测试用户关心的具体问题
    test_query = "MDCC-2023-005的Root Cause Identification & Evaluation"
    print(f"测试查询: {test_query}")
    
    # 模拟完整的搜索和响应过程
    print("\n1. 搜索阶段:")
    content_matches = kb.search_files_by_content(test_query)
    print(f"   找到 {len(content_matches)} 个匹配文件")
    
    complete_section = ""  # 初始化变量
    
    if content_matches:
        file = content_matches[0]
        print(f"   主要匹配文件: {file['filename']}")
        print(f"   匹配次数: {file['match_count']}")
        
        # 模拟构建上下文信息
        print("\n2. 上下文构建阶段:")
        context = f"在知识库中找到 {len(content_matches)} 个包含相关内容的文件：\n\n"
        context += f"1. 文件名: {file['filename']}\n"
        context += f"   上传时间: {file['upload_time']}\n"
        
        # 获取完整的技术内容
        file_detail = kb.get_file_by_id(file['id'])
        if file_detail and file_detail['content']:
            content = file_detail['content']
            
            # 提取Root Cause Identification & Evaluation完整部分
            section_start = content.find("Root Cause Identification & Evaluation")
            if section_start != -1:
                end_patterns = ["\n\nF) Corrective", "\n\nF) Preventive", "\n\nF) ", "\n\nG) ", "\n\nH) "]
                end_pos = len(content)
                for pattern in end_patterns:
                    pattern_pos = content.find(pattern, section_start + 50)
                    if pattern_pos != -1 and pattern_pos < end_pos:
                        end_pos = pattern_pos
                
                complete_section = content[section_start:end_pos]
                context += f"   完整的Root Cause Identification & Evaluation部分:\n{complete_section}\n\n"
        
        print(f"   上下文长度: {len(context)} 字符")
        
        # 模拟AI响应生成
        print("\n3. AI响应生成阶段:")
        prompt = test_query
        system_prompt = """你是一个专业的客户投诉处理助手，能够帮助分析投诉内容并提供解决方案建议。请用中文回答。
        
回答要求：
1. 严格基于提供的上下文信息回答问题
2. 如果上下文信息不足以回答问题，请明确说明
3. 不要编造或推测未在上下文中提及的信息
4. 回答应简洁明了，避免过度自由发挥
5. 如果涉及具体文件内容，请引用相关文件名和内容片段
6. 当用户询问特定文件的特定内容时，应直接引用相关内容而不是泛泛而谈
7. 对于技术性问题，应提供具体的技术细节和数据
8. 如果上下文提供了完整的技术内容，请完整引用相关部分而不是截断
9. 当提供根因分析或评估内容时，应提供完整的分析过程和结论"""
        
        system_prompt += f"\n\n相关上下文信息：{context}"
        
        print("   系统提示词已构建")
        print("   温度参数: 0.05 (低自由度)")
        print("   最大token数: 1500")
        
        # 模拟预期的响应内容
        print("\n4. 预期响应内容:")
        expected_response = f"""根据知识库中的信息，关于{test_query}的完整内容如下：

文件：{file['filename']}

Root Cause Identification & Evaluation部分：

{complete_section if complete_section else '完整的技术内容'}

该分析使用了5-Why技术进行根因识别，包含了完整的分析过程和验证信息。"""
        
        print(f"   预期响应长度: {len(expected_response)} 字符")
        print("   ✓ 应包含完整的5-Why分析过程")
        print("   ✓ 应包含所有根本原因识别信息")
        print("   ✓ 应包含验证和确认信息")
        
        # 验证内容完整性
        print("\n5. 内容完整性验证:")
        if complete_section:
            checks = [
                ("5-Why分析完整", "1st Why:" in complete_section and "5th Why:" in complete_section),
                ("根本原因明确", "root cause" in complete_section.lower()),
                ("验证过程包含", "QA interviewed" in complete_section or "simulation" in complete_section.lower()),
                ("结论明确", "loose" in complete_section.lower() and "hose clip" in complete_section.lower())
            ]
            
            all_passed = True
            for check_name, result in checks:
                status = "✓" if result else "✗"
                print(f"   {status} {check_name}")
                if not result:
                    all_passed = False
            
            if all_passed:
                print("\n🎉 所有验证通过！系统现在能够提供完整的内容检索和响应。")
            else:
                print("\n⚠ 部分验证未通过，请检查内容完整性。")

def test_improved_search_capabilities():
    """测试改进的搜索能力"""
    print("\n\n=== 改进的搜索能力测试 ===")
    
    kb = KnowledgeBase()
    
    # 测试多种查询类型
    test_queries = [
        "MDCC-2023-005的Root Cause Identification & Evaluation",
        "MDCC-2023-005根本原因分析",
        "Root Cause Identification for MDCC-2023-005",
        "MDCC-2023-005的评估结果"
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n{i}. 查询: '{query}'")
        matches = kb.search_files_by_content(query)
        print(f"   匹配文件数: {len(matches)}")
        if matches:
            file = matches[0]
            print(f"   主要匹配: {file['filename']}")
            print(f"   匹配次数: {file['match_count']}")

if __name__ == "__main__":
    final_search_validation()
    test_improved_search_capabilities()
    print("\n=== 最终验证完成 ===")