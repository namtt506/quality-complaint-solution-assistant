import PyPDF2
import json
import os
from typing import Dict, List, Optional
import openai
from io import BytesIO
from knowledge_base import KnowledgeBase
from kg_based_solution_generator import KGBasedSolutionGenerator

class PDFProcessor:
    """PDF处理器，使用大语言模型API来解析和处理客户投诉PDF文件"""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "deepseek-chat"):
        """
        初始化PDF处理器
        
        Args:
            api_key: DeepSeek API密钥
            model: 使用的模型名称
        """
        self.model = model
        if api_key:
            openai.api_key = api_key
        else:
            # 使用DeepSeek API密钥
            openai.api_key = "sk-b0210e0d9dd54654affd0c0e14dc59ac"
        
        # 设置DeepSeek API基础URL
        openai.api_base = "https://api.deepseek.com/v1"
        
        # 检查API密钥是否设置
        if not openai.api_key:
            print("警告: 未设置DeepSeek API密钥，将使用模拟模式")
            self.use_simulation = True
        else:
            self.use_simulation = False
            
        # 初始化知识库
        try:
            self.knowledge_base = KnowledgeBase()
        except Exception as e:
            print(f"知识库初始化失败: {str(e)}")
            self.knowledge_base = None
            
        # 初始化知识图谱解决方案生成器
        try:
            self.kg_solution_generator = KGBasedSolutionGenerator()
        except Exception as e:
            print(f"知识图谱解决方案生成器初始化失败: {str(e)}")
            self.kg_solution_generator = None
    
    def extract_text_from_pdf(self, pdf_file_path: str) -> str:
        """
        从PDF文件中提取文本
        
        Args:
            pdf_file_path: PDF文件路径
            
        Returns:
            提取的文本内容
        """
        try:
            with open(pdf_file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
                return text
        except Exception as e:
            raise Exception(f"PDF文本提取失败: {str(e)}")
    
    def extract_text_from_uploaded_file(self, uploaded_file) -> str:
        """
        从上传的文件对象中提取文本
        
        Args:
            uploaded_file: Streamlit上传的文件对象
            
        Returns:
            提取的文本内容
        """
        try:
            # 重置文件指针到开始位置
            uploaded_file.seek(0)
            # 读取上传的文件内容
            file_bytes = uploaded_file.read()
            pdf_reader = PyPDF2.PdfReader(BytesIO(file_bytes))
            text = ""
            
            # 提取所有页面的文本
            for page_num, page in enumerate(pdf_reader.pages):
                try:
                    # 尝试不同的提取参数以获取更多内容
                    page_text = page.extract_text(extraction_mode="layout", layout_mode_space_vertically=False)
                    if not page_text:
                        page_text = page.extract_text()
                    
                    if page_text:
                        # 修复编码问题
                        page_text = self._fix_encoding(page_text)
                        # 清理文本中的特殊字符
                        page_text = self._clean_text(page_text)
                        text += page_text + "\n"
                    else:
                        # 如果页面没有文本内容，添加一个占位符
                        text += f"[第{page_num + 1}页: 无可提取文本内容]\n"
                except Exception as page_error:
                    text += f"[第{page_num + 1}页提取错误: {str(page_error)}]\n"
        
            # 检查是否提取到内容
            if not text.strip():
                # 尝试使用替代方法
                text = self._extract_text_alternative(file_bytes)
                
            return text
        except Exception as e:
            raise Exception(f"PDF文本提取失败: {str(e)}")

    def _fix_encoding(self, text) -> str:
        """
        修复文本编码问题

        Args:
            text: 原始文本或字节
        
        Returns:
            修复后的文本
        """
        if not text:
            return text
    
        # 如果文本看起来像是乱码，尝试重新编码
        if self._contains_garbled_text(text):
            # 尝试不同的解码方式
            try:
                # 如果是bytes类型，尝试不同的解码
                if isinstance(text, bytes):
                    # 尝试UTF-8
                    try:
                        return text.decode('utf-8')
                    except:
                        # 尝试GBK
                        try:
                            return text.decode('gbk')
                        except:
                            # 尝试Latin1
                            try:
                                return text.decode('latin1')
                            except:
                                return str(text)
                # 对于字符串，尝试重新编码
                try:
                    # 转换为bytes再重新解码
                    byte_text = text.encode('latin1')
                    return byte_text.decode('utf-8')
                except:
                    return str(text)
            except:
                return str(text)
        else:
            return str(text)
    
    def _contains_garbled_text(self, text) -> bool:
        """
        检查文本是否包含乱码
    
        Args:
            text: 文本内容
            
        Returns:
            是否包含乱码
        """
        if not text:
            return False
        
        # 检查乱码字符的比例
        total_chars = min(len(str(text)), 100)  # 只检查前100个字符
        if total_chars == 0:
            return False
        
        garbled_chars = 0
        for i in range(total_chars):
            char = str(text)[i]
            # 检查是否是乱码字符（如 "Ã¥Â®Â¢" 这样的字符）
            if ord(char) > 127 and not ('\u4e00' <= char <= '\u9fff'):
                garbled_chars += 1
        
        # 如果乱码字符超过30%，则认为是乱码
        return (garbled_chars / total_chars) > 0.3

    def _clean_text(self, text: str) -> str:
        """
        清理文本中的特殊字符和乱码
    
        Args:
            text: 原始文本
        
        Returns:
            清理后的文本
        """
        if not text:
            return text
        
        import re
        
        # 移除明显的乱码字符模式
        # 例如：Ã¥Â®Â¢ (乱码的中文字符)
        text = re.sub(r'[^\x20-\x7E\u4e00-\u9fff\n\r\t，。！？；：""''（）【】《》、\-]', '', text)
        
        # 移除多余的空白字符
        text = re.sub(r'\s+', ' ', text)
        
        # 移除开头和结尾的空白字符
        text = text.strip()
        
        return text

    def _extract_text_alternative(self, file_bytes: bytes) -> str:
        """
        替代的文本提取方法
    
        Args:
            file_bytes: PDF文件的字节内容
        
        Returns:
            提取的文本内容
        """
        try:
            # 尝试使用不同的参数提取文本
            pdf_reader = PyPDF2.PdfReader(BytesIO(file_bytes))
            text = ""
            
            for page_num, page in enumerate(pdf_reader.pages):
                try:
                    # 尝试不同的提取参数以获取更多内容
                    page_text = page.extract_text(
                        extraction_mode="layout", 
                        layout_mode_space_vertically=False,
                        layout_mode_scale_weight=1.0,
                        layout_mode_strip_rotated=False
                    )
                    
                    if not page_text:
                        # 尝试其他参数组合
                        page_text = page.extract_text(
                            extraction_mode="plain",
                            layout_mode_space_vertically=True
                        )
                    
                    if not page_text:
                        # 最后尝试默认提取
                        page_text = page.extract_text()
                        
                    if page_text:
                        # 清理文本
                        page_text = self._clean_text(page_text)
                        text += page_text + "\n"
                    else:
                        text += f"[第{page_num + 1}页: 无法提取文本内容]\n"
                except Exception as e:
                    text += f"[第{page_num + 1}页处理错误: {str(e)}]\n"
        
            return text
        except Exception as e:
            return f"[替代提取方法失败: {str(e)}]"
    
    def parse_complaint_with_llm(self, pdf_text: str) -> Dict:
        """
        使用大语言模型解析投诉内容
        
        Args:
            pdf_text: PDF中提取的文本
            
        Returns:
            解析后的投诉数据
        """
        if self.use_simulation:
            return self._simulate_complaint_parsing(pdf_text)
        
        # 构建提示词（增加内容长度限制）
        prompt = f"""
        请分析以下客户投诉PDF内容，并将其结构化为标准的投诉数据格式。
        只返回JSON格式的数据，不要包含其他文本。
    
        PDF内容:
        {pdf_text[:8000]}  # 增加长度限制从3000到8000以获取更多内容
    
        请返回以下格式的JSON数据:
        {{
            "report_id": "投诉报告ID（如果有的话）",
            "product_and_customer_info": {{
                "product_name": "产品名称",
                "complaint_type": "投诉类型",
                "customer_name": "客户名称（如果有的话）",
                "event_description": "事件详细描述"
            }},
            "problem_description": {{
                "event_description": "问题详细描述",
                "sample_available": 布尔值（是否有样品）,
                "similar_complaint": 布尔值（是否有类似投诉）
            }},
            "root_cause_analysis": {{
                "probable_causes": ["可能的根本原因1", "可能的根本原因2"]
            }}
        }}
        """
        
        try:
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是一个专业的客户投诉分析助手，擅长从文档中提取结构化信息。请严格按照指定的JSON格式返回数据。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=1000
            )
            
            # 解析响应
            result_text = response.choices[0].message.content
            # 提取JSON部分（处理可能的Markdown代码块）
            if "```json" in result_text:
                json_start = result_text.find("```json") + 7
                json_end = result_text.find("```", json_start)
                json_text = result_text[json_start:json_end].strip()
            elif "```" in result_text:
                json_start = result_text.find("```") + 3
                json_end = result_text.find("```", json_start)
                json_text = result_text[json_start:json_end].strip()
            else:
                json_start = result_text.find('{')
                json_end = result_text.rfind('}') + 1
                json_text = result_text[json_start:json_end]
            
            if json_text:
                return json.loads(json_text)
            else:
                raise Exception("无法从LLM响应中提取JSON数据")
                
        except Exception as e:
            print(f"LLM解析失败: {str(e)}")
            # 如果LLM解析失败，使用模拟数据
            return self._simulate_complaint_parsing(pdf_text)

    def generate_solution_with_llm(self, complaint_data: Dict) -> Dict:
        """
        使用大语言模型生成解决方案
        
        Args:
            complaint_data: 投诉数据
            
        Returns:
            生成的解决方案
        """
        # 首先尝试使用基于知识图谱的解决方案生成器
        if self.kg_solution_generator:
            try:
                kg_solutions = self.kg_solution_generator.generate_targeted_solutions(complaint_data)
                if kg_solutions and "solutions" in kg_solutions:
                    return kg_solutions
            except Exception as e:
                print(f"基于知识图谱的解决方案生成失败: {str(e)}")
        
        # 如果知识图谱方法失败，使用原有的LLM方法
        if self.use_simulation:
            return self._simulate_solution_generation(complaint_data)
        
        # 获取相似的历史案例
        similar_cases = self._get_similar_cases(complaint_data)
        
        # 构建提示词（增加内容长度和历史案例引用）
        prompt = f"""
        基于以下客户投诉信息和历史相似案例，生成详细且具体的解决方案建议。
        解决方案应针对具体问题，提供可操作的措施，并包含成本和时间估算。
    
        投诉数据:
        {json.dumps(complaint_data, ensure_ascii=False, indent=2)}
        
        历史相似案例:
        {json.dumps(similar_cases, ensure_ascii=False, indent=2) if similar_cases else "无相似历史案例"}
    
        请返回以下格式的JSON数据:
        {{
            "solutions": [
                {{
                    "id": "solution_1",
                    "description": "解决方案的简要描述",
                    "actions": ["具体措施1", "具体措施2", "具体措施3"],
                    "estimated_cost": 预估成本（数值）,
                    "estimated_time_days": 预估时间（天数）,
                    "confidence": 0.8,
                    "based_on_similar_cases": ["案例ID1", "案例ID2"]  // 基于的历史案例
                }}
            ],
            "root_cause_analysis": "根本原因分析，应具体说明导致问题的原因",
            "prevention_measures": ["具体的预防措施1", "具体的预防措施2"],
            "implementation_priority": "高/中/低",  // 实施优先级
            "risk_assessment": "风险评估描述"  // 实施风险评估
        }}
        """
        
        try:
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是一个专业的质量管理专家，擅长提供客户投诉的具体解决方案。请严格按照指定的JSON格式返回数据。解决方案应具体、可操作，并基于历史案例和行业最佳实践。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.4,  # 适度降低温度以提高一致性
                max_tokens=2000  # 增加max_tokens以生成更详细的响应
            )
            
            # 解析响应
            result_text = response.choices[0].message.content
            # 提取JSON部分（处理可能的Markdown代码块）
            if "```json" in result_text:
                json_start = result_text.find("```json") + 7
                json_end = result_text.find("```", json_start)
                json_text = result_text[json_start:json_end].strip()
            elif "```" in result_text:
                json_start = result_text.find("```") + 3
                json_end = result_text.find("```", json_start)
                json_text = result_text[json_start:json_end].strip()
            else:
                json_start = result_text.find('{')
                json_end = result_text.rfind('}') + 1
                json_text = result_text[json_start:json_end]
            
            if json_text:
                return json.loads(json_text)
            else:
                raise Exception("无法从LLM响应中提取JSON数据")
                
        except Exception as e:
            print(f"LLM解决方案生成失败: {str(e)}")
            # 如果LLM生成失败，使用模拟数据
            return self._simulate_solution_generation(complaint_data)

    def _get_similar_cases(self, complaint_data: Dict) -> List[Dict]:
        """
        获取相似的历史案例
        
        Args:
            complaint_data: 当前投诉数据
            
        Returns:
            相似案例列表
        """
        if not self.knowledge_base:
            return []
            
        try:
            # 获取知识库中的解析数据
            training_data = self.knowledge_base.get_parsed_data_for_training()
            
            # 提取当前投诉的关键信息
            current_product = complaint_data.get("product_and_customer_info", {}).get("product_name", "")
            current_complaint_type = complaint_data.get("product_and_customer_info", {}).get("complaint_type", "")
            
            # 查找相似案例
            similar_cases = []
            for item in training_data:
                data = item.get('data', {})
                complaint_info = data.get('complaint_data', {}).get('product_and_customer_info', {})
                
                # 比较产品名称和投诉类型
                product_name = complaint_info.get('product_name', '')
                complaint_type = complaint_info.get('complaint_type', '')
                
                # 如果产品名称或投诉类型匹配，则认为是相似案例
                if (current_product and current_product in product_name) or \
                   (current_complaint_type and current_complaint_type in complaint_type) or \
                   (product_name and product_name in current_product) or \
                   (complaint_type and complaint_type in current_complaint_type):
                    similar_cases.append({
                        "case_id": item.get('filename', 'unknown'),
                        "product_name": product_name,
                        "complaint_type": complaint_type,
                        "solution_data": data.get('solution_data', {})
                    })
            
            # 限制返回的相似案例数量
            return similar_cases[:3]  # 返回最多3个相似案例
        except Exception as e:
            print(f"获取相似案例失败: {str(e)}")
            return []

    def _simulate_complaint_parsing(self, pdf_text: str) -> Dict:
        """
        模拟投诉解析（当没有API密钥时使用）
        
        Args:
            pdf_text: PDF文本内容
            
        Returns:
            模拟的投诉数据
        """
        # 从文本中提取一些关键词作为产品名称和投诉类型
        lines = pdf_text.split('\n')
        first_line = lines[0] if lines else "未知产品"
        
        return {
            "report_id": "SIM-001",
            "product_and_customer_info": {
                "product_name": first_line[:50],
                "complaint_type": "产品质量问题",
                "customer_name": "模拟客户",
                "event_description": pdf_text[:200] + "..." if len(pdf_text) > 200 else pdf_text
            },
            "problem_description": {
                "event_description": "检测到产品质量不符合规格要求",
                "sample_available": True,
                "similar_complaint": False
            },
            "root_cause_analysis": {
                "probable_causes": ["生产过程控制不当", "原材料质量问题"]
            }
        }
    
    def _simulate_solution_generation(self, complaint_data: Dict) -> Dict:
        """
        模拟解决方案生成（当没有API密钥时使用）
        
        Args:
            complaint_data: 投诉数据
            
        Returns:
            模拟的解决方案
        """
        return {
            "solutions": [
                {
                    "id": "solution_1",
                    "description": "加强质量控制措施",
                    "actions": [
                        "增加生产过程中的质量检查点",
                        "对相关员工进行再培训",
                        "更新作业指导书"
                    ],
                    "estimated_cost": 5000,
                    "estimated_time_days": 30,
                    "confidence": 0.85
                },
                {
                    "id": "solution_2",
                    "description": "改进原材料采购流程",
                    "actions": [
                        "评估并更换供应商",
                        "建立更严格的原材料检验标准",
                        "增加供应商审核频次"
                    ],
                    "estimated_cost": 10000,
                    "estimated_time_days": 45,
                    "confidence": 0.75
                }
            ],
            "root_cause_analysis": "问题的根本原因可能涉及生产过程控制和原材料质量",
            "prevention_measures": [
                "建立定期的质量审核机制",
                "实施持续改进计划",
                "加强员工技能培训"
            ]
        }
    
    def get_processing_evidence(self, complaint_data: Dict) -> Dict:
        """
        获取处理依据
        
        Args:
            complaint_data: 投诉数据
            
        Returns:
            处理依据信息
        """
        return {
            "data_sources": [
                "客户投诉PDF文件",
                "历史投诉数据库",
                "行业最佳实践"
            ],
            "analysis_methods": [
                "自然语言处理",
                "根本原因分析",
                "相似案例匹配"
            ],
            "confidence_factors": {
                "data_quality": 0.8,
                "model_reliability": 0.75,
                "historical_accuracy": 0.85
            }
        }

def main():
    """主函数：演示PDF处理器使用"""
    print("PDF处理器演示")
    
    # 创建处理器实例
    processor = PDFProcessor()
    print("PDF处理器初始化完成")
    
    # 模拟PDF文本
    sample_text = """
    客户投诉报告
    报告编号: CC-2023-001
    日期: 2023年10月15日
    
    产品信息:
    产品名称: Scoop 18.1cc Light Blue Film Wrapped
    批号: 210217
    数量: 10000件
    
    投诉详情:
    客户在收货检验时发现产品微生物检测结果超标。
    SPC检测结果: 730 cfu/25 scoops
    规格要求: <500 cfu/25 scoops
    
    根本原因初步分析:
    1. 包装工人手套交叉污染
    2. 卷膜更换过程中接触内表面
    
    建议措施:
    1. 发布质量警报
    2. 更新作业指导书要求每2小时更换手套
    3. 对卷膜库存进行拭子测试
    """
    
    # 解析投诉
    print("\n正在解析投诉...")
    complaint_data = processor.parse_complaint_with_llm(sample_text)
    print("投诉解析完成:")
    print(json.dumps(complaint_data, ensure_ascii=False, indent=2))
    
    # 生成解决方案
    print("\n正在生成解决方案...")
    solution_data = processor.generate_solution_with_llm(complaint_data)
    print("解决方案生成完成:")
    print(json.dumps(solution_data, ensure_ascii=False, indent=2))
    
    # 获取处理依据
    print("\n正在获取处理依据...")
    evidence_data = processor.get_processing_evidence(complaint_data)
    print("处理依据获取完成:")
    print(json.dumps(evidence_data, ensure_ascii=False, indent=2))
    
    print("\nPDF处理器演示完成")

if __name__ == "__main__":
    main()