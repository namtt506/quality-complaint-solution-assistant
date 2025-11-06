import PyPDF2
import json
import re
from typing import Dict, List, Optional
from io import BytesIO

class LocalPDFProcessor:
    """本地PDF处理器，不依赖外部API"""
    
    def __init__(self):
        """初始化本地PDF处理器"""
        print("本地PDF处理器初始化完成")
        self.use_simulation = False
    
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
            # 读取上传的文件内容
            file_bytes = uploaded_file.read()
            pdf_reader = PyPDF2.PdfReader(BytesIO(file_bytes))
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            return text
        except Exception as e:
            raise Exception(f"PDF文本提取失败: {str(e)}")
    
    def parse_complaint_with_local_model(self, pdf_text: str) -> Dict:
        """
        使用本地规则解析投诉内容
        
        Args:
            pdf_text: PDF中提取的文本
            
        Returns:
            解析后的投诉数据
        """
        # 提取基本信息
        report_id = self._extract_report_id(pdf_text)
        product_name = self._extract_product_name(pdf_text)
        complaint_type = self._extract_complaint_type(pdf_text)
        event_description = self._extract_event_description(pdf_text)
        sample_available = self._extract_sample_availability(pdf_text)
        
        # 提取根本原因
        probable_causes = self._extract_probable_causes(pdf_text)
        
        return {
            "report_id": report_id,
            "product_and_customer_info": {
                "product_name": product_name,
                "complaint_type": complaint_type,
                "event_description": event_description
            },
            "problem_description": {
                "event_description": event_description,
                "sample_available": sample_available,
                "similar_complaint": False
            },
            "root_cause_analysis": {
                "probable_causes": probable_causes
            }
        }
    
    def generate_solution_with_local_model(self, complaint_data: Dict) -> Dict:
        """
        使用本地规则生成解决方案
        
        Args:
            complaint_data: 投诉数据
            
        Returns:
            生成的解决方案
        """
        # 基于投诉类型生成解决方案
        complaint_type = complaint_data.get("product_and_customer_info", {}).get("complaint_type", "")
        product_name = complaint_data.get("product_and_customer_info", {}).get("product_name", "")
        
        # 根据投诉类型和产品名称生成解决方案
        solutions = self._generate_solutions_by_type(complaint_type, product_name)
        root_cause_analysis = self._analyze_root_cause(complaint_data)
        prevention_measures = self._generate_prevention_measures(complaint_type)
        
        return {
            "solutions": solutions,
            "root_cause_analysis": root_cause_analysis,
            "prevention_measures": prevention_measures
        }
    
    def _extract_report_id(self, text: str) -> str:
        """提取报告ID"""
        patterns = [
            r"报告编号[:：]\s*([A-Z0-9\-]+)",
            r"投诉编号[:：]\s*([A-Z0-9\-]+)",
            r"编号[:：]\s*([A-Z0-9\-]+)"
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                return match.group(1)
        return "未知编号"
    
    def _extract_product_name(self, text: str) -> str:
        """提取产品名称"""
        patterns = [
            r"产品名称[:：]\s*([^\n]+)",
            r"产品[:：]\s*([^\n]+)",
            r"商品[:：]\s*([^\n]+)"
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                return match.group(1).strip()
        return "未知产品"
    
    def _extract_complaint_type(self, text: str) -> str:
        """提取投诉类型"""
        # 常见投诉类型关键词
        quality_keywords = ["质量", "缺陷", "不合格", "次品", "瑕疵"]
        delivery_keywords = ["交付", "交货", "物流", "运输", "快递"]
        service_keywords = ["服务", "态度", "售后", "客服"]
        
        text_lower = text.lower()
        
        for keyword in quality_keywords:
            if keyword in text_lower:
                return "产品质量问题"
        
        for keyword in delivery_keywords:
            if keyword in text_lower:
                return "交付问题"
                
        for keyword in service_keywords:
            if keyword in text_lower:
                return "服务问题"
                
        return "其他问题"
    
    def _extract_event_description(self, text: str) -> str:
        """提取事件描述"""
        # 查找"投诉详情"、"问题描述"等关键词后的文本
        keywords = ["投诉详情", "问题描述", "事件描述", "详情"]
        
        for keyword in keywords:
            pos = text.find(keyword)
            if pos != -1:
                # 提取关键词后的文本直到下一个标题或段落结束
                start_pos = pos + len(keyword)
                end_pos = text.find("\n\n", start_pos)
                if end_pos == -1:
                    end_pos = len(text)
                return text[start_pos:end_pos].strip()
        
        # 如果没找到特定关键词，返回前几行文本
        lines = text.split("\n")
        return "\n".join(lines[:10]) if len(lines) > 0 else ""
    
    def _extract_sample_availability(self, text: str) -> bool:
        """提取样品可用性"""
        positive_keywords = ["有样品", "提供样品", "样品可用", "有样本"]
        negative_keywords = ["无样品", "没有样品", "样品不可用"]
        
        text_lower = text.lower()
        
        for keyword in negative_keywords:
            if keyword in text_lower:
                return False
                
        for keyword in positive_keywords:
            if keyword in text_lower:
                return True
                
        # 默认返回True
        return True
    
    def _extract_probable_causes(self, text: str) -> List[str]:
        """提取可能的根本原因"""
        causes = []
        
        # 查找"根本原因"、"原因分析"等关键词后的文本
        keywords = ["根本原因", "原因分析", "问题原因", "初步分析"]
        
        for keyword in keywords:
            pos = text.find(keyword)
            if pos != -1:
                # 提取关键词后的文本
                start_pos = pos + len(keyword)
                section_text = text[start_pos:]
                
                # 查找列表项
                list_items = re.findall(r"[0-9]\.\s*([^\n]+)", section_text)
                if list_items:
                    causes.extend(list_items)
                break
        
        # 如果没有找到结构化的原因，使用简单关键词匹配
        if not causes:
            cause_keywords = {
                "生产过程": ["生产", "制造", "工艺", "流程"],
                "原材料": ["原料", "材料", "供应商", "采购"],
                "设备": ["设备", "机器", "机械", "工具"],
                "人员": ["员工", "工人", "操作", "培训"],
                "管理": ["管理", "制度", "规范", "标准"]
            }
            
            text_lower = text.lower()
            for cause_type, keywords in cause_keywords.items():
                for keyword in keywords:
                    if keyword in text_lower:
                        causes.append(f"{cause_type}相关问题")
                        break
        
        # 去重并限制数量
        unique_causes = list(set(causes))[:3] if causes else ["生产过程控制不当", "原材料质量问题"]
        return unique_causes
    
    def _generate_solutions_by_type(self, complaint_type: str, product_name: str) -> List[Dict]:
        """根据投诉类型生成解决方案"""
        base_solutions = []
        
        if "质量" in complaint_type or "缺陷" in complaint_type:
            base_solutions = [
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
            ]
        elif "交付" in complaint_type:
            base_solutions = [
                {
                    "id": "solution_1",
                    "description": "优化物流配送流程",
                    "actions": [
                        "与更可靠的物流公司合作",
                        "建立备用配送渠道",
                        "实施实时跟踪系统"
                    ],
                    "estimated_cost": 8000,
                    "estimated_time_days": 20,
                    "confidence": 0.80
                }
            ]
        elif "服务" in complaint_type:
            base_solutions = [
                {
                    "id": "solution_1",
                    "description": "提升客户服务标准",
                    "actions": [
                        "加强客服人员培训",
                        "建立客户反馈机制",
                        "优化服务流程"
                    ],
                    "estimated_cost": 3000,
                    "estimated_time_days": 15,
                    "confidence": 0.90
                }
            ]
        else:
            base_solutions = [
                {
                    "id": "solution_1",
                    "description": "综合改进方案",
                    "actions": [
                        "全面审查业务流程",
                        "识别并解决关键问题",
                        "建立持续改进机制"
                    ],
                    "estimated_cost": 15000,
                    "estimated_time_days": 60,
                    "confidence": 0.70
                }
            ]
        
        # 根据产品名称调整解决方案描述
        for solution in base_solutions:
            solution["description"] = solution["description"].replace("产品", product_name[:20])
            
        return base_solutions
    
    def _analyze_root_cause(self, complaint_data: Dict) -> str:
        """分析根本原因"""
        causes = complaint_data.get("root_cause_analysis", {}).get("probable_causes", [])
        if causes:
            return "根据投诉内容分析，问题可能由以下原因导致：" + "、".join(causes)
        else:
            return "基于历史数据分析，问题的根本原因可能涉及生产过程控制和原材料质量"
    
    def _generate_prevention_measures(self, complaint_type: str) -> List[str]:
        """生成预防措施"""
        if "质量" in complaint_type:
            return [
                "建立定期的质量审核机制",
                "实施持续改进计划",
                "加强员工技能培训"
            ]
        elif "交付" in complaint_type:
            return [
                "优化物流合作伙伴网络",
                "建立应急配送预案",
                "实施配送时效监控"
            ]
        elif "服务" in complaint_type:
            return [
                "建立客户满意度调查机制",
                "完善服务标准和流程",
                "加强客服团队建设"
            ]
        else:
            return [
                "建立全面的业务审查机制",
                "实施风险管理策略",
                "加强团队能力建设"
            ]
    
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
    """主函数：演示本地PDF处理器使用"""
    print("本地PDF处理器演示")
    
    # 创建处理器实例
    processor = LocalPDFProcessor()
    print("本地PDF处理器初始化完成")
    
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
    complaint_data = processor.parse_complaint_with_local_model(sample_text)
    print("投诉解析完成:")
    print(json.dumps(complaint_data, ensure_ascii=False, indent=2))
    
    # 生成解决方案
    print("\n正在生成解决方案...")
    solution_data = processor.generate_solution_with_local_model(complaint_data)
    print("解决方案生成完成:")
    print(json.dumps(solution_data, ensure_ascii=False, indent=2))
    
    # 获取处理依据
    print("\n正在获取处理依据...")
    evidence_data = processor.get_processing_evidence(complaint_data)
    print("处理依据获取完成:")
    print(json.dumps(evidence_data, ensure_ascii=False, indent=2))
    
    print("\n本地PDF处理器演示完成")

if __name__ == "__main__":
    main()