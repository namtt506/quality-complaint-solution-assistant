import PyPDF2
import json
import os
from typing import Dict, List, Optional
import openai
from io import BytesIO

class InnovativeSolutionGenerator:
    """创新解决方案生成器，使用大语言模型API生成创新的客户投诉解决方案"""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "deepseek-chat"):
        """
        初始化创新解决方案生成器
        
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
    
    def generate_innovative_solutions(self, complaint_data: Dict, context: str = "") -> Dict:
        """
        生成创新的解决方案
        
        Args:
            complaint_data: 投诉数据
            context: 额外的上下文信息
            
        Returns:
            创新的解决方案
        """
        if self.use_simulation:
            return self._simulate_innovative_solutions(complaint_data)
        
        # 构建提示词
        prompt = f"""
        基于以下客户投诉信息和上下文，生成创新且实用的解决方案建议。
        请提供独特、有创意但可行的解决方案，超越传统的处理方式。
        
        投诉数据:
        {json.dumps(complaint_data, ensure_ascii=False, indent=2)}
        
        上下文信息:
        {context}
        
        请返回以下格式的JSON数据:
        {{
            "innovative_solutions": [
                {{
                    "id": "innovative_solution_1",
                    "title": "创新解决方案标题",
                    "description": "解决方案的详细描述",
                    "innovation_points": ["创新点1", "创新点2"],
                    "implementation_steps": ["实施步骤1", "实施步骤2", "实施步骤3"],
                    "estimated_cost": 预估成本（数值）,
                    "estimated_time_days": 预估时间（天数）,
                    "confidence": 0.8,
                    "benefits": ["预期收益1", "预期收益2"]
                }}
            ],
            "technology_recommendations": ["技术建议1", "技术建议2"],
            "preventive_innovations": ["预防性创新措施1", "预防性创新措施2"]
        }}
        """
        
        try:
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是一个创新解决方案专家，擅长提供独特且实用的客户投诉处理方案。请严格按照指定的JSON格式返回数据。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,  # 增加温度以支持创新性回答
                max_tokens=2000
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
            print(f"创新解决方案生成失败: {str(e)}")
            # 如果LLM生成失败，使用模拟数据
            return self._simulate_innovative_solutions(complaint_data)
    
    def _simulate_innovative_solutions(self, complaint_data: Dict) -> Dict:
        """
        模拟创新解决方案生成（当没有API密钥时使用）
        
        Args:
            complaint_data: 投诉数据
            
        Returns:
            模拟的创新解决方案
        """
        return {
            "innovative_solutions": [
                {
                    "id": "innovative_solution_1",
                    "title": "基于AI的质量预测系统",
                    "description": "部署机器学习模型实时监控生产过程，预测潜在质量问题",
                    "innovation_points": [
                        "使用实时数据分析预测质量问题",
                        "自动化质量控制减少人工干预"
                    ],
                    "implementation_steps": [
                        "收集历史生产数据",
                        "训练质量预测模型",
                        "部署实时监控系统",
                        "建立预警机制"
                    ],
                    "estimated_cost": 50000,
                    "estimated_time_days": 90,
                    "confidence": 0.85,
                    "benefits": [
                        "提前发现质量问题，减少客户投诉",
                        "降低质量控制成本"
                    ]
                },
                {
                    "id": "innovative_solution_2",
                    "title": "区块链质量追溯系统",
                    "description": "利用区块链技术建立完整的产品质量追溯链",
                    "innovation_points": [
                        "不可篡改的质量记录",
                        "全链条透明化追溯"
                    ],
                    "implementation_steps": [
                        "设计区块链架构",
                        "集成生产数据上链",
                        "开发追溯查询界面",
                        "培训相关人员"
                    ],
                    "estimated_cost": 100000,
                    "estimated_time_days": 120,
                    "confidence": 0.75,
                    "benefits": [
                        "提高客户信任度",
                        "快速定位问题源头"
                    ]
                }
            ],
            "technology_recommendations": [
                "引入物联网传感器实时监控生产环境",
                "使用计算机视觉技术自动检测产品缺陷"
            ],
            "preventive_innovations": [
                "建立基于大数据的质量风险评估模型",
                "开发移动端质量反馈应用，实现即时反馈"
            ]
        }

def main():
    """主函数：演示创新解决方案生成器使用"""
    print("创新解决方案生成器演示")
    
    # 创建生成器实例
    generator = InnovativeSolutionGenerator()
    print("创新解决方案生成器初始化完成")
    
    # 模拟投诉数据
    sample_complaint_data = {
        "report_id": "CC-2023-001",
        "product_and_customer_info": {
            "product_name": "Scoop 18.1cc Light Blue Film Wrapped",
            "complaint_type": "微生物检测超标",
            "customer_name": "某制药公司",
            "event_description": "客户在收货检验时发现产品微生物检测结果超标"
        },
        "problem_description": {
            "event_description": "SPC检测结果: 730 cfu/25 scoops，规格要求: <500 cfu/25 scoops",
            "sample_available": True,
            "similar_complaint": False
        },
        "root_cause_analysis": {
            "probable_causes": [
                "包装工人手套交叉污染",
                "卷膜更换过程中接触内表面"
            ]
        }
    }
    
    # 生成创新解决方案
    print("\n正在生成创新解决方案...")
    innovative_solutions = generator.generate_innovative_solutions(sample_complaint_data)
    print("创新解决方案生成完成:")
    print(json.dumps(innovative_solutions, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()