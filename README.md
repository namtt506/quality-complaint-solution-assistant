# 质量管理领域客户投诉解决方案助手

## 项目概述

本项目是一个融合GNN、Transformer和强化学习技术的智能客户投诉解决方案助手。系统能够处理客户投诉文本，结合历史知识图谱，输出个性化的解决方案建议。

### 核心功能
- **智能投诉处理**：基于深度学习模型分析客户投诉内容
- **知识图谱构建**：从历史投诉数据构建产品、根本原因和解决方案的关系图谱
- **创新方案生成**：利用大语言模型生成创新性的解决方案
- **知识库管理**：完整的文件上传、检索和管理功能
- **可视化分析**：知识图谱可视化，帮助管理者理解数据关系

## 技术架构

### 核心组件
1. **数据预处理模块** - 解析和清洗客户投诉数据
2. **知识图谱构建** - 基于投诉数据构建实体关系图
3. **图神经网络(GNN)** - 捕捉实体间的复杂关系
4. **Transformer编码器** - 理解投诉文本的语义
5. **强化学习模块** - 基于历史数据和奖励机制优化解决方案推荐
6. **推理部署模块** - 提供API接口供实际应用调用

### 技术栈
- **深度学习框架**：PyTorch, PyTorch Geometric
- **自然语言处理**：Transformers (Hugging Face), BERT
- **图处理**：NetworkX
- **Web框架**：Streamlit, Flask
- **数据存储**：SQLite

## 系统特性

### 多模态交互
- 支持PDF文件上传和内容提取
- 聊天机器人模式与用户自然对话
- 文件处理模式进行深度分析

### 知识库管理
- 支持单文件和多文件批量上传
- 基于内容的精确搜索功能
- 标签管理和文件分类

### 智能分析
- 基于知识图谱的解决方案推荐
- 创新性方案自动生成
- 根本原因分析和预防措施建议

### 可视化功能
- 知识图谱可视化展示
- 节点类型和关系分布分析
- 多视角图谱浏览

## 安装与运行

### 环境要求
- Python 3.8+
- pip包管理器

### 安装依赖
```bash
pip install torch==1.13.1+cpu torchvision==0.14.1+cpu torchaudio==0.13.1 --extra-index-url https://download.pytorch.org/whl/cpu
pip install torch-geometric torch-scatter torch-sparse
pip install transformers scikit-learn flask flask-cors
pip install jieba networkx streamlit matplotlib
pip install PyPDF2 openai
```

### 运行应用
```bash
# 启动聊天机器人Web界面
streamlit run chatbot_app.py

# 启动API服务
python inference_deployment.py

# 运行演示
python simple_demo.py
python demo.py
```

## 使用指南

### 聊天机器人模式
1. 访问Web界面
2. 选择"💬 聊天机器人"模式
3. 与DeepSeek AI助手对话获取即时帮助
4. 上传PDF文件进行深度分析

### 文件处理模式
1. 访问Web界面
2. 选择"📄 文件处理"模式
3. 上传客户投诉PDF文件
4. 系统使用垂直深度学习模型生成解决方案

### 知识库管理
1. 访问Web界面
2. 选择"📚 知识库管理"模式
3. 上传历史投诉文件
4. 搜索和管理知识库内容
5. 查看知识图谱可视化

## 训练与优化

### 模型训练
```bash
# 导出训练数据
python export_training_data.py

# 使用知识库数据训练模型
python train_with_knowledge_base.py

# 自动训练监控
python auto_train_scheduler.py
```

### 知识图谱增强
```bash
# 构建增强版知识图谱
python enhanced_knowledge_graph.py

# 集成知识图谱的训练
python integrated_training_with_kg.py
```

## 项目结构
```
├── chatbot_app.py              # 聊天机器人Web界面
├── inference_deployment.py     # API服务部署
├── data_preprocessing.py       # 数据预处理模块
├── gnn_module.py              # 图神经网络模块
├── transformer_module.py       # Transformer编码器模块
├── reinforcement_learning.py   # 强化学习模块
├── knowledge_base.py           # 知识库管理模块
├── pdf_processor.py            # PDF处理模块
├── enhanced_knowledge_graph.py # 增强版知识图谱构建器
├── innovative_solution_generator.py # 创新方案生成器
├── training_pipeline.py        # 训练流水线
├── demo.py                     # 完整演示
├── simple_demo.py              # 简化演示
├── knowledge_base.db           # 知识库SQLite数据库
└── README.md                   # 项目说明文档
```

## 贡献与支持

欢迎提交Issue和Pull Request来改进本项目。如果您有任何问题或建议，请联系项目维护者。