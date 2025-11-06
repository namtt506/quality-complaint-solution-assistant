# 项目结构说明

## 核心模块

### 1. 主要应用文件
- `chatbot_app.py` - 聊天机器人Web界面，提供用户交互入口
- `inference_deployment.py` - API服务部署，提供RESTful接口
- `webui.py` - 系统概览Web界面

### 2. 核心处理模块
- `data_preprocessing.py` - 数据预处理模块，负责解析投诉数据
- `gnn_module.py` - 图神经网络模块，处理图结构数据
- `transformer_module.py` - Transformer编码器模块，处理文本数据
- `reinforcement_learning.py` - 强化学习模块，优化解决方案推荐

### 3. 数据管理模块
- `knowledge_base.py` - 知识库管理模块，存储和检索历史数据
- `pdf_processor.py` - PDF处理模块，提取和分析PDF内容
- `enhanced_knowledge_graph.py` - 增强版知识图谱构建器

### 4. 功能增强模块
- `innovative_solution_generator.py` - 创新方案生成器
- `kg_based_solution_generator.py` - 基于知识图谱的解决方案生成器

### 5. 训练与优化模块
- `training_pipeline.py` - 训练流水线
- `integrated_training_with_kg.py` - 集成知识图谱的训练
- `export_training_data.py` - 训练数据导出工具
- `auto_train_scheduler.py` - 自动训练调度器

### 6. 演示与测试文件
- `simple_demo.py` - 简化演示
- `demo.py` - 完整演示
- `test_*.py` - 各种测试文件

## 数据文件

### 数据库文件
- `knowledge_base.db` - SQLite数据库，存储知识库文件信息

### 知识图谱文件
- `*.gexf` - 知识图谱文件（Graph Exchange XML Format）

### 训练数据
- `*.json` - 训练数据文件（CCIR和Alpaca格式）

## 配置文件
- `requirements.txt` - Python依赖列表
- `setup.py` - 项目安装配置
- `.gitignore` - Git忽略文件列表
- `README.md` - 项目说明文档
- `PROJECT_STRUCTURE.md` - 项目结构说明（本文档）

## 脚本文件
- `start.sh` - Linux/MacOS启动脚本
- `start.bat` - Windows启动脚本

## 目录结构
- `trained_models*/` - 训练好的模型目录
- `enhanced_models_with_kg/` - 增强模型目录
- `__pycache__/` - Python缓存目录

## 使用说明

### Web界面访问
1. 运行 `streamlit run chatbot_app.py` 启动聊天机器人界面
2. 运行 `streamlit run webui.py` 启动系统概览界面

### API服务
运行 `python inference_deployment.py` 启动API服务

### 模型训练
1. 运行 `python export_training_data.py` 导出训练数据
2. 运行 `python train_with_knowledge_base.py` 训练模型
3. 运行 `python auto_train_scheduler.py` 启动自动训练

### 知识图谱增强
1. 运行 `python enhanced_knowledge_graph.py` 构建增强知识图谱
2. 运行 `python integrated_training_with_kg.py` 进行集成训练