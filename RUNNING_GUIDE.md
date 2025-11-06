# 项目运行指南

## 项目概述

本项目是一个融合GNN、Transformer和强化学习的垂直领域大模型，专门用于处理质量管理领域的客户投诉并推荐解决方案。

## 环境依赖

项目需要以下Python库：
- torch (2.8.0+cpu)
- torch-geometric (2.7.0)
- transformers (4.57.1)
- flask (3.1.1)
- flask-cors (6.0.1)
- networkx (3.x)
- jieba (0.42.1)
- scikit-learn (1.x)
- numpy (1.x)
- pandas (2.x)
- streamlit (1.x)
- PyPDF2 (3.x)
- openai (0.28.0)

## 安装依赖

```bash
pip install torch torchvision torchaudio
pip install torch-geometric torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.8.0+cpu.html
pip install transformers
pip install scikit-learn
pip install flask flask-cors
pip install jieba
pip install networkx
pip install streamlit
pip install PyPDF2
pip install openai==0.28.0
```

## 运行项目

### 1. 运行演示

#### 简化版演示
```bash
python simple_demo.py
```

#### 完整版演示
```bash
python demo.py
```

### 2. 启动API服务

```bash
python inference_deployment.py
```

API服务将启动在 `http://127.0.0.1:5000`

### 3. 启动Web界面

#### 原始Web界面
```bash
streamlit run webui.py
```

#### 智能聊天机器人界面（新增）
```bash
streamlit run chatbot_app.py
```

Web界面将启动在 `http://localhost:8501` 或其他可用端口

### 4. API接口说明

#### 健康检查
```
GET /health
```

#### 处理单个投诉
```
POST /process_complaint
Content-Type: application/json

{
  "report_id": "投诉报告编号",
  "product_and_customer_info": {
    "product_name": "产品名称",
    "complaint_type": "投诉类型"
  },
  "problem_description": {
    "event_description": "问题描述"
  }
}
```

#### 批量处理投诉
```
POST /batch_process
Content-Type: application/json

{
  "complaints": [
    {
      "report_id": "投诉报告编号1",
      "product_and_customer_info": {
        "product_name": "产品名称1",
        "complaint_type": "投诉类型1"
      },
      "problem_description": {
        "event_description": "问题描述1"
      }
    },
    {
      "report_id": "投诉报告编号2",
      "product_and_customer_info": {
        "product_name": "产品名称2",
        "complaint_type": "投诉类型2"
      },
      "problem_description": {
        "event_description": "问题描述2"
      }
    }
  ]
}
```

## 测试API

可以运行测试脚本验证API功能：
```bash
python test_api.py
```

## 知识库管理

### 功能概述
项目新增了知识库管理系统，支持：
1. 客户投诉文件的上传和存储
2. 文件内容的自动提取和解析
3. 基于关键词和标签的文件检索
4. 为聊天机器人提供上下文信息
5. 导出训练数据用于模型训练

### 使用知识库
1. 通过聊天机器人界面的"📚 知识库管理"选项卡访问
2. 上传PDF文件到知识库
3. 使用搜索功能查找历史投诉记录
4. 运行 `python export_training_data.py` 导出训练数据

## 模型训练

### 使用现有数据训练
```bash
python training_pipeline.py
```

### 使用知识库数据训练
项目现在支持使用知识库中的历史投诉数据来训练垂直深度学习大模型：

1. **确保知识库中有解析后的数据**
   - 通过聊天机器人处理客户投诉文件
   - 系统会自动将解析后的数据保存到知识库

2. **导出训练数据**
   ```bash
   python export_training_data.py
   ```
   这将生成两种格式的训练数据：
   - `ccir_training_data.json`: CCIR格式，用于GNN和知识图谱训练
   - `alpaca_training_data.json`: Alpaca格式，用于Transformer训练

3. **使用知识库数据训练模型**
   ```bash
   python train_with_knowledge_base.py
   ```
   这将：
   - 自动导出知识库中的数据为训练格式
   - 初始化训练流水线
   - 训练垂直深度学习大模型
   - 保存训练好的模型到 `trained_models_kb` 目录

### 自动训练（新增）
系统支持自动监控知识库并当新增文件时自动进行模型训练：

1. **启动自动训练监控**
   ```bash
   python auto_train_scheduler.py
   ```
   这将启动一个后台服务，定期检查知识库中的数据变化。

2. **工作机制**
   - 每隔一段时间（默认5分钟）检查知识库中的训练数据数量
   - 当检测到新的解析数据时，自动启动模型训练
   - 训练完成后保存模型到带时间戳的目录

3. **配置自动训练**
   可以通过修改 [auto_train_scheduler.py](file://c:\Users\AMD-DeepSeek\Desktop\knowledge%20graph-Tansformer_Vertical%20LLM\auto_train_scheduler.py) 文件中的参数来调整：
   - `check_interval`: 检查间隔（秒）
   - `min_training_samples`: 最小训练样本数

### 知识图谱增强训练（新增）
系统支持将知识库数据知识图谱化以提升垂直深度学习模型的理解能力：

1. **构建增强版知识图谱**
   ```bash
   python enhanced_knowledge_graph.py
   ```
   这将从知识库数据构建更丰富的知识图谱，包含：
   - 产品-根本原因关系
   - 产品-解决方案关系
   - 根本原因-解决方案关系
   - 时间序列关系
   - 解决方案模式关系

2. **集成知识图谱的训练**
   ```bash
   python integrated_training_with_kg.py
   ```
   这将：
   - 构建增强版知识图谱
   - 初始化知识图谱增强模型
   - 使用知识图谱信息进行模型训练
   - 保存增强模型到 `enhanced_models_with_kg` 目录

3. **知识图谱优势**
   - 提升模型对投诉关系的理解能力
   - 通过结构化知识增强推理能力
   - 提高解决方案的相关性和准确性

## 项目结构说明

- `simple_demo.py`: 简化版演示脚本
- `demo.py`: 完整版演示脚本
- `inference_deployment.py`: 推理部署模块，包含API服务
- `training_pipeline.py`: 训练流水线
- `data_preprocessing.py`: 数据预处理模块
- `gnn_module.py`: 图神经网络模块
- `transformer_module.py`: Transformer模块
- `reinforcement_learning.py`: 强化学习模块
- `webui.py`: 原始Web界面
- `chatbot_app.py`: 智能聊天机器人界面（新增）
- `knowledge_base.py`: 知识库管理模块（新增）
- `pdf_processor.py`: PDF处理模块
- `export_training_data.py`: 训练数据导出工具（新增）
- `train_with_knowledge_base.py`: 使用知识库数据训练模型（新增）
- `auto_train_scheduler.py`: 自动训练调度器（新增）
- `enhanced_knowledge_graph.py`: 增强版知识图谱构建器（新增）
- `enhanced_gnn.py`: 增强版GNN模型（新增）
- `integrated_training_with_kg.py`: 集成知识图谱的训练流水线（新增）
- `test_api.py`: API测试脚本

## 注意事项

1. 首次运行时，Transformer模块可能需要下载预训练模型
2. API服务默认运行在调试模式，生产环境请使用专业WSGI服务器
3. 项目使用简化的数据和模型进行演示，实际应用需要真实数据训练
4. 知识库使用SQLite数据库存储文件信息，默认存储在 `knowledge_base.db` 文件中