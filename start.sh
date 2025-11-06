#!/bin/bash

# 启动脚本 for Linux/MacOS

echo "正在启动质量管理领域客户投诉解决方案助手..."

# 检查是否已安装依赖
if ! command -v python3 &> /dev/null
then
    echo "未找到Python3，请先安装Python3"
    exit 1
fi

# 创建虚拟环境（如果不存在）
if [ ! -d "venv" ]; then
    echo "创建虚拟环境..."
    python3 -m venv venv
fi

# 激活虚拟环境
source venv/bin/activate

# 安装依赖
echo "安装项目依赖..."
pip install -r requirements.txt

# 启动Web界面
echo "启动Web界面..."
streamlit run chatbot_app.py