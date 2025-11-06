@echo off
title 质量管理领域客户投诉解决方案助手

echo 正在启动质量管理领域客户投诉解决方案助手...

REM 检查是否已安装Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo 未找到Python，请先安装Python
    pause
    exit /b 1
)

REM 创建虚拟环境（如果不存在）
if not exist "venv" (
    echo 创建虚拟环境...
    python -m venv venv
)

REM 激活虚拟环境
call venv\Scripts\activate

REM 安装依赖
echo 安装项目依赖...
pip install -r requirements.txt

REM 启动Web界面
echo 启动Web界面...
streamlit run chatbot_app.py

pause