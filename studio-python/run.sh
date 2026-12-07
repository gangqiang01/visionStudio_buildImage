#!/bin/bash
PATH_DIR="/opt/AI-demo"
WORK_DIR="${PATH_DIR}/EdgeMindStudio"

PYTHON_SCRIPT="$WORK_DIR/studio-python/run.py"  # 目标 Python 脚本

# 1. 检查 Python 版本
if ! command -v python3 &> /dev/null; then
    echo "Python3 未安装，请先安装 Python3。"
    exit 1
fi

# 2. 激活虚拟环境
source "$PATH_DIR/bin/activate"

# 3. 运行 Python 脚本
if [ -f "$PYTHON_SCRIPT" ]; then
    #echo "运行 Python 脚本：$PYTHON_SCRIPT"
    #which python
    python3 "$PYTHON_SCRIPT" 
else
    echo "错误：未找到 Python 脚本 $PYTHON_SCRIPT"
fi

