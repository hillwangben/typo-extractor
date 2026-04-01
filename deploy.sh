#!/usr/bin/env bash
# ============================================================
# 一键部署脚本 - Linux/macOS
# ============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== typo-extractor 一键部署 ==="
echo "工作目录: $SCRIPT_DIR"

# 1. 检查 Python 版本
if ! command -v python3 &> /dev/null; then
    echo "ERROR: python3 not found. Please install Python 3.10+"
    exit 1
fi
PYTHON_VERSION=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
echo "Python version: $PYTHON_VERSION"

# 2. 检查 pip
if ! command -v pip3 &> /dev/null; then
    echo "ERROR: pip3 not found"
    exit 1
fi

# 3. 创建虚拟环境
VENV_DIR=".venv"
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment..."
    python3 -m venv "$VENV_DIR"
fi

# 4. 激活虚拟环境
echo "Activating virtual environment..."
source "$VENV_DIR/bin/activate"

# 5. 升级 pip
echo "Upgrading pip..."
pip install --upgrade pip

# 6. 安装依赖
echo "Installing dependencies..."
pip install -r requirements.txt

echo ""
echo "=== 部署完成 ==="
echo "运行服务: ./run.sh"
