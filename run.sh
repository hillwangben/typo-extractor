#!/usr/bin/env bash
# ============================================================
# 启动脚本 - Linux/macOS
# ============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 激活虚拟环境
if [ -d ".venv" ]; then
    source .venv/bin/activate
fi

# 设置环境变量
export PYTHONIOENCODING=utf-8

# 启动服务
echo "Starting typo-extractor on http://0.0.0.0:8765"
uvicorn app.main:app --host 0.0.0.0 --port 8765
