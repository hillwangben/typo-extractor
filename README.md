# 排版特征提取服务

从图像（截图、扫描件、设计稿）中提取文字的**字号、字体、对齐方式、行高**等排版特征，支持 RESTful API 调用。

## 技术栈

| 层级 | 技术 |
|---|---|
| API 框架 | FastAPI + Uvicorn |
| 图像处理 | OpenCV（连通域分析） |
| OCR 版面分析 | PaddleOCR（可选） |
| 前端 | 原生 HTML/CSS/JS（无框架） |

## 项目结构

```
typo-extractor/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI 应用 / 路由
│   ├── extractor.py     # 核心提取逻辑
│   ├── schemas.py       # Pydantic 数据模型
│   └── static/
│       └── index.html   # API 调试前端
├── requirements.txt
└── README.md
```

## 快速启动

```bash
# 1. 创建虚拟环境
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

# 2. 安装依赖（Linux/macOS）
pip install -r requirements.txt

# 如果是 Windows（paddlepaddle 对 Windows 支持更好，用 cpu 版）：
pip install paddlepaddle

# 3. 启动服务
uvicorn app.main:app --reload --port 8765
```

服务启动后访问：
- **API 文档**: http://localhost:8765/docs
- **调试前端**: http://localhost:8765/

## API 文档

### 健康检查

```
GET /health
```

**响应:**
```json
{
  "status": "ok",
  "paddleocr_available": true,
  "version": "1.0.0"
}
```

### 上传文件提取

```
POST /extract/file
Content-Type: multipart/form-data

file: <图片文件>
use_paddleocr: true   # 是否使用 PaddleOCR（默认 true）
dpi: 72               # 图像 DPI（默认 72）
```

### Base64 提取

```
POST /extract/base64
Content-Type: application/json

{
  "image_base64": "data:image/png;base64,iVBORw0KGgoAAAANS...",
  "use_paddleocr": true,
  "dpi": 72
}
```

**响应示例:**

```json
{
  "page_index": 0,
  "image_width": 1200,
  "image_height": 1600,
  "estimated_dpi": 72,
  "font_size_calibration": { "px_to_pt_factor": 1.0 },
  "blocks": [
    {
      "block_id": 0,
      "block_type": "title",
      "alignment": "center",
      "bbox": [100, 80, 1100, 160],
      "lines": [
        {
          "line_number": 0,
          "avg_height_px": 72.0,
          "y_position": 80,
          "alignment": "center",
          "x_range": [100, 1100],
          "spans": [
            {
              "text": "年度报告",
              "font_family": "unknown",
              "font_size_px": 72.0,
              "font_size_pt": 72.0,
              "font_weight": "bold",
              "font_style": "normal",
              "color_hex": "#000000",
              "bold": true,
              "italic": false,
              "alignment": "center",
              "x": 100, "y": 80, "width": 1000, "height": 80
            }
          ]
        }
      ]
    }
  ],
  "summary": {
    "total_blocks": 5,
    "total_lines": 18,
    "total_chars": 426,
    "estimated_font_sizes_px": [12.0, 16.0, 24.0, 48.0, 72.0],
    "estimated_font_sizes_pt": [12.0, 16.0, 24.0, 48.0, 72.0]
  }
}
```

## 提取的排版特征说明

| 字段 | 说明 |
|---|---|
| `font_size_px` | 字号（像素），基于连通域包围盒高度 |
| `font_size_pt` | 字号（磅值），由 px × (72/DPI) 换算 |
| `font_weight` | 字重：light / normal / bold（基于笔画密度估算） |
| `bold` / `italic` | 是否粗体/斜体 |
| `color_hex` | 文字颜色（仅区分黑白） |
| `alignment` | 对齐方式：left / center / right / justify |
| `block_type` | 区域类型：title / paragraph / table / figure |
| `avg_height_px` | 平均行高（像素） |

## 两种工作模式

- **PaddleOCR 模式**（默认）：精度高，支持版面分析和文字识别，首次运行会下载模型（约 150MB）
- **纯 OpenCV 模式**：无需额外依赖，速度快，但只输出字号/字重/对齐，不含文字内容

## 前端说明

`/static/index.html` 提供：
- 图片拖拽/上传预览
- 一键提取并查看 JSON 结果
- 统计摘要卡片（块数、行数、字号层级）
- 字号柱状图预览

## 常见问题

**Q: PaddleOCR 下载失败？**
PaddleOCR 模型首次启动时自动下载。如遇网络问题，可手动下载：
```python
from paddleocr import PaddleOCR
ocr = PaddleOCR(lang="ch", use_gpu=False)  # 自动触发下载
```

**Q: 如何处理中文文档？**
`PaddleOCR(lang="ch")` 默认支持中文简体。繁体请用 `lang="ch"` + `det_model_dir` 指向繁体模型。

**Q: 字号估算不准确？**
调整 `dpi` 参数。截图常用 72/96 DPI，打印稿扫描件用 300 DPI。
