"""
API 数据模型（使用 Pydantic）
"""
from pydantic import BaseModel, Field
from typing import List, Optional


class ExtractRequest(BaseModel):
    """基于 base64 图片的请求体"""
    image_base64: str = Field(..., description="图片的 base64 编码（可带 data:image/... 前缀）")
    use_paddleocr: bool = Field(default=True, description="是否启用 PaddleOCR（禁用则使用纯OpenCV，速度更快但精度低）")
    dpi: int = Field(default=72, description="图像 DPI，用于 px→pt 换算")


class ExtractFileRequest(BaseModel):
    """文件上传模式请求参数"""
    use_paddleocr: bool = Field(default=True)


class TextSpanOut(BaseModel):
    text: str
    font_family: str
    font_size_px: float
    font_size_pt: float
    font_weight: str
    font_style: str
    color_hex: str
    bold: bool
    italic: bool
    alignment: str
    x: int; y: int
    width: int; height: int


class TextLineOut(BaseModel):
    line_number: int
    avg_height_px: float
    y_position: int
    alignment: str
    x_range: List[int]
    spans: List[TextSpanOut]


class BlockOut(BaseModel):
    block_id: int
    block_type: str
    alignment: str
    bbox: List[int]  # [x0, y0, x1, y1]
    text: str = ""   # 该 bbox 区域内的汇总文字
    lines: List[TextLineOut]


class SummaryOut(BaseModel):
    total_blocks: int
    total_lines: int
    total_chars: int
    estimated_font_sizes_px: List[float]
    estimated_font_sizes_pt: List[float]


class FontSizeCalibration(BaseModel):
    px_to_pt_factor: float


class ExtractResponse(BaseModel):
    page_index: int
    image_width: int
    image_height: int
    estimated_dpi: int
    font_size_calibration: FontSizeCalibration
    blocks: List[BlockOut]
    summary: SummaryOut


class HealthResponse(BaseModel):
    status: str
    paddleocr_available: bool
    version: str = "1.0.0"
