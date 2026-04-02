"""
Layout feature extraction core module.
Method 2: Image -> connected component analysis + PaddleOCR -> font size/style/alignment features.
"""

import cv2
import numpy as np
from dataclasses import dataclass, field, asdict
from typing import List, Optional
from PIL import Image
import io
import base64


# ============ 数据模型 ============

@dataclass
class TextSpan:
    """单个文本片段"""
    text: str
    font_family: str = "unknown"        # 字体族（OCR推断）
    font_size_px: float = 0.0           # 字号（像素）
    font_size_pt: float = 0.0          # 字号（磅值，假设72dpi）
    font_weight: str = "normal"        # 字重：light / normal / bold
    font_style: str = "normal"          # 样式：normal / italic
    color_hex: str = "#000000"          # 文字颜色
    bold: bool = False
    italic: bool = False
    alignment: str = "left"            # 对齐：left / center / right / justify
    x: int = 0; y: int = 0             # 左上角坐标
    width: int = 0; height: int = 0    # 包围盒尺寸

    def to_dict(self):
        return asdict(self)


@dataclass
class TextLine:
    """一行文本"""
    line_number: int
    spans: List[TextSpan] = field(default_factory=list)
    avg_height: float = 0.0            # 平均行高（像素）
    y_position: int = 0                 # 行基线 y 坐标
    alignment: str = "left"
    x0: int = 0; x1: int = 0            # 行左右边界

    def to_dict(self):
        return {
            "line_number": self.line_number,
            "avg_height_px": round(self.avg_height, 1),
            "y_position": self.y_position,
            "alignment": self.alignment,
            "x_range": [self.x0, self.x1],
            "spans": [s.to_dict() for s in self.spans]
        }


@dataclass
class Block:
    """文本块（段落）"""
    block_id: int
    block_type: str = "paragraph"       # paragraph / title / table / caption
    lines: List[TextLine] = field(default_factory=list)
    alignment: str = "left"
    x0: int = 0; y0: int = 0
    x1: int = 0; y1: int = 0

    def to_dict(self):
        # 汇总该 block 内所有文字
        block_text = " ".join(
            "".join(s.text for s in line.spans)
            for line in self.lines
        )
        return {
            "block_id": self.block_id,
            "block_type": self.block_type,
            "alignment": self.alignment,
            "bbox": [self.x0, self.y0, self.x1, self.y1],
            "text": block_text,
            "lines": [l.to_dict() for l in self.lines]
        }


@dataclass
class PageLayout:
    """整页版式分析结果"""
    page_index: int
    image_width: int
    image_height: int
    blocks: List[Block] = field(default_factory=list)
    estimated_dpi: int = 72             # 假设72dpi，可根据图像元数据调整

    def to_dict(self):
        return {
            "page_index": self.page_index,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "estimated_dpi": self.estimated_dpi,
            "font_size_calibration": {
                "px_to_pt_factor": round(72 / self.estimated_dpi, 3)
            },
            "blocks": [b.to_dict() for b in self.blocks],
            "summary": self._summary()
        }

    def _summary(self):
        all_heights = []
        all_texts = []
        for b in self.blocks:
            for l in b.lines:
                all_heights.append(l.avg_height)
                for s in l.spans:
                    all_texts.append(s.text)
        unique_heights = sorted(set([h for h in all_heights if h > 5]))
        return {
            "total_blocks": len(self.blocks),
            "total_lines": sum(len(b.lines) for b in self.blocks),
            "total_chars": sum(len(t) for t in all_texts),
            "estimated_font_sizes_px": [round(h, 1) for h in unique_heights[-10:]],
            "estimated_font_sizes_pt": [
                round(h * 72 / self.estimated_dpi, 1) for h in unique_heights[-10:]
            ],
        }


# ============ 核心提取器 ============

class LayoutExtractor:
    """
    图像排版特征提取器
    流程: 图像 → 二值化 → 连通域分行 → OCR版面分析 → 字号/字体/对齐特征
    """

    def __init__(self, use_paddleocr: bool = False, use_easyocr: bool = True):
        self.use_paddleocr = use_paddleocr
        self.use_easyocr = use_easyocr
        self.paddle_ocr = None
        self.easyocr_reader = None
        self._paddle_initialized = False
        self._easyocr_initialized = False

    def _init_paddle(self):
        if not self._paddle_initialized:
            try:
                from paddleocr import PaddleOCR
                self.paddle_ocr = PaddleOCR(lang="ch")
                self._paddle_initialized = True
            except Exception as e:
                print(f"[WARN] PaddleOCR init failed: {e}")
                self.use_paddleocr = False

    def _init_easyocr(self):
        if not self._easyocr_initialized:
            try:
                import easyocr
                self.easyocr_reader = easyocr.Reader(['ch_sim', 'en'], gpu=False, verbose=False)
                self._easyocr_initialized = True
                print("[OK] EasyOCR initialized")
            except Exception as e:
                print(f"[WARN] EasyOCR init failed: {e}")
                self.use_easyocr = False

    def extract(self, image_source) -> PageLayout:
        """
        主入口：支持 PIL.Image / numpy array / bytes / base64 str
        """
        # 统一转换为 numpy array (BGR)
        img = self._load_image(image_source)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape

        page = PageLayout(page_index=0, image_width=width, image_height=height)

        if self.use_easyocr:
            self._init_easyocr()

        if self.use_paddleocr:
            self._init_paddle()

        if self.use_easyocr and self.easyocr_reader:
            self._extract_with_easyocr(page, img, gray)
        elif self.paddle_ocr:
            self._extract_with_paddle(page, img, gray)
        else:
            self._extract_with_cv(page, img, gray)

        return page

    def _load_image(self, source):
        if isinstance(source, Image.Image):
            return cv2.cvtColor(np.array(source), cv2.COLOR_RGB2BGR)
        elif isinstance(source, np.ndarray):
            if source.shape[2] == 4:  # RGBA
                return cv2.cvtColor(source, cv2.COLOR_RGBA2BGR)
            return source
        elif isinstance(source, (bytes, io.BytesIO)):
            data = source if isinstance(source, bytes) else source.getvalue()
            img = Image.open(io.BytesIO(data))
            return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        elif isinstance(source, str):  # base64
            raw = source.strip()
            if "," in raw:
                raw = raw.split(",")[-1]
            # URL-safe base64 -> 标准 base64
            raw = raw.replace("-", "+").replace("_", "/")
            data = base64.b64decode(raw)
            img = Image.open(io.BytesIO(data))
            return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        raise ValueError("unsupported image format")

    def _extract_with_paddle(self, page: PageLayout, img, gray):
        """使用 PaddleOCR 进行版面分析 + 文字识别"""
        try:
            ocr_result = self.paddle_ocr.ocr(img)
            if not ocr_result or not ocr_result[0]:
                self._extract_with_cv(page, img, gray)
                return

            raw_result = ocr_result[0]

            block_id = 0
            for line_result in raw_result:
                if len(line_result) < 3:
                    continue

                box = line_result[0] if isinstance(line_result[0], list) else line_result[0]
                text_info = line_result[1] if len(line_result) > 1 else {}
                label = line_result[2] if len(line_result) > 2 else "text"

                if isinstance(text_info, tuple):
                    text = text_info[0]
                    confidence = text_info[1]
                else:
                    text = str(text_info)
                    confidence = 0.5

                # 解析坐标
                if isinstance(box, list) and len(box) >= 4:
                    xs = [p[0] for p in box]
                    ys = [p[1] for p in box]
                    x0, y0 = int(min(xs)), int(min(ys))
                    x1, y1 = int(max(xs)), int(max(ys))
                else:
                    x0, y0, x1, y1 = 0, 0, 100, 30

                h = y1 - y0
                w = x1 - x0
                font_size_px = h

                # 估算字重（基于笔画密度）
                roi = gray[y0:y1, x0:x1] if y1 > y0 and x1 > x0 else gray
                weight = self._estimate_weight(roi, h)

                # 估算对齐
                alignment = self._estimate_alignment(x0, x1, w, page.image_width)

                # 标签映射
                label_map = {
                    "title": "title", "heading": "title", "header": "title",
                    "text": "paragraph", "paragraph": "paragraph", "body": "paragraph",
                    "table": "table", "figure": "figure", "caption": "caption"
                }
                block_type = label_map.get(str(label).lower(), "paragraph")

                span = TextSpan(
                    text=text[:200],
                    font_size_px=font_size_px,
                    font_size_pt=font_size_px * 72 / page.estimated_dpi,
                    font_weight=weight,
                    color_hex=self._estimate_color(gray, y0, y1, x0, x1),
                    bold=weight in ("bold", "medium", "semibold", "600", "700"),
                    alignment=alignment,
                    x=x0, y=y0, width=w, height=h,
                    font_style="italic" if "italic" in str(label).lower() else "normal"
                )

                line = TextLine(
                    line_number=block_id,
                    spans=[span],
                    avg_height=font_size_px,
                    y_position=y0,
                    alignment=alignment,
                    x0=x0, x1=x1
                )

                block = Block(
                    block_id=block_id,
                    block_type=block_type,
                    lines=[line],
                    alignment=alignment,
                    x0=x0, y0=y0, x1=x1, y1=y1
                )
                page.blocks.append(block)
                block_id += 1

            # 按 y 坐标排序所有块
            page.blocks.sort(key=lambda b: b.y0)

        except Exception as e:
            print(f"[WARN] PaddleOCR error, falling back to CV: {e}")
            self._extract_with_cv(page, img, gray)

    def _extract_with_easyocr(self, page: PageLayout, img, gray):
        """使用 EasyOCR 进行版面分析 + 文字识别"""
        try:
            # EasyOCR 需要 RGB 图像
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ocr_result = self.easyocr_reader.readtext(rgb)

            if not ocr_result:
                self._extract_with_cv(page, img, gray)
                return

            block_id = 0
            for item in ocr_result:
                if len(item) < 3:
                    continue

                box = item[0]
                text = item[1] if len(item) > 1 else ""
                confidence = item[2] if len(item) > 2 else 0.5

                # 解析边界框
                if isinstance(box, list) and len(box) >= 4:
                    xs = [p[0] for p in box]
                    ys = [p[1] for p in box]
                    x0, y0 = int(min(xs)), int(min(ys))
                    x1, y1 = int(max(xs)), int(max(ys))
                else:
                    x0, y0, x1, y1 = 0, 0, 100, 30

                h = y1 - y0
                w = x1 - x0
                font_size_px = h

                if font_size_px < 3 or w < 3:
                    continue

                # 估算字重
                roi = gray[y0:y1, x0:x1] if y1 > y0 and x1 > x0 else gray
                weight = self._estimate_weight(roi, h)

                # 估算对齐
                alignment = self._estimate_alignment(x0, x1, w, page.image_width)

                # 估算颜色
                color = self._estimate_color(gray, y0, y1, x0, x1)

                # 估算字体家族
                font_family = self._estimate_font_family(roi, h)

                span = TextSpan(
                    text=text[:200] if text else "",
                    font_family=font_family,
                    font_size_px=font_size_px,
                    font_size_pt=font_size_px * 72 / page.estimated_dpi,
                    font_weight=weight,
                    color_hex=color,
                    bold=weight in ("bold", "medium", "semibold", "600", "700"),
                    alignment=alignment,
                    x=x0, y=y0, width=w, height=h
                )

                line = TextLine(
                    line_number=block_id,
                    spans=[span],
                    avg_height=font_size_px,
                    y_position=y0,
                    alignment=alignment,
                    x0=x0, x1=x1
                )

                block = Block(
                    block_id=block_id,
                    block_type="paragraph",
                    lines=[line],
                    alignment=alignment,
                    x0=x0, y0=y0, x1=x1, y1=y1
                )
                page.blocks.append(block)
                block_id += 1

            page.blocks.sort(key=lambda b: b.y0)
            print(f"[OK] EasyOCR extracted {len(page.blocks)} blocks")

        except Exception as e:
            print(f"[WARN] EasyOCR error, falling back to CV: {e}")
            self._extract_with_cv(page, img, gray)

    def _extract_with_cv(self, page: PageLayout, img, gray):
        """使用纯 OpenCV 连通域分析提取排版结构"""
        # 自适应二值化
        binary = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            blockSize=15, C=4
        )

        # 形态学处理：合并相邻字符为连通域
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
        dilated = cv2.dilate(binary, kernel, iterations=2)
        eroded = cv2.erode(dilated, kernel, iterations=1)

        # 轮廓查找
        contours, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = [cv2.boundingRect(c) for c in contours]
        boxes = [(x, y, w, h) for x, y, w, h in boxes if w * h > 15 and h > 3]

        if not boxes:
            return

        # 分行：按 y 坐标排序后聚类
        boxes.sort(key=lambda b: b[1])
        lines_raw = self._cluster_by_y(boxes, threshold=8)

        block_id = 0
        for line_boxes in lines_raw:
            line_boxes.sort(key=lambda b: b[0])  # 按 x 排序
            spans = []
            y_min = min(b[1] for b in line_boxes)
            y_max = max(b[1] + b[3] for b in line_boxes)
            x_min = min(b[0] for b in line_boxes)
            x_max = max(b[0] + b[2] for b in line_boxes)
            avg_h = np.mean([b[3] for b in line_boxes])

            # 估算字重
            for x, y, w, h in line_boxes:
                roi = gray[y:y+h, x:x+w] if h > 0 and w > 0 else gray
                weight = self._estimate_weight(roi, h)
                color = self._estimate_color(gray, y, y+h, x, x+w)
                font_family = self._estimate_font_family(roi, h)

                span = TextSpan(
                    text="",
                    font_family=font_family,
                    font_size_px=h,
                    font_size_pt=h * 72 / page.estimated_dpi,
                    font_weight=weight,
                    color_hex=color,
                    bold=weight in ("bold", "medium", "semibold", "600", "700"),
                    alignment="left",
                    x=x, y=y, width=w, height=h
                )
                spans.append(span)

            line = TextLine(
                line_number=block_id,
                spans=spans,
                avg_height=round(avg_h, 1),
                y_position=y_min,
                x0=x_min, x1=x_max
            )

            block = Block(
                block_id=block_id,
                block_type="paragraph",
                lines=[line],
                alignment="left",
                x0=x_min, y0=y_min, x1=x_max, y1=y_max
            )
            page.blocks.append(block)
            block_id += 1

        page.blocks.sort(key=lambda b: b.y0)

    def _cluster_by_y(self, boxes, threshold=8):
        """将包围盒按 y 坐标聚类为行"""
        if not boxes:
            return []
        lines = []
        current = [boxes[0]]
        for box in boxes[1:]:
            if abs(box[1] - current[-1][1]) < threshold:
                current.append(box)
            else:
                lines.append(current)
                current = [box]
        lines.append(current)
        return lines

    def _estimate_weight(self, roi: np.ndarray, height: int) -> str:
        """根据笔画密度估算字重"""
        if roi.size == 0 or height <= 0:
            return "normal"
        try:
            # 二值化后计算前景像素占比
            _, binary_roi = cv2.threshold(roi, 128, 255, cv2.THRESH_BINARY)
            fill_ratio = binary_roi.sum() / (255 * roi.size)
            # fill_ratio 高 → 字体粗；低 → 字体细
            if fill_ratio > 0.45:
                return "bold"
            elif fill_ratio < 0.25:
                return "light"
            return "normal"
        except Exception:
            return "normal"

    def _estimate_color(self, gray: np.ndarray, y0, y1, x0, x1) -> str:
        """估算文字颜色"""
        try:
            y0, y1 = max(0, y0), min(gray.shape[0], y1)
            x0, x1 = max(0, x0), min(gray.shape[1], x1)
            if y1 <= y0 or x1 <= x0:
                return "#000000"
            roi = gray[y0:y1, x0:x1]
            if roi.size == 0:
                return "#000000"
            mean_val = np.mean(roi)
            # 暗文字在亮背景上
            if mean_val > 127:
                return "#000000"
            return "#FFFFFF"
        except Exception:
            return "#000000"

    def _estimate_alignment(self, x0, x1, w, page_width, margin=20) -> str:
        """估算对齐方式"""
        left_margin = x0
        right_space = page_width - x1

        if left_margin < margin and right_space < margin:
            return "justify"
        elif left_margin < margin:
            return "left"
        elif right_space < margin:
            return "right"
        else:
            # 居中判断
            center = (x0 + x1) / 2
            if abs(center - page_width / 2) < page_width * 0.1:
                return "center"
            return "left"

    def _estimate_font_family(self, roi: np.ndarray, h: int) -> str:
        """
        基于笔画特征估算中文字体家族
        - 宋体: 有衬线（笔画末端有装饰/钩）
        - 黑体: 无衬线、笔画粗细均匀、方正
        - 楷体: 笔画圆润、类手写
        """
        if roi.size == 0 or h <= 0:
            return "unknown"

        try:
            # 二值化
            _, binary = cv2.threshold(roi, 127, 255, cv2.THRESH_BINARY)
            binary = binary.astype(np.uint8)

            # 找轮廓检测衬线特征
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if len(contours) == 0:
                return "黑体"  # 无轮廓=纯色块=可能是黑体

            # 分析笔画宽度变化
            stroke_widths = []
            for c in contours:
                x, y, w, h = cv2.boundingRect(c)
                if w > 0 and h > 0:
                    # 计算轮廓面积与包围盒面积比（紧凑度）
                    area = cv2.contourArea(c)
                    rect_area = w * h
                    if rect_area > 0:
                        compactness = area / rect_area
                        stroke_widths.append(compactness)

            # 检测笔画末端（衬线特征）
            # 使用角点检测
            corners = cv2.goodFeaturesToTrack(binary, maxCorners=50, qualityLevel=0.01, minDistance=5)
            corner_count = len(corners) if corners is not None else 0

            # 分析笔画方向的一致性（楷体更圆润，方向多样）
            # 计算笔画宽度的标准差
            if len(stroke_widths) > 1:
                width_std = np.std(stroke_widths)
                width_mean = np.mean(stroke_widths)
                width_cv = width_std / width_mean if width_mean > 0 else 0  # 变异系数
            else:
                width_cv = 0

            # 轮廓复杂度
            total_compactness = np.mean(stroke_widths) if stroke_widths else 0

            # 启发式判断
            # 1. 角点多=衬线多=宋体可能性大
            # 2. 笔画宽度变化大=楷体（手写感）
            # 3. 轮廓紧凑=黑体（方正均匀）

            if corner_count > 8 and total_compactness < 0.5:
                return "宋体"  # 多角点+低紧凑度 = 有衬线装饰
            elif width_cv > 0.3:
                return "楷体"  # 宽度变化大 = 手写风格
            elif total_compactness > 0.6 or corner_count < 4:
                return "黑体"  # 高紧凑度或很少角点 = 均匀无衬线
            else:
                return "黑体"  # 默认黑体

        except Exception:
            return "unknown"
