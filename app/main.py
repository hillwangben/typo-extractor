"""
FastAPI RESTful service.
Supports two calling modes:
  1. POST /extract/base64   -> body: { image_base64: "..." }
  2. POST /extract/file     -> multipart/form-data upload image
  3. GET  /health           -> health check
"""

import io
import base64
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .schemas import (
    ExtractRequest, ExtractResponse, HealthResponse,
    BlockOut, TextLineOut, TextSpanOut, SummaryOut, FontSizeCalibration
)
from .extractor import LayoutExtractor


# ============ Lifecycle management ============

extractor: LayoutExtractor | None = None
paddle_available = False
easyocr_available = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    global extractor, paddle_available, easyocr_available
    extractor = LayoutExtractor(use_paddleocr=False, use_easyocr=True)
    try:
        extractor._init_easyocr()
        easyocr_available = extractor.easyocr_reader is not None
        print(f"[OK] EasyOCR {'available' if easyocr_available else 'NOT available, using pure CV mode'}")
    except Exception as e:
        print(f"[WARN] EasyOCR init failed: {e}")
        easyocr_available = False
    yield
    extractor = None


# ============ FastAPI App ============

app = FastAPI(
    title="Layout Feature Extraction API",
    description="Extract font size, font family, alignment, line height and other layout features from images.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============ API routes ============

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    return HealthResponse(
        status="ok",
        paddleocr_available=easyocr_available,
    )


@app.post("/extract/base64", response_model=ExtractResponse, tags=["Extract"])
async def extract_base64(body: ExtractRequest):
    """
    Extract layout features from a base64-encoded image.
    """
    if extractor is None:
        raise HTTPException(500, "Service not initialized")

    if body.dpi <= 0:
        raise HTTPException(400, "dpi must be greater than 0")

    temp_extractor = LayoutExtractor(use_paddleocr=False, use_easyocr=easyocr_available)
    if easyocr_available:
        temp_extractor.easyocr_reader = extractor.easyocr_reader
        temp_extractor._easyocr_initialized = True

    try:
        page = temp_extractor.extract(body.image_base64)
        page.estimated_dpi = body.dpi

        factor = 72 / body.dpi
        for block in page.blocks:
            for line in block.lines:
                for span in line.spans:
                    span.font_size_pt = round(span.font_size_px * factor, 2)

        result = page.to_dict()
        return ExtractResponse(
            page_index=result["page_index"],
            image_width=result["image_width"],
            image_height=result["image_height"],
            estimated_dpi=result["estimated_dpi"],
            font_size_calibration=FontSizeCalibration(**result["font_size_calibration"]),
            blocks=[BlockOut(**b) for b in result["blocks"]],
            summary=SummaryOut(**result["summary"]),
        )
    except ValueError as e:
        raise HTTPException(400, f"Image format error: {e}")
    except Exception as e:
        raise HTTPException(500, f"Extraction failed: {e}")


@app.post("/extract/file", response_model=ExtractResponse, tags=["Extract"])
async def extract_file(
    file: UploadFile = File(..., description="Upload image file: PNG/JPG/WEBP/BMP"),
    dpi: int = 72,
):
    """
    Upload an image file to extract layout features.
    """
    if extractor is None:
        raise HTTPException(500, "Service not initialized")

    allowed_types = {"image/png", "image/jpeg", "image/jpg", "image/webp", "image/bmp"}
    content_type = file.content_type or ""
    if content_type not in allowed_types and not file.filename:
        raise HTTPException(400, "Unsupported file type. Use PNG/JPG/WEBP/BMP.")

    try:
        contents = await file.read()
        b64 = base64.b64encode(contents).decode("utf-8")

        temp_extractor = LayoutExtractor(use_paddleocr=False, use_easyocr=easyocr_available)
        if easyocr_available:
            temp_extractor.easyocr_reader = extractor.easyocr_reader
            temp_extractor._easyocr_initialized = True

        page = temp_extractor.extract(contents)
        page.estimated_dpi = dpi

        factor = 72 / dpi
        for block in page.blocks:
            for line in block.lines:
                for span in line.spans:
                    span.font_size_pt = round(span.font_size_px * factor, 2)

        result = page.to_dict()
        return ExtractResponse(
            page_index=result["page_index"],
            image_width=result["image_width"],
            image_height=result["image_height"],
            estimated_dpi=result["estimated_dpi"],
            font_size_calibration=FontSizeCalibration(**result["font_size_calibration"]),
            blocks=[BlockOut(**b) for b in result["blocks"]],
            summary=SummaryOut(**result["summary"]),
        )
    except ValueError as e:
        raise HTTPException(400, f"Image format error: {e}")
    except Exception as e:
        raise HTTPException(500, f"Extraction failed: {e}")
