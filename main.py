"""
TraceTrust AI - FastAPI Inference Server (v2.0)
Dịch vụ REST API nhận ảnh qua multipart/form-data, thẩm định ảnh thịt vs môi trường (NOT_MEAT),
và đánh giá 3 mức chất lượng (FRESH, HALF_FRESH, SPOILED) chuẩn hiển thị Mobile App.
"""
import logging
from typing import Dict, Any, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from config import settings
from inference import predictor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("fastapi_main")

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.MODEL_VERSION,
    description="Microservice AI nhận diện và đánh giá chất lượng thịt phục vụ TraceTrust Food Traceability",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_FILE_SIZE = 15 * 1024 * 1024  # 15 MB


class VisualIndicators(BaseModel):
    image_quality: str
    color_status: str
    texture_status: str
    meat_coverage_pct: float
    cielab_redness_a: float


class PredictionResponse(BaseModel):
    success: bool
    label: str
    confidence: float
    model_version: str
    is_acceptable: bool
    is_meat: bool
    quality_grade: str
    freshness_score: float
    status_color: str
    summary_title: str
    tissue_condition: str
    safety_recommendation: str
    storage_advice: str
    visual_indicators: VisualIndicators
    all_scores: Dict[str, float]
    inference_time_ms: float
    weights_mode: str


class HealthResponse(BaseModel):
    status: str
    app_name: str
    model_version: str
    arch_version: str
    device: str
    classes: list[str]
    weights_loaded: bool


@app.get("/", tags=["General"])
async def root():
    return {
        "service": settings.APP_NAME,
        "version": settings.MODEL_VERSION,
        "arch_version": predictor.arch_version,
        "docs_url": "/docs",
        "health_url": "/health",
        "predict_url": "/predict",
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
@app.get("/api/v1/health", response_model=HealthResponse, include_in_schema=False)
async def health_check():
    return HealthResponse(
        status="UP",
        app_name=settings.APP_NAME,
        model_version=settings.MODEL_VERSION,
        arch_version=predictor.arch_version,
        device=str(predictor.device),
        classes=predictor.classes,
        weights_loaded=predictor.is_custom_weights_loaded,
    )


@app.post("/reload-weights", tags=["General"])
async def reload_weights():
    """Nạp lại trọng số mới nhất từ đĩa sau khi chạy xong train.py mà không cần tắt server."""
    predictor.load_model()
    return {
        "success": True,
        "message": "Đã nạp lại trọng số mô hình TraceTrust AI thành công.",
        "arch_version": predictor.arch_version,
        "classes": predictor.classes,
        "weights_loaded": predictor.is_custom_weights_loaded,
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Phân tích và đánh giá chất lượng ảnh thịt",
    tags=["Meat Quality Inspection"],
)
@app.post(
    "/api/v1/predict",
    response_model=PredictionResponse,
    include_in_schema=False,
)
async def predict_meat(file: UploadFile = File(...)):
    """
    Nhận file ảnh qua multipart/form-data.
    Trả về kết quả kiểm định thịt (FRESH, HALF_FRESH, SPOILED hoặc NOT_MEAT) kèm chỉ số hiển thị cho Mobile App.
    """
    if not file:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File ảnh không được để trống.",
        )

    filename = file.filename or ""
    ext = filename.split(".")[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXTENSIONS and file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Định dạng file không được hỗ trợ ({filename}). Chỉ chấp nhận JPG, JPEG, PNG, WEBP.",
        )

    try:
        content = await file.read()
    except Exception as e:
        logger.error(f"Error reading uploaded file: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Không thể đọc nội dung file tải lên.",
        )

    if len(content) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File ảnh rỗng (0 bytes).",
        )

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Dung lượng ảnh vượt quá giới hạn cho phép ({MAX_FILE_SIZE / (1024 * 1024)}MB).",
        )

    try:
        result = predictor.predict(content)
        return JSONResponse(status_code=status.HTTP_200_OK, content=result)
    except Exception as e:
        logger.error(f"Prediction failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Lỗi phân tích ảnh trong mô hình AI: {str(e)}",
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=settings.HOST, port=settings.PORT, reload=settings.DEBUG)
