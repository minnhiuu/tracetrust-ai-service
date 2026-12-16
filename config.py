import os
from pathlib import Path
from pydantic_settings import BaseSettings

BASE_DIR = Path(__file__).resolve().parent

class Settings(BaseSettings):
    # Server configuration
    APP_NAME: str = "TraceTrust AI Meat Inspection Service"
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = True

    # Model & Weights configuration
    MODEL_NAME: str = "tracetrust_meatnet_cbam"
    MODEL_VERSION: str = "tracetrust_ai_v2.0"
    WEIGHTS_DIR: Path = BASE_DIR / "weights"
    MODEL_WEIGHTS_PATH: Path = BASE_DIR / "weights" / "mobilenetv2_meat_best.pth"
    CLASSES_PATH: Path = BASE_DIR / "weights" / "classes.json"
    METRICS_PATH: Path = BASE_DIR / "weights" / "training_metrics.json"

    # Dataset configuration
    # Hỗ trợ 4 lớp chuẩn: 3 lớp chất lượng thịt (FRESH, HALF_FRESH, SPOILED) + 1 lớp lọc ảnh rác/môi trường (NOT_MEAT)
    DATASET_DIR: Path = BASE_DIR / "dataset"
    QUALITY_CLASSES: list[str] = ["FRESH", "HALF_FRESH", "SPOILED"]
    DEFAULT_CLASSES: list[str] = ["FRESH", "HALF_FRESH", "SPOILED", "NOT_MEAT"]

    # Image preprocessing
    IMAGE_SIZE: int = 224

    # Training defaults
    EPOCHS: int = 25
    BATCH_SIZE: int = 32
    LEARNING_RATE: float = 0.0003
    DEVICE: str = "cuda" if os.environ.get("FORCE_CPU", "0") != "1" else "cpu"

    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()
