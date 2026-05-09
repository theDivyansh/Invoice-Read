from pydantic_settings import BaseSettings
from functools import lru_cache
import os


class Settings(BaseSettings):
    """Application settings"""
    
    # API settings
    APP_NAME: str = "Invoice OCR System"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    
    # Database settings
    DATABASE_URL: str = "sqlite:///./invoice_ocr.db"
    # For PostgreSQL use: postgresql://user:password@localhost:5432/invoice_ocr
    
    # File upload settings
    UPLOAD_DIR: str = "./uploads"
    ALLOWED_FILE_TYPES: list = ["pdf", "jpg", "jpeg", "png", "tiff", "bmp"]
    MAX_FILE_SIZE: int = 50 * 1024 * 1024  # 50MB
    
    # OCR settings
    OCR_ENGINE: str = "easyocr"  # easyocr or pytesseract
    OCR_LANGUAGES: list = ["en"]  # Languages to recognize
    OCR_CONFIDENCE_THRESHOLD: float = 0.5
    
    # Processing settings
    ENABLE_PREPROCESSING: bool = True
    PREPROCESS_DPI: int = 300
    
    # PDF settings
    PDF_MAX_PAGES: int = 100
    
    # AI/LLM settings
    ANTHROPIC_API_KEY: str = ""
    USE_AI_STRUCTURING: bool = True
    
    class Config:
        env_file = ".env"
        case_sensitive = True


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings"""
    return Settings()


settings = get_settings()
