from pydantic_settings import BaseSettings
from typing import Optional
from functools import lru_cache


class Settings(BaseSettings):
    PROJECT_NAME: str = "灵动智碳 - 动态节能建筑系统"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"
    
    DATABASE_URL: str = "sqlite+aiosqlite:///./smart_carbon.db"
    
    REDIS_URL: str = "redis://localhost:6379/0"
    
    SECRET_KEY: str = "your-secret-key-change-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    
    SENSOR_UPDATE_INTERVAL: float = 0.1  # 100ms = 毫秒级响应
    PREDICTION_INTERVAL: float = 5.0  # 5秒预测一次
    
    ROOM_WIDTH: float = 10.0
    ROOM_HEIGHT: float = 8.0
    
    COMFORT_TEMP_MIN: float = 22.0
    COMFORT_TEMP_MAX: float = 26.0
    COMFORT_HUMIDITY_MIN: float = 40.0
    COMFORT_HUMIDITY_MAX: float = 60.0
    
    LIGHTING_OPTIMIZATION_THRESHOLD: float = 0.3  # 30% 光照度时启动
    OCCUPANCY_DETECTION_CONFIDENCE: float = 0.7
    
    class Config:
        case_sensitive = True
        env_file = ".env"


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
