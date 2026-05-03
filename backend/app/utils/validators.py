from typing import Dict, Any, List, Optional
from datetime import datetime
from pydantic import BaseModel, Field, validator
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class HVACMode(str, Enum):
    COOLING = "cooling"
    HEATING = "heating"
    AUTO = "auto"
    IDLE = "idle"
    MAINTAIN = "maintain"


class ControlOverrideRequest(BaseModel):
    lighting_level: Optional[float] = Field(
        None, ge=0.0, le=1.0,
        description="Lighting level from 0.0 (off) to 1.0 (full brightness)"
    )
    lighting_status: Optional[bool] = Field(
        None,
        description="Whether lighting is on or off"
    )
    temperature_target: Optional[float] = Field(
        None, ge=16.0, le=32.0,
        description="Target temperature in Celsius (16-32)"
    )
    hvac_mode: Optional[HVACMode] = Field(
        None,
        description="HVAC operating mode"
    )
    hvac_status: Optional[bool] = Field(
        None,
        description="Whether HVAC is active"
    )
    ventilation_level: Optional[float] = Field(
        None, ge=0.0, le=1.0,
        description="Ventilation level from 0.0 to 1.0"
    )
    ventilation_status: Optional[bool] = Field(
        None,
        description="Whether ventilation is active"
    )

    class Config:
        schema_extra = {
            "example": {
                "lighting_level": 0.7,
                "lighting_status": True,
                "temperature_target": 24.0,
                "hvac_mode": "auto",
                "hvac_status": True,
                "ventilation_level": 0.5,
                "ventilation_status": True
            }
        }

    @validator('temperature_target')
    def validate_temperature(cls, v):
        if v is not None:
            if v < 16.0 or v > 32.0:
                raise ValueError("Temperature must be between 16°C and 32°C")
        return v

    @validator('lighting_level', 'ventilation_level')
    def validate_level(cls, v):
        if v is not None:
            if v < 0.0 or v > 1.0:
                raise ValueError("Level must be between 0.0 and 1.0")
        return v


class SimulationRequest(BaseModel):
    people_count: int = Field(
        default=0, ge=0, le=20,
        description="Number of people to simulate (0-20)"
    )
    activity_level: float = Field(
        default=0.0, ge=0.0, le=1.0,
        description="Activity intensity from 0.0 (quiet) to 1.0 (very active)"
    )

    class Config:
        schema_extra = {
            "example": {
                "people_count": 5,
                "activity_level": 0.6
            }
        }

    @validator('people_count')
    def validate_people_count(cls, v):
        if v < 0 or v > 20:
            raise ValueError("People count must be between 0 and 20")
        return v

    @validator('activity_level')
    def validate_activity_level(cls, v):
        if v < 0.0 or v > 1.0:
            raise ValueError("Activity level must be between 0.0 and 1.0")
        return v


class TimeSeriesRequest(BaseModel):
    period_minutes: float = Field(
        default=60.0, ge=1.0, le=1440.0,
        description="Time period to retrieve in minutes (1-1440)"
    )
    interval_seconds: float = Field(
        default=60.0, ge=1.0, le=3600.0,
        description="Data point interval in seconds (1-3600)"
    )

    class Config:
        schema_extra = {
            "example": {
                "period_minutes": 60.0,
                "interval_seconds": 60.0
            }
        }

    @validator('period_minutes')
    def validate_period(cls, v):
        if v < 1.0 or v > 1440.0:
            raise ValueError("Period must be between 1 and 1440 minutes")
        return v

    @validator('interval_seconds')
    def validate_interval(cls, v):
        if v < 1.0 or v > 3600.0:
            raise ValueError("Interval must be between 1 and 3600 seconds")
        return v


class PredictionRequest(BaseModel):
    horizon_seconds: float = Field(
        default=300.0, ge=60.0, le=3600.0,
        description="Prediction horizon in seconds (60-3600)"
    )
    prediction_types: Optional[List[str]] = Field(
        None,
        description="Types of predictions to retrieve: occupancy, activity, temperature, humidity, energy"
    )

    class Config:
        schema_extra = {
            "example": {
                "horizon_seconds": 300.0,
                "prediction_types": ["occupancy", "temperature", "energy"]
            }
        }

    @validator('horizon_seconds')
    def validate_horizon(cls, v):
        if v < 60.0 or v > 3600.0:
            raise ValueError("Horizon must be between 60 and 3600 seconds")
        return v

    @validator('prediction_types')
    def validate_prediction_types(cls, v):
        if v is None:
            return None
        valid_types = {'occupancy', 'activity', 'temperature', 'humidity', 'energy'}
        for pt in v:
            if pt not in valid_types:
                raise ValueError(f"Invalid prediction type: {pt}. Valid types: {valid_types}")
        return v


class AlertRequest(BaseModel):
    alert_type: str = Field(
        ..., min_length=1, max_length=50,
        description="Type of alert"
    )
    message: str = Field(
        ..., min_length=1, max_length=500,
        description="Alert message"
    )
    severity: str = Field(
        default="warning",
        description="Alert severity: info, warning, error, critical"
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Additional metadata for the alert"
    )

    @validator('severity')
    def validate_severity(cls, v):
        valid_severities = {'info', 'warning', 'error', 'critical'}
        if v not in valid_severities:
            raise ValueError(f"Invalid severity: {v}. Valid severities: {valid_severities}")
        return v


class APIResponse(BaseModel):
    status: str
    message: str
    data: Optional[Dict[str, Any]] = None
    timestamp: datetime = Field(default_factory=datetime.now)

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class ErrorResponse(BaseModel):
    error: str
    detail: str
    timestamp: datetime = Field(default_factory=datetime.now)
    request_id: Optional[str] = None

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class RateLimitInfo(BaseModel):
    requests_per_second: float
    requests_per_minute: int
    requests_per_hour: int
    burst_limit: int


class RateLimitRemaining(BaseModel):
    burst: int
    minute: int
    hourly: int


class RateLimitResponse(BaseModel):
    allowed: bool
    reason: str
    retry_after: int
    rate_limit: RateLimitInfo
    remaining: RateLimitRemaining


def validate_positive_float(value: Any, name: str = "value") -> float:
    try:
        v = float(value)
        if v < 0:
            raise ValueError(f"{name} must be non-negative")
        return v
    except (TypeError, ValueError) as e:
        raise ValueError(f"Invalid {name}: {e}")


def validate_positive_int(value: Any, name: str = "value") -> int:
    try:
        v = int(value)
        if v < 0:
            raise ValueError(f"{name} must be non-negative")
        return v
    except (TypeError, ValueError) as e:
        raise ValueError(f"Invalid {name}: {e}")


def validate_percentage(value: Any, name: str = "percentage") -> float:
    try:
        v = float(value)
        if v < 0 or v > 100:
            raise ValueError(f"{name} must be between 0 and 100")
        return v
    except (TypeError, ValueError) as e:
        raise ValueError(f"Invalid {name}: {e}")


def validate_temperature(value: Any, name: str = "temperature") -> float:
    try:
        v = float(value)
        if v < -40 or v > 60:
            raise ValueError(f"{name} must be between -40°C and 60°C")
        return v
    except (TypeError, ValueError) as e:
        raise ValueError(f"Invalid {name}: {e}")


def validate_humidity(value: Any, name: str = "humidity") -> float:
    try:
        v = float(value)
        if v < 0 or v > 100:
            raise ValueError(f"{name} must be between 0% and 100%")
        return v
    except (TypeError, ValueError) as e:
        raise ValueError(f"Invalid {name}: {e}")


def validate_co2(value: Any, name: str = "CO2") -> float:
    try:
        v = float(value)
        if v < 0 or v > 50000:
            raise ValueError(f"{name} must be between 0 and 50000 ppm")
        return v
    except (TypeError, ValueError) as e:
        raise ValueError(f"Invalid {name}: {e}")


def validate_lux(value: Any, name: str = "lux") -> float:
    try:
        v = float(value)
        if v < 0 or v > 100000:
            raise ValueError(f"{name} must be between 0 and 100000 lux")
        return v
    except (TypeError, ValueError) as e:
        raise ValueError(f"Invalid {name}: {e}")
