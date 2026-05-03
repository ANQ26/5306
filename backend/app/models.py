from sqlalchemy import Column, Integer, Float, String, DateTime, Boolean, JSON, Index
from sqlalchemy.sql import func
from .database import Base
import uuid


class SensorData(Base):
    __tablename__ = "sensor_data"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    sensor_id = Column(String(50), nullable=False)
    sensor_type = Column(String(50), nullable=False)
    
    timestamp = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    
    temperature = Column(Float, nullable=True)
    humidity = Column(Float, nullable=True)
    co2 = Column(Float, nullable=True)
    lux = Column(Float, nullable=True)
    pressure = Column(Float, nullable=True)
    
    infrared_data = Column(JSON, nullable=True)
    
    sound_level = Column(Float, nullable=True)
    sound_frequency = Column(Float, nullable=True)
    audio_features = Column(JSON, nullable=True)
    
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    __table_args__ = (
        Index('idx_sensor_timestamp', 'sensor_id', 'timestamp'),
        Index('idx_sensor_type', 'sensor_type', 'timestamp'),
    )


class OccupancyData(Base):
    __tablename__ = "occupancy_data"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    timestamp = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    
    person_count = Column(Integer, default=0)
    activity_intensity = Column(Float, default=0.0)
    
    people_positions = Column(JSON, nullable=True)
    
    confidence = Column(Float, default=0.0)
    
    source_sensors = Column(JSON, nullable=True)
    
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    __table_args__ = (
        Index('idx_occupancy_timestamp', 'timestamp'),
    )


class ControlState(Base):
    __tablename__ = "control_state"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    timestamp = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    
    zone_id = Column(String(50), default="default_zone")
    
    lighting_level = Column(Float, default=1.0)
    lighting_status = Column(Boolean, default=True)
    lighting_power = Column(Float, default=0.0)
    
    temperature_target = Column(Float, default=24.0)
    hvac_mode = Column(String(20), default="auto")
    hvac_status = Column(Boolean, default=True)
    hvac_power = Column(Float, default=0.0)
    
    ventilation_level = Column(Float, default=0.5)
    ventilation_status = Column(Boolean, default=True)
    ventilation_power = Column(Float, default=0.0)
    
    adaptive_mode = Column(Boolean, default=True)
    
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    __table_args__ = (
        Index('idx_control_timestamp', 'zone_id', 'timestamp'),
    )


class EnergyData(Base):
    __tablename__ = "energy_data"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    timestamp = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    
    zone_id = Column(String(50), default="default_zone")
    
    lighting_energy = Column(Float, default=0.0)
    hvac_energy = Column(Float, default=0.0)
    ventilation_energy = Column(Float, default=0.0)
    total_energy = Column(Float, default=0.0)
    
    baseline_energy = Column(Float, default=0.0)
    energy_saved = Column(Float, default=0.0)
    savings_percentage = Column(Float, default=0.0)
    
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    __table_args__ = (
        Index('idx_energy_timestamp', 'zone_id', 'timestamp'),
    )


class CarbonFootprint(Base):
    __tablename__ = "carbon_footprint"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    timestamp = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    
    zone_id = Column(String(50), default="default_zone")
    
    carbon_emission = Column(Float, default=0.0)
    carbon_emission_rate = Column(Float, default=0.0)
    
    baseline_carbon = Column(Float, default=0.0)
    carbon_saved = Column(Float, default=0.0)
    carbon_savings_percentage = Column(Float, default=0.0)
    
    energy_source = Column(String(50), default="grid")
    carbon_intensity = Column(Float, default=0.5)
    
    trees_equivalent = Column(Float, default=0.0)
    cars_equivalent = Column(Float, default=0.0)
    
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    __table_args__ = (
        Index('idx_carbon_timestamp', 'zone_id', 'timestamp'),
    )


class PredictionData(Base):
    __tablename__ = "prediction_data"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    timestamp = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    
    prediction_type = Column(String(50), nullable=False)
    
    predicted_occupancy = Column(Integer, nullable=True)
    predicted_activity = Column(Float, nullable=True)
    predicted_temperature = Column(Float, nullable=True)
    predicted_humidity = Column(Float, nullable=True)
    predicted_energy = Column(Float, nullable=True)
    
    prediction_horizon = Column(Float, default=300.0)
    confidence = Column(Float, default=0.0)
    
    features_used = Column(JSON, nullable=True)
    
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    __table_args__ = (
        Index('idx_prediction_timestamp', 'prediction_type', 'timestamp'),
    )
