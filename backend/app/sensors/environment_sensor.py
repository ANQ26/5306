from typing import Dict, Any, Optional
import asyncio
import numpy as np
from datetime import datetime
from .base_sensor import BaseSensor


class EnvironmentSensor(BaseSensor):
    def __init__(self, sensor_id: str, update_interval: float = 0.1):
        super().__init__(sensor_id, "environment", update_interval)
        self._base_temp = 24.0
        self._base_humidity = 50.0
        self._base_co2 = 400.0
        self._base_lux = 500.0
        self._base_pressure = 1013.25
        self._occupancy_impact = {
            'temp': 0.1,
            'humidity': 0.5,
            'co2': 10.0
        }

    async def read(self, occupancy_count: int = 0, 
                   activity_intensity: float = 0.0,
                   external_temp: Optional[float] = None) -> Dict[str, Any]:
        time_factor = self._get_time_factor()
        
        temp = self._base_temp + time_factor['temp']
        temp += occupancy_count * self._occupancy_impact['temp']
        temp += activity_intensity * 0.05
        if external_temp:
            temp = 0.7 * temp + 0.3 * external_temp
        
        humidity = self._base_humidity + time_factor['humidity']
        humidity += occupancy_count * self._occupancy_impact['humidity']
        
        co2 = self._base_co2 + time_factor['co2']
        co2 += occupancy_count * self._occupancy_impact['co2']
        co2 += activity_intensity * 2.0
        
        lux = self._base_lux * time_factor['light']
        lux = max(50.0, lux)
        
        pressure = self._base_pressure + time_factor['pressure']
        
        self._last_value = {
            **self.get_metadata(),
            "temperature": round(self.add_noise(temp, 0.1), 2),
            "humidity": round(self.add_noise(humidity, 0.5), 1),
            "co2": round(self.add_noise(co2, 2.0), 1),
            "lux": round(self.add_noise(lux, 10.0), 0),
            "pressure": round(self.add_noise(pressure, 0.1), 2)
        }
        
        return self._last_value

    def _get_time_factor(self) -> Dict[str, float]:
        hour = datetime.now().hour
        minute = datetime.now().minute
        
        day_phase = hour + minute / 60
        
        temp_variation = 3.0 * np.sin((day_phase - 8) * np.pi / 12)
        humidity_variation = -10.0 * np.sin((day_phase - 14) * np.pi / 12)
        co2_variation = 30.0 * np.sin((day_phase - 10) * np.pi / 12)
        
        if 6 <= hour < 18:
            light_factor = 1.0
        elif 18 <= hour < 21:
            light_factor = 0.5
        else:
            light_factor = 0.1
            
        pressure_variation = 2.0 * np.sin((day_phase) * np.pi / 12)
        
        return {
            'temp': temp_variation,
            'humidity': humidity_variation,
            'co2': co2_variation,
            'light': light_factor,
            'pressure': pressure_variation
        }

    def update_base_values(self, temp: Optional[float] = None,
                           humidity: Optional[float] = None,
                           co2: Optional[float] = None,
                           lux: Optional[float] = None,
                           pressure: Optional[float] = None):
        if temp is not None:
            self._base_temp = temp
        if humidity is not None:
            self._base_humidity = humidity
        if co2 is not None:
            self._base_co2 = co2
        if lux is not None:
            self._base_lux = lux
        if pressure is not None:
            self._base_pressure = pressure
