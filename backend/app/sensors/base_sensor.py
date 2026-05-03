from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from datetime import datetime
import asyncio
import random
import numpy as np


class BaseSensor(ABC):
    def __init__(self, sensor_id: str, sensor_type: str, update_interval: float = 0.1):
        self.sensor_id = sensor_id
        self.sensor_type = sensor_type
        self.update_interval = update_interval
        self._running = False
        self._last_value: Dict[str, Any] = {}
        self._noise_std = 0.05
        self._drift_rate = 0.001

    @abstractmethod
    async def read(self) -> Dict[str, Any]:
        pass

    async def start(self):
        self._running = True

    async def stop(self):
        self._running = False

    def add_noise(self, value: float, noise_std: Optional[float] = None) -> float:
        noise = np.random.normal(0, noise_std or self._noise_std)
        return value + noise

    def smooth_value(self, new_value: float, alpha: float = 0.3) -> float:
        if 'smoothed' not in self._last_value:
            self._last_value['smoothed'] = new_value
            return new_value
        smoothed = alpha * new_value + (1 - alpha) * self._last_value['smoothed']
        self._last_value['smoothed'] = smoothed
        return smoothed

    def get_metadata(self) -> Dict[str, Any]:
        return {
            "sensor_id": self.sensor_id,
            "sensor_type": self.sensor_type,
            "update_interval": self.update_interval,
            "timestamp": datetime.now().isoformat()
        }
