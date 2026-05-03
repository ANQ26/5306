from typing import Dict, Any, List, Optional
from dataclasses import dataclass
from datetime import datetime, timedelta
from collections import deque
import numpy as np
import logging

logger = logging.getLogger(__name__)


@dataclass
class CarbonIntensitySource:
    name: str
    intensity_kg_co2_per_kwh: float
    renewable_percentage: float


class CarbonFootprintTracker:
    def __init__(self, 
                 baseline_energy_kwh: float = 4.5,
                 carbon_intensity_source: str = 'grid'):
        
        self._energy_sources = {
            'grid': CarbonIntensitySource(
                name='Grid Electricity',
                intensity_kg_co2_per_kwh=0.5,
                renewable_percentage=30.0
            ),
            'solar': CarbonIntensitySource(
                name='Solar PV',
                intensity_kg_co2_per_kwh=0.05,
                renewable_percentage=100.0
            ),
            'wind': CarbonIntensitySource(
                name='Wind Power',
                intensity_kg_co2_per_kwh=0.03,
                renewable_percentage=100.0
            ),
            'hybrid': CarbonIntensitySource(
                name='Hybrid (Solar+Grid)',
                intensity_kg_co2_per_kwh=0.25,
                renewable_percentage=60.0
            )
        }
        
        self._current_source = carbon_intensity_source
        self._baseline_energy_kwh = baseline_energy_kwh
        
        self._energy_history: deque = deque(maxlen=1000)
        self._carbon_history: deque = deque(maxlen=1000)
        self._timestamps: deque = deque(maxlen=1000)
        
        self._accumulated_energy_kwh = 0.0
        self._accumulated_carbon_kg = 0.0
        self._accumulated_baseline_energy = 0.0
        self._accumulated_baseline_carbon = 0.0
        
        self._trees_per_kg_co2 = 0.01
        self._km_per_car_per_kg_co2 = 0.005
        
        self._session_start = datetime.now()

    def set_energy_source(self, source_name: str):
        if source_name in self._energy_sources:
            self._current_source = source_name
            logger.info(f"Energy source changed to: {source_name}")
        else:
            logger.warning(f"Unknown energy source: {source_name}, using default 'grid'")

    def get_current_intensity(self) -> float:
        source = self._energy_sources.get(self._current_source, self._energy_sources['grid'])
        return source.intensity_kg_co2_per_kwh

    async def update(self, 
                     current_energy_kwh: float,
                     baseline_energy_kwh: Optional[float] = None,
                     timestamp: Optional[datetime] = None) -> Dict[str, Any]:
        
        timestamp = timestamp or datetime.now()
        baseline = baseline_energy_kwh or self._baseline_energy_kwh
        
        carbon_intensity = self.get_current_intensity()
        
        current_carbon = current_energy_kwh * carbon_intensity
        baseline_carbon = baseline * carbon_intensity
        
        energy_saved = max(0.0, baseline - current_energy_kwh)
        carbon_saved = max(0.0, baseline_carbon - current_carbon)
        
        savings_percentage = 0.0
        if baseline > 0:
            savings_percentage = (energy_saved / baseline) * 100
        
        carbon_savings_percentage = 0.0
        if baseline_carbon > 0:
            carbon_savings_percentage = (carbon_saved / baseline_carbon) * 100
        
        self._accumulated_energy_kwh += current_energy_kwh
        self._accumulated_carbon_kg += current_carbon
        self._accumulated_baseline_energy += baseline
        self._accumulated_baseline_carbon += baseline_carbon
        
        record = {
            'energy_kwh': current_energy_kwh,
            'carbon_kg': current_carbon,
            'baseline_energy': baseline,
            'baseline_carbon': baseline_carbon,
            'energy_saved': energy_saved,
            'carbon_saved': carbon_saved,
            'source': self._current_source,
            'intensity': carbon_intensity
        }
        
        self._energy_history.append(current_energy_kwh)
        self._carbon_history.append(current_carbon)
        self._timestamps.append(timestamp)
        
        trees_equivalent = self._calculate_trees_equivalent(carbon_saved)
        cars_equivalent = self._calculate_cars_equivalent(carbon_saved)
        
        result = {
            'current_energy_kwh': round(current_energy_kwh, 4),
            'current_carbon_kg': round(current_carbon, 4),
            'carbon_emission_rate_kg_per_hour': round(current_carbon * 3600, 4),
            
            'baseline_energy_kwh': round(baseline, 4),
            'baseline_carbon_kg': round(baseline_carbon, 4),
            
            'energy_saved_kwh': round(energy_saved, 4),
            'carbon_saved_kg': round(carbon_saved, 4),
            'energy_savings_percentage': round(savings_percentage, 2),
            'carbon_savings_percentage': round(carbon_savings_percentage, 2),
            
            'energy_source': self._current_source,
            'carbon_intensity_kg_co2_per_kwh': round(carbon_intensity, 4),
            'renewable_percentage': self._energy_sources[self._current_source].renewable_percentage,
            
            'environmental_equivalents': {
                'trees_planted': round(trees_equivalent, 2),
                'cars_driven_km': round(cars_equivalent, 2)
            },
            
            'accumulated': self._get_accumulated_stats(),
            
            'timestamp': timestamp.isoformat()
        }
        
        return result

    def _calculate_trees_equivalent(self, carbon_saved_kg: float) -> float:
        return carbon_saved_kg * self._trees_per_kg_co2

    def _calculate_cars_equivalent(self, carbon_saved_kg: float) -> float:
        return carbon_saved_kg / self._km_per_car_per_kg_co2

    def _get_accumulated_stats(self) -> Dict[str, Any]:
        total_energy_saved = max(0.0, self._accumulated_baseline_energy - self._accumulated_energy_kwh)
        total_carbon_saved = max(0.0, self._accumulated_baseline_carbon - self._accumulated_carbon_kg)
        
        session_duration = datetime.now() - self._session_start
        
        return {
            'session_duration_hours': round(session_duration.total_seconds() / 3600, 2),
            'total_energy_consumed_kwh': round(self._accumulated_energy_kwh, 4),
            'total_carbon_emitted_kg': round(self._accumulated_carbon_kg, 4),
            'total_energy_saved_kwh': round(total_energy_saved, 4),
            'total_carbon_saved_kg': round(total_carbon_saved, 4),
            'total_trees_equivalent': round(self._calculate_trees_equivalent(total_carbon_saved), 2),
            'total_cars_equivalent_km': round(self._calculate_cars_equivalent(total_carbon_saved), 2)
        }

    def get_time_series_data(self, 
                              period_minutes: float = 60.0,
                              interval_seconds: float = 60.0) -> Dict[str, List]:
        
        if not self._timestamps:
            return {'timestamps': [], 'energy': [], 'carbon': [], 'savings': []}
        
        now = datetime.now()
        start_time = now - timedelta(minutes=period_minutes)
        
        timestamps = []
        energy = []
        carbon = []
        savings = []
        
        interval = timedelta(seconds=interval_seconds)
        current_time = start_time
        
        history_data = list(zip(self._timestamps, self._energy_history, self._carbon_history))
        
        while current_time <= now:
            window_start = current_time - interval / 2
            window_end = current_time + interval / 2
            
            window_data = [
                (t, e, c) for t, e, c in history_data
                if window_start <= t <= window_end
            ]
            
            if window_data:
                avg_energy = np.mean([e for _, e, _ in window_data])
                avg_carbon = np.mean([c for _, _, c in window_data])
                
                timestamps.append(current_time.isoformat())
                energy.append(round(float(avg_energy), 4))
                carbon.append(round(float(avg_carbon), 4))
                savings.append(round(float(self._baseline_energy_kwh * self.get_current_intensity() - avg_carbon), 4))
            
            current_time += interval
        
        return {
            'timestamps': timestamps,
            'energy_kwh': energy,
            'carbon_kg': carbon,
            'carbon_saved_kg': savings
        }

    def get_daily_summary(self) -> Dict[str, Any]:
        if not self._timestamps:
            return {'energy': 0.0, 'carbon': 0.0, 'savings': 0.0}
        
        now = datetime.now()
        today_start = datetime(now.year, now.month, now.day)
        
        today_data = [
            (t, e, c) for t, e, c in zip(self._timestamps, self._energy_history, self._carbon_history)
            if t >= today_start
        ]
        
        if not today_data:
            return {'energy': 0.0, 'carbon': 0.0, 'savings': 0.0}
        
        total_energy = sum(e for _, e, _ in today_data)
        total_carbon = sum(c for _, _, c in today_data)
        
        baseline_intensity = self.get_current_intensity()
        baseline_total = len(today_data) * self._baseline_energy_kwh
        baseline_carbon = baseline_total * baseline_intensity
        
        energy_saved = max(0.0, baseline_total - total_energy)
        carbon_saved = max(0.0, baseline_carbon - total_carbon)
        
        return {
            'date': today_start.date().isoformat(),
            'total_energy_kwh': round(total_energy, 4),
            'total_carbon_kg': round(total_carbon, 4),
            'baseline_energy_kwh': round(baseline_total, 4),
            'baseline_carbon_kg': round(baseline_carbon, 4),
            'energy_saved_kwh': round(energy_saved, 4),
            'carbon_saved_kg': round(carbon_saved, 4),
            'trees_equivalent': round(self._calculate_trees_equivalent(carbon_saved), 2),
            'data_points': len(today_data)
        }

    def get_projection(self, 
                        hours_ahead: float = 24.0,
                        current_savings_rate: float = 0.3) -> Dict[str, Any]:
        
        if len(self._energy_history) < 10:
            recent_avg_energy = self._baseline_energy_kwh * (1 - current_savings_rate)
        else:
            recent_avg_energy = np.mean(list(self._energy_history)[-10:])
        
        hours = int(hours_ahead)
        projected_energy = recent_avg_energy * hours
        projected_carbon = projected_energy * self.get_current_intensity()
        
        baseline_projected = self._baseline_energy_kwh * hours
        baseline_carbon_projected = baseline_projected * self.get_current_intensity()
        
        projected_savings_energy = max(0.0, baseline_projected - projected_energy)
        projected_savings_carbon = max(0.0, baseline_carbon_projected - projected_carbon)
        
        return {
            'projection_hours': hours,
            'projected_energy_kwh': round(projected_energy, 4),
            'projected_carbon_kg': round(projected_carbon, 4),
            'baseline_projected_energy_kwh': round(baseline_projected, 4),
            'baseline_projected_carbon_kg': round(baseline_carbon_projected, 4),
            'projected_energy_savings_kwh': round(projected_savings_energy, 4),
            'projected_carbon_savings_kg': round(projected_savings_carbon, 4),
            'projected_trees_equivalent': round(self._calculate_trees_equivalent(projected_savings_carbon), 2),
            'projected_cars_equivalent_km': round(self._calculate_cars_equivalent(projected_savings_carbon), 2),
            'assumptions': {
                'average_energy_rate_kwh': round(recent_avg_energy, 4),
                'current_savings_rate': round(current_savings_rate * 100, 2)
            }
        }

    def reset_session(self):
        self._session_start = datetime.now()
        self._accumulated_energy_kwh = 0.0
        self._accumulated_carbon_kg = 0.0
        self._accumulated_baseline_energy = 0.0
        self._accumulated_baseline_carbon = 0.0
        logger.info("Carbon tracking session reset")

    def get_current_stats(self) -> Dict[str, Any]:
        return {
            'energy_source': self._current_source,
            'carbon_intensity': self.get_current_intensity(),
            'renewable_percentage': self._energy_sources[self._current_source].renewable_percentage,
            'session_start': self._session_start.isoformat(),
            'history_points': len(self._energy_history)
        }
