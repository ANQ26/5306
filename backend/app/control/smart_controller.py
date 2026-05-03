from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import numpy as np
import logging

logger = logging.getLogger(__name__)


@dataclass
class ControlParameters:
    comfort_temp_min: float = 22.0
    comfort_temp_max: float = 26.0
    comfort_humidity_min: float = 40.0
    comfort_humidity_max: float = 60.0
    target_lux: float = 500.0
    min_lux_threshold: float = 100.0
    max_co2_threshold: float = 1000.0
    response_speed: float = 0.3
    occupancy_priority: float = 0.7
    energy_priority: float = 0.3


@dataclass
class ControlState:
    lighting_level: float = 1.0
    lighting_status: bool = True
    lighting_power: float = 0.0
    
    temperature_target: float = 24.0
    hvac_mode: str = "auto"
    hvac_status: bool = True
    hvac_power: float = 0.0
    
    ventilation_level: float = 0.5
    ventilation_status: bool = True
    ventilation_power: float = 0.0
    
    adaptive_mode: bool = True
    last_updated: datetime = None
    
    def __post_init__(self):
        if self.last_updated is None:
            self.last_updated = datetime.now()


class SmartBuildingController:
    def __init__(self, 
                 params: Optional[ControlParameters] = None,
                 room_volume: float = 240.0):
        
        self.params = params or ControlParameters()
        self.room_volume = room_volume
        
        self._current_state = ControlState()
        self._state_history: List[ControlState] = []
        self._max_history = 100
        
        self._lighting_zone_count = 4
        self._hvac_zone_count = 2
        
        self._prediction_based_adjustment = True
        self._comfort_weight = 0.6
        self._energy_weight = 0.4
        
        self._hvac_cooling_power_per_kw = 3.5
        self._hvac_heating_power_per_kw = 4.0
        self._lighting_power_per_100lux = 0.1
        self._ventilation_power_per_ach = 0.2
        
        self._baseline_energy_consumption = {
            'lighting': 1.0,
            'hvac': 3.0,
            'ventilation': 0.5
        }

    async def update(self,
                     sensor_data: Dict[str, Any],
                     occupancy_data: Dict[str, Any],
                     prediction_data: Optional[Dict[str, Any]] = None) -> Tuple[ControlState, Dict[str, Any]]:
        
        environment = sensor_data.get('environment', {})
        infrared = sensor_data.get('infrared', {})
        acoustic = sensor_data.get('acoustic', {})
        
        person_count = occupancy_data.get('person_count', 0)
        activity_intensity = occupancy_data.get('activity_intensity', 0.0)
        people_positions = occupancy_data.get('people_positions', [])
        
        lighting_control = self._calculate_lighting_control(
            environment.get('lux', 500.0),
            person_count,
            people_positions,
            prediction_data
        )
        
        hvac_control = self._calculate_hvac_control(
            environment.get('temperature', 24.0),
            environment.get('humidity', 50.0),
            person_count,
            activity_intensity,
            prediction_data
        )
        
        ventilation_control = self._calculate_ventilation_control(
            environment.get('co2', 400.0),
            environment.get('humidity', 50.0),
            person_count,
            activity_intensity,
            prediction_data
        )
        
        new_state = ControlState(
            lighting_level=lighting_control['level'],
            lighting_status=lighting_control['status'],
            lighting_power=lighting_control['power'],
            
            temperature_target=hvac_control['target_temp'],
            hvac_mode=hvac_control['mode'],
            hvac_status=hvac_control['status'],
            hvac_power=hvac_control['power'],
            
            ventilation_level=ventilation_control['level'],
            ventilation_status=ventilation_control['status'],
            ventilation_power=ventilation_control['power'],
            
            adaptive_mode=True
        )
        
        self._current_state = new_state
        self._state_history.append(new_state)
        if len(self._state_history) > self._max_history:
            self._state_history.pop(0)
        
        analysis = self._analyze_control_decision(
            lighting_control, hvac_control, ventilation_control,
            person_count, activity_intensity, environment
        )
        
        return new_state, analysis

    def _calculate_lighting_control(self,
                                     current_lux: float,
                                     person_count: int,
                                     people_positions: List[Dict],
                                     prediction_data: Optional[Dict] = None) -> Dict[str, Any]:
        
        target_lux = self.params.target_lux
        
        if person_count == 0:
            return {
                'level': 0.0,
                'status': False,
                'power': 0.0,
                'reason': 'No occupancy detected - lights off'
            }
        
        if current_lux >= target_lux:
            base_level = 0.1
        else:
            lux_deficit = target_lux - current_lux
            base_level = min(1.0, lux_deficit / target_lux)
        
        if prediction_data and self._prediction_based_adjustment:
            future_occupancy = prediction_data.get('predictions', {}).get('occupancy', {}).get('value', person_count)
            if future_occupancy < person_count:
                base_level *= 0.9
        
        activity_factor = 0.5 + 0.5 * (self._current_state.lighting_level if self._current_state else base_level)
        final_level = self._smooth_control(base_level, self._current_state.lighting_level)
        
        power = final_level * self._baseline_energy_consumption['lighting']
        
        return {
            'level': float(np.clip(final_level, 0.0, 1.0)),
            'status': final_level > 0.01,
            'power': round(power, 3),
            'current_lux': current_lux,
            'target_lux': target_lux,
            'occupancy_count': person_count
        }

    def _calculate_hvac_control(self,
                                current_temp: float,
                                current_humidity: float,
                                person_count: int,
                                activity_intensity: float,
                                prediction_data: Optional[Dict] = None) -> Dict[str, Any]:
        
        comfort_mid = (self.params.comfort_temp_min + self.params.comfort_temp_max) / 2
        
        temp_adjustment = 0.0
        if person_count > 0:
            temp_adjustment = activity_intensity * 0.5
            temp_adjustment += person_count * 0.1
        
        if prediction_data and self._prediction_based_adjustment:
            future_temp = prediction_data.get('predictions', {}).get('temperature', {}).get('value', current_temp)
            future_occupancy = prediction_data.get('predictions', {}).get('occupancy', {}).get('value', person_count)
            future_activity = prediction_data.get('predictions', {}).get('activity', {}).get('value', activity_intensity)
            
            if future_occupancy > person_count:
                temp_adjustment += 0.3
            
            if abs(future_temp - comfort_mid) > 2.0:
                temp_adjustment += 0.2 * (1 if future_temp > comfort_mid else -1)
        
        target_temp = comfort_mid - temp_adjustment
        target_temp = float(np.clip(target_temp, 
                                     self.params.comfort_temp_min, 
                                     self.params.comfort_temp_max))
        
        temp_diff = current_temp - target_temp
        
        if person_count == 0:
            if temp_diff > 2.0 or temp_diff < -2.0:
                mode = "cooling" if temp_diff > 0 else "heating"
                status = True
            else:
                mode = "idle"
                status = False
        else:
            if abs(temp_diff) < 0.3:
                mode = "maintain"
                status = False
            elif temp_diff > 0.3:
                mode = "cooling"
                status = True
            else:
                mode = "heating"
                status = True
        
        if status:
            load_factor = min(1.0, abs(temp_diff) / 3.0)
            activity_load = person_count * 0.05 + activity_intensity * 0.1
            power = load_factor * self._baseline_energy_consumption['hvac'] * (1 + activity_load)
        else:
            power = 0.0
        
        smooth_target = self._smooth_control(target_temp, self._current_state.temperature_target)
        
        return {
            'target_temp': round(smooth_target, 1),
            'mode': mode,
            'status': status,
            'power': round(power, 3),
            'current_temp': current_temp,
            'current_humidity': current_humidity,
            'comfort_range': {
                'min': self.params.comfort_temp_min,
                'max': self.params.comfort_temp_max
            }
        }

    def _calculate_ventilation_control(self,
                                        co2_level: float,
                                        humidity: float,
                                        person_count: int,
                                        activity_intensity: float,
                                        prediction_data: Optional[Dict] = None) -> Dict[str, Any]:
        
        max_co2 = self.params.max_co2_threshold
        min_co2 = 400.0
        
        if person_count == 0:
            if co2_level > max_co2 * 0.8:
                level = 0.3
                status = True
            else:
                level = 0.0
                status = False
        else:
            co2_ratio = (co2_level - min_co2) / (max_co2 - min_co2)
            base_level = 0.2 + 0.6 * co2_ratio
            base_level += activity_intensity * 0.2
            
            prediction_boost = 0.0
            if prediction_data and self._prediction_based_adjustment:
                future_occupancy = prediction_data.get('predictions', {}).get('occupancy', {}).get('value', person_count)
                if future_occupancy > person_count:
                    prediction_boost = 0.15
            
            level = base_level + prediction_boost
            level = float(np.clip(level, 0.1, 1.0))
            status = True
        
        if humidity > self.params.comfort_humidity_max or humidity < self.params.comfort_humidity_min:
            level = min(1.0, level + 0.2)
            status = True
        
        smooth_level = self._smooth_control(level, self._current_state.ventilation_level)
        
        power = smooth_level * self._baseline_energy_consumption['ventilation']
        
        return {
            'level': float(np.clip(smooth_level, 0.0, 1.0)),
            'status': status or smooth_level > 0.01,
            'power': round(power, 3),
            'co2_level': co2_level,
            'humidity': humidity,
            'person_count': person_count
        }

    def _smooth_control(self, target: float, current: float, alpha: float = None) -> float:
        if alpha is None:
            alpha = self.params.response_speed
        return alpha * target + (1 - alpha) * current

    def _analyze_control_decision(self,
                                   lighting: Dict,
                                   hvac: Dict,
                                   ventilation: Dict,
                                   person_count: int,
                                   activity_intensity: float,
                                   environment: Dict) -> Dict[str, Any]:
        
        total_power = lighting['power'] + hvac['power'] + ventilation['power']
        baseline_total = sum(self._baseline_energy_consumption.values())
        
        energy_savings = baseline_total - total_power
        savings_percentage = (energy_savings / baseline_total * 100) if baseline_total > 0 else 0
        
        comfort_score = self._calculate_comfort_score(environment, person_count)
        
        decision_factors = {
            'occupancy': person_count,
            'activity_level': activity_intensity,
            'lighting_rationale': self._get_lighting_rationale(lighting),
            'hvac_rationale': self._get_hvac_rationale(hvac),
            'ventilation_rationale': self._get_ventilation_rationale(ventilation)
        }
        
        return {
            'total_power_kW': round(total_power, 3),
            'baseline_power_kW': round(baseline_total, 3),
            'energy_saved_kW': round(max(0, energy_savings), 3),
            'savings_percentage': round(max(0, savings_percentage), 1),
            'comfort_score': round(comfort_score, 2),
            'decision_factors': decision_factors,
            'timestamp': datetime.now().isoformat()
        }

    def _calculate_comfort_score(self, environment: Dict, person_count: int) -> float:
        if person_count == 0:
            return 1.0
        
        temp = environment.get('temperature', 24.0)
        humidity = environment.get('humidity', 50.0)
        lux = environment.get('lux', 500.0)
        co2 = environment.get('co2', 400.0)
        
        temp_score = 0.0
        if self.params.comfort_temp_min <= temp <= self.params.comfort_temp_max:
            temp_score = 1.0
        elif temp < self.params.comfort_temp_min - 3 or temp > self.params.comfort_temp_max + 3:
            temp_score = 0.0
        else:
            if temp < self.params.comfort_temp_min:
                temp_score = 1.0 - (self.params.comfort_temp_min - temp) / 3.0
            else:
                temp_score = 1.0 - (temp - self.params.comfort_temp_max) / 3.0
        
        humidity_score = 0.0
        if self.params.comfort_humidity_min <= humidity <= self.params.comfort_humidity_max:
            humidity_score = 1.0
        elif humidity < 20 or humidity > 80:
            humidity_score = 0.0
        else:
            if humidity < self.params.comfort_humidity_min:
                humidity_score = 1.0 - (self.params.comfort_humidity_min - humidity) / 20.0
            else:
                humidity_score = 1.0 - (humidity - self.params.comfort_humidity_max) / 20.0
        
        lux_score = min(1.0, lux / self.params.target_lux) if lux <= self.params.target_lux else 1.0
        
        co2_score = 1.0
        if co2 > self.params.max_co2_threshold:
            co2_score = max(0.0, 1.0 - (co2 - self.params.max_co2_threshold) / 500.0)
        
        weights = {'temp': 0.35, 'humidity': 0.25, 'lux': 0.2, 'co2': 0.2}
        total_score = (
            weights['temp'] * temp_score +
            weights['humidity'] * humidity_score +
            weights['lux'] * lux_score +
            weights['co2'] * co2_score
        )
        
        return float(np.clip(total_score, 0.0, 1.0))

    def _get_lighting_rationale(self, lighting: Dict) -> str:
        if not lighting['status']:
            if lighting.get('occupancy_count', 0) == 0:
                return "Lights off - no occupancy detected"
            elif lighting.get('current_lux', 0) >= lighting.get('target_lux', 500):
                return "Lights minimized - sufficient natural light"
            return "Lights off"
        
        level = lighting['level']
        if level > 0.8:
            return "High lighting - low ambient light, high occupancy"
        elif level > 0.4:
            return "Medium lighting - partial ambient light"
        return "Low lighting - mostly ambient light"

    def _get_hvac_rationale(self, hvac: Dict) -> str:
        mode = hvac['mode']
        if mode == 'idle':
            return "HVAC idle - temperature within comfort range, no occupancy"
        elif mode == 'maintain':
            return "HVAC maintaining - temperature near target"
        elif mode == 'cooling':
            return f"Cooling active - {hvac['current_temp']}°C above target {hvac['target_temp']}°C"
        elif mode == 'heating':
            return f"Heating active - {hvac['current_temp']}°C below target {hvac['target_temp']}°C"
        return f"HVAC in {mode} mode"

    def _get_ventilation_rationale(self, ventilation: Dict) -> str:
        if not ventilation['status']:
            return "Ventilation off - good air quality, no occupancy"
        
        co2 = ventilation.get('co2_level', 400)
        level = ventilation['level']
        
        if co2 > self.params.max_co2_threshold:
            return f"High ventilation - CO2 elevated ({co2} ppm)"
        elif level > 0.6:
            return "High ventilation - high occupancy activity"
        elif level > 0.3:
            return "Medium ventilation - normal occupancy"
        return "Low ventilation - minimal air quality needs"

    def get_current_state(self) -> ControlState:
        return self._current_state

    def get_state_history(self, last_n: int = 10) -> List[ControlState]:
        return self._state_history[-last_n:]

    def get_energy_breakdown(self) -> Dict[str, float]:
        state = self._current_state
        return {
            'lighting': state.lighting_power,
            'hvac': state.hvac_power,
            'ventilation': state.ventilation_power,
            'total': state.lighting_power + state.hvac_power + state.ventilation_power
        }

    def override_control(self,
                         lighting_level: Optional[float] = None,
                         lighting_status: Optional[bool] = None,
                         temperature_target: Optional[float] = None,
                         hvac_mode: Optional[str] = None,
                         hvac_status: Optional[bool] = None,
                         ventilation_level: Optional[float] = None,
                         ventilation_status: Optional[bool] = None):
        
        if lighting_level is not None:
            self._current_state.lighting_level = np.clip(lighting_level, 0.0, 1.0)
        if lighting_status is not None:
            self._current_state.lighting_status = lighting_status
        
        if temperature_target is not None:
            self._current_state.temperature_target = np.clip(
                temperature_target, 
                self.params.comfort_temp_min,
                self.params.comfort_temp_max
            )
        if hvac_mode is not None:
            self._current_state.hvac_mode = hvac_mode
        if hvac_status is not None:
            self._current_state.hvac_status = hvac_status
        
        if ventilation_level is not None:
            self._current_state.ventilation_level = np.clip(ventilation_level, 0.0, 1.0)
        if ventilation_status is not None:
            self._current_state.ventilation_status = ventilation_status
        
        self._current_state.adaptive_mode = False
        self._current_state.last_updated = datetime.now()
        
        return self._current_state

    def reset_to_adaptive(self):
        self._current_state.adaptive_mode = True
        logger.info("Control reset to adaptive mode")
        return self._current_state
