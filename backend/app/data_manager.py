from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
import asyncio
import logging
from collections import deque
import numpy as np

from .sensors.environment_sensor import EnvironmentSensor
from .sensors.infrared_array_sensor import InfraredArraySensor
from .sensors.acoustic_sensor import AcousticSensor
from .edge_perception.occupancy_detector import LightweightOccupancyDetector
from .prediction.time_series_predictor import TimeSeriesPredictor
from .control.smart_controller import SmartBuildingController, ControlState
from .carbon.carbon_tracker import CarbonFootprintTracker

logger = logging.getLogger(__name__)


@dataclass
class SystemState:
    timestamp: datetime
    sensor_data: Dict[str, Any]
    occupancy_data: Dict[str, Any]
    prediction_data: Optional[Dict[str, Any]]
    control_state: ControlState
    energy_data: Dict[str, Any]
    carbon_data: Optional[Dict[str, Any]]


class SmartBuildingSystem:
    def __init__(self,
                 room_width: float = 10.0,
                 room_height: float = 8.0,
                 update_interval: float = 0.1):
        
        self.room_width = room_width
        self.room_height = room_height
        self.update_interval = update_interval
        
        self._env_sensor = EnvironmentSensor(
            sensor_id="env_001",
            update_interval=update_interval
        )
        
        self._ir_sensor = InfraredArraySensor(
            sensor_id="ir_001",
            grid_size=(8, 8),
            update_interval=update_interval,
            room_width=room_width,
            room_height=room_height
        )
        
        self._acoustic_sensor = AcousticSensor(
            sensor_id="audio_001",
            update_interval=update_interval
        )
        
        self._occupancy_detector = LightweightOccupancyDetector(
            room_width=room_width,
            room_height=room_height
        )
        
        self._predictor = TimeSeriesPredictor(
            prediction_horizon=300.0,
            history_size=200
        )
        
        self._controller = SmartBuildingController()
        
        self._carbon_tracker = CarbonFootprintTracker(
            baseline_energy_kwh=4.5
        )
        
        self._state_history: deque = deque(maxlen=1000)
        
        self._running = False
        self._update_task: Optional[asyncio.Task] = None
        
        self._simulated_people: List[Dict] = []
        self._simulated_activity_level: float = 0.0
        
        self._on_update_callbacks: List[callable] = []

    def add_update_callback(self, callback: callable):
        self._on_update_callbacks.append(callback)

    def set_simulated_state(self,
                             people_count: int = 0,
                             activity_level: float = 0.0,
                             people_positions: Optional[List[Dict]] = None):
        
        if people_positions:
            self._simulated_people = people_positions
        else:
            self._simulated_people = [
                {'x': self.room_width / 2 + i, 'y': self.room_height / 2}
                for i in range(people_count)
            ]
        
        self._simulated_activity_level = max(0.0, min(1.0, activity_level))
        
        logger.info(f"Simulated state set: {people_count} people, activity={activity_level}")

    async def start(self):
        if self._running:
            logger.warning("System already running")
            return
        
        self._running = True
        self._update_task = asyncio.create_task(self._update_loop())
        logger.info("Smart building system started")

    async def stop(self):
        self._running = False
        if self._update_task:
            self._update_task.cancel()
            try:
                await self._update_task
            except asyncio.CancelledError:
                pass
        logger.info("Smart building system stopped")

    async def _update_loop(self):
        while self._running:
            try:
                state = await self._update_once()
                
                for callback in self._on_update_callbacks:
                    try:
                        await callback(state)
                    except Exception as e:
                        logger.error(f"Callback error: {e}")
                
                await asyncio.sleep(self.update_interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Update loop error: {e}")
                await asyncio.sleep(self.update_interval)

    async def _update_once(self) -> SystemState:
        people_count = len(self._simulated_people)
        activity_level = self._simulated_activity_level
        
        env_data = await self._env_sensor.read(
            occupancy_count=people_count,
            activity_intensity=activity_level
        )
        
        ir_data = await self._ir_sensor.read(
            people_positions=self._simulated_people,
            background_temp=env_data.get('temperature', 24.0)
        )
        
        acoustic_data = await self._acoustic_sensor.read(
            activity_intensity=activity_level,
            people_count=people_count
        )
        
        sensor_data = {
            'environment': env_data,
            'infrared': ir_data,
            'acoustic': acoustic_data
        }
        
        occupancy_data = await self._occupancy_detector.detect(
            infrared_data=ir_data,
            acoustic_data=acoustic_data,
            environment_data=env_data
        )
        
        energy_breakdown = self._controller.get_energy_breakdown()
        current_energy = energy_breakdown.get('total', 0.0)
        
        self._predictor.update_history(
            occupancy=occupancy_data['person_count'],
            activity=occupancy_data['activity_intensity'],
            temperature=env_data.get('temperature', 24.0),
            humidity=env_data.get('humidity', 50.0),
            co2=env_data.get('co2', 400.0),
            energy=current_energy
        )
        
        prediction_data = None
        if len(self._state_history) >= 10:
            prediction_data = await self._predictor.predict(prediction_type='all')
        
        control_state, control_analysis = await self._controller.update(
            sensor_data=sensor_data,
            occupancy_data=occupancy_data,
            prediction_data=prediction_data
        )
        
        current_energy_kwh = control_analysis.get('total_power_kwh', 0.0) / 1000.0
        baseline_energy_kwh = control_analysis.get('baseline_power_kwh', 0.0) / 1000.0
        
        carbon_data = await self._carbon_tracker.update(
            current_energy_kwh=current_energy_kwh,
            baseline_energy_kwh=baseline_energy_kwh
        )
        
        energy_data = {
            'lighting': control_state.lighting_power,
            'hvac': control_state.hvac_power,
            'ventilation': control_state.ventilation_power,
            'total': current_energy_kwh * 1000,
            'savings_kwh': control_analysis.get('energy_saved_kwh', 0.0),
            'savings_percentage': control_analysis.get('savings_percentage', 0.0),
            'comfort_score': control_analysis.get('comfort_score', 0.0)
        }
        
        state = SystemState(
            timestamp=datetime.now(),
            sensor_data=sensor_data,
            occupancy_data=occupancy_data,
            prediction_data=prediction_data,
            control_state=control_state,
            energy_data=energy_data,
            carbon_data=carbon_data
        )
        
        self._state_history.append(state)
        
        return state

    async def get_current_state(self) -> SystemState:
        if self._state_history:
            return self._state_history[-1]
        return await self._update_once()

    def get_state_history(self, last_n: int = 50) -> List[SystemState]:
        return list(self._state_history)[-last_n:]

    async def get_dashboard_data(self) -> Dict[str, Any]:
        state = await self.get_current_state()
        
        return {
            'timestamp': state.timestamp.isoformat(),
            'environment': {
                'temperature': state.sensor_data['environment'].get('temperature', 0),
                'humidity': state.sensor_data['environment'].get('humidity', 0),
                'co2': state.sensor_data['environment'].get('co2', 0),
                'lux': state.sensor_data['environment'].get('lux', 0),
                'pressure': state.sensor_data['environment'].get('pressure', 0)
            },
            'occupancy': {
                'person_count': state.occupancy_data.get('person_count', 0),
                'activity_intensity': state.occupancy_data.get('activity_intensity', 0.0),
                'people_positions': state.occupancy_data.get('people_positions', []),
                'confidence': state.occupancy_data.get('confidence', 0.0)
            },
            'control': {
                'lighting': {
                    'level': state.control_state.lighting_level,
                    'status': state.control_state.lighting_status,
                    'power': state.control_state.lighting_power
                },
                'hvac': {
                    'target_temp': state.control_state.temperature_target,
                    'mode': state.control_state.hvac_mode,
                    'status': state.control_state.hvac_status,
                    'power': state.control_state.hvac_power
                },
                'ventilation': {
                    'level': state.control_state.ventilation_level,
                    'status': state.control_state.ventilation_status,
                    'power': state.control_state.ventilation_power
                },
                'adaptive_mode': state.control_state.adaptive_mode
            },
            'energy': state.energy_data,
            'carbon': state.carbon_data,
            'prediction': state.prediction_data,
            'infrared_heatmap': state.sensor_data['infrared'].get('thermal_grid', []),
            'audio_features': state.sensor_data['acoustic'].get('audio_features', {})
        }

    async def override_control(self,
                                lighting_level: Optional[float] = None,
                                lighting_status: Optional[bool] = None,
                                temperature_target: Optional[float] = None,
                                hvac_mode: Optional[str] = None,
                                hvac_status: Optional[bool] = None,
                                ventilation_level: Optional[float] = None,
                                ventilation_status: Optional[bool] = None) -> Dict[str, Any]:
        
        control_state = self._controller.override_control(
            lighting_level=lighting_level,
            lighting_status=lighting_status,
            temperature_target=temperature_target,
            hvac_mode=hvac_mode,
            hvac_status=hvac_status,
            ventilation_level=ventilation_level,
            ventilation_status=ventilation_status
        )
        
        return {
            'status': 'success',
            'message': 'Control parameters updated',
            'control_state': {
                'lighting_level': control_state.lighting_level,
                'lighting_status': control_state.lighting_status,
                'temperature_target': control_state.temperature_target,
                'hvac_mode': control_state.hvac_mode,
                'hvac_status': control_state.hvac_status,
                'ventilation_level': control_state.ventilation_level,
                'ventilation_status': control_state.ventilation_status,
                'adaptive_mode': control_state.adaptive_mode
            }
        }

    async def reset_to_adaptive(self) -> Dict[str, Any]:
        self._controller.reset_to_adaptive()
        return {
            'status': 'success',
            'message': 'System reset to adaptive mode'
        }

    async def get_time_series_data(self, 
                                    period_minutes: float = 60.0,
                                    interval_seconds: float = 60.0) -> Dict[str, Any]:
        
        from datetime import datetime, timedelta
        
        if not self._state_history:
            return {'timestamps': [], 'data': {}}
        
        now = datetime.now()
        start_time = now - timedelta(minutes=period_minutes)
        
        history_list = list(self._state_history)
        
        relevant_states = [
            s for s in history_list
            if s.timestamp >= start_time
        ]
        
        if not relevant_states:
            return {'timestamps': [], 'data': {}}
        
        interval = timedelta(seconds=interval_seconds)
        current_time = start_time
        
        result = {
            'timestamps': [],
            'data': {
                'temperature': [],
                'humidity': [],
                'co2': [],
                'occupancy': [],
                'activity': [],
                'lighting_power': [],
                'hvac_power': [],
                'ventilation_power': [],
                'total_power': [],
                'carbon_saved': []
            }
        }
        
        while current_time <= now:
            window_start = current_time - interval / 2
            window_end = current_time + interval / 2
            
            window_states = [
                s for s in relevant_states
                if window_start <= s.timestamp <= window_end
            ]
            
            if window_states:
                result['timestamps'].append(current_time.isoformat())
                
                result['data']['temperature'].append(
                    np.mean([s.sensor_data['environment'].get('temperature', 0) for s in window_states])
                )
                result['data']['humidity'].append(
                    np.mean([s.sensor_data['environment'].get('humidity', 0) for s in window_states])
                )
                result['data']['co2'].append(
                    np.mean([s.sensor_data['environment'].get('co2', 0) for s in window_states])
                )
                result['data']['occupancy'].append(
                    int(np.round(np.mean([s.occupancy_data.get('person_count', 0) for s in window_states])))
                )
                result['data']['activity'].append(
                    np.mean([s.occupancy_data.get('activity_intensity', 0) for s in window_states])
                )
                result['data']['lighting_power'].append(
                    np.mean([s.control_state.lighting_power for s in window_states])
                )
                result['data']['hvac_power'].append(
                    np.mean([s.control_state.hvac_power for s in window_states])
                )
                result['data']['ventilation_power'].append(
                    np.mean([s.control_state.ventilation_power for s in window_states])
                )
                result['data']['total_power'].append(
                    np.mean([s.energy_data.get('total', 0) for s in window_states])
                )
                
                if window_states[-1].carbon_data:
                    result['data']['carbon_saved'].append(
                        window_states[-1].carbon_data.get('carbon_saved_kg', 0)
                    )
                else:
                    result['data']['carbon_saved'].append(0)
            
            current_time += interval
        
        return result

    async def get_carbon_summary(self) -> Dict[str, Any]:
        return {
            'current': self._carbon_tracker.get_current_stats(),
            'daily': self._carbon_tracker.get_daily_summary(),
            'projection_24h': self._carbon_tracker.get_projection(hours_ahead=24.0)
        }

    def is_running(self) -> bool:
        return self._running


building_system = SmartBuildingSystem()
