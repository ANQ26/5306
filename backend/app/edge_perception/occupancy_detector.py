from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class LightweightOccupancyDetector:
    def __init__(self, 
                 room_width: float = 10.0,
                 room_height: float = 8.0,
                 detection_threshold: float = 0.7,
                 fusion_weights: Dict[str, float] = None):
        self.room_width = room_width
        self.room_height = room_height
        self.detection_threshold = detection_threshold
        
        self.fusion_weights = fusion_weights or {
            'infrared': 0.5,
            'acoustic': 0.3,
            'environment': 0.2
        }
        
        self._occupancy_history: List[Dict] = []
        self._max_history = 50
        
        self._calibrated = False
        self._background_temp: float = 24.0
        self._background_noise: float = 30.0

    async def detect(self, 
                     infrared_data: Optional[Dict] = None,
                     acoustic_data: Optional[Dict] = None,
                     environment_data: Optional[Dict] = None) -> Dict[str, Any]:
        
        detections = {
            'infrared': self._detect_from_infrared(infrared_data),
            'acoustic': self._detect_from_acoustic(acoustic_data),
            'environment': self._detect_from_environment(environment_data)
        }
        
        fused_result = self._fuse_detections(detections)
        
        result = {
            'person_count': fused_result['count'],
            'activity_intensity': fused_result['activity'],
            'people_positions': fused_result['positions'],
            'confidence': fused_result['confidence'],
            'detection_details': detections,
            'timestamp': datetime.now().isoformat()
        }
        
        self._occupancy_history.append(result)
        if len(self._occupancy_history) > self._max_history:
            self._occupancy_history.pop(0)
        
        return result

    def _detect_from_infrared(self, data: Optional[Dict]) -> Dict[str, Any]:
        if not data:
            return {
                'count': 0,
                'positions': [],
                'confidence': 0.0,
                'activity': 0.0
            }
        
        hotspots = data.get('hotspots', [])
        valid_hotspots = [
            h for h in hotspots 
            if h.get('confidence', 0) >= self.detection_threshold
        ]
        
        positions = [
            {
                'x': h['position']['x'],
                'y': h['position']['y'],
                'temperature': h['temperature'],
                'confidence': h['confidence']
            }
            for h in valid_hotspots
        ]
        
        activity_from_ir = 0.0
        if len(self._occupancy_history) > 0 and positions:
            prev_positions = self._occupancy_history[-1].get('people_positions', [])
            if prev_positions:
                activity_from_ir = self._calculate_movement(positions, prev_positions)
        
        return {
            'count': len(valid_hotspots),
            'positions': positions,
            'confidence': np.mean([h['confidence'] for h in valid_hotspots]) if valid_hotspots else 0.0,
            'activity': activity_from_ir
        }

    def _detect_from_acoustic(self, data: Optional[Dict]) -> Dict[str, Any]:
        if not data:
            return {
                'count': 0,
                'positions': [],
                'confidence': 0.0,
                'activity': 0.0
            }
        
        sound_level = data.get('sound_level_db', 30.0)
        activity_estimate = data.get('activity_estimate', 0.0)
        dominant_freq = data.get('dominant_frequency_hz', 0.0)
        
        estimated_count = 0
        confidence = 0.0
        
        if sound_level > 40:
            if sound_level > 70:
                estimated_count = max(1, int((sound_level - 60) / 5))
                confidence = min(0.8, (sound_level - 60) / 40)
            elif sound_level > 50:
                estimated_count = 1
                confidence = 0.5
            else:
                estimated_count = 1
                confidence = 0.3
        
        if dominant_freq > 300 and dominant_freq < 3400:
            confidence = min(1.0, confidence + 0.2)
        
        return {
            'count': estimated_count,
            'positions': [],
            'confidence': confidence,
            'activity': activity_estimate
        }

    def _detect_from_environment(self, data: Optional[Dict]) -> Dict[str, Any]:
        if not data:
            return {
                'count': 0,
                'positions': [],
                'confidence': 0.0,
                'activity': 0.0
            }
        
        co2 = data.get('co2', 400.0)
        temp = data.get('temperature', 24.0)
        humidity = data.get('humidity', 50.0)
        
        co2_base = 400.0
        co2_increase = max(0, co2 - co2_base)
        
        estimated_count = 0
        confidence = 0.0
        
        if co2_increase > 50:
            estimated_count = max(1, int(co2_increase / 20))
            confidence = min(0.7, co2_increase / 200)
        
        temp_base = self._background_temp if self._calibrated else 24.0
        temp_increase = max(0, temp - temp_base)
        if temp_increase > 0.5 and estimated_count == 0:
            estimated_count = 1
            confidence = max(confidence, 0.3)
        
        activity_from_env = 0.0
        if co2_increase > 100:
            activity_from_env = min(1.0, co2_increase / 500)
        
        return {
            'count': estimated_count,
            'positions': [],
            'confidence': confidence,
            'activity': activity_from_env
        }

    def _fuse_detections(self, detections: Dict[str, Dict]) -> Dict[str, Any]:
        ir_result = detections['infrared']
        ac_result = detections['acoustic']
        env_result = detections['environment']
        
        weighted_counts = [
            ir_result['count'] * ir_result['confidence'] * self.fusion_weights['infrared'],
            ac_result['count'] * ac_result['confidence'] * self.fusion_weights['acoustic'],
            env_result['count'] * env_result['confidence'] * self.fusion_weights['environment']
        ]
        
        total_weight = sum([
            ir_result['confidence'] * self.fusion_weights['infrared'],
            ac_result['confidence'] * self.fusion_weights['acoustic'],
            env_result['confidence'] * self.fusion_weights['environment']
        ])
        
        if total_weight > 0:
            fused_count = round(sum(weighted_counts) / total_weight)
            fused_confidence = total_weight / sum(self.fusion_weights.values())
        else:
            fused_count = max(ir_result['count'], ac_result['count'], env_result['count'])
            fused_confidence = 0.0
        
        positions = ir_result['positions']
        
        if len(positions) == 0 and fused_count > 0:
            positions = [
                {'x': self.room_width / 2, 'y': self.room_height / 2, 'confidence': 0.3}
                for _ in range(fused_count)
            ]
        
        activities = [
            ir_result['activity'] * self.fusion_weights['infrared'],
            ac_result['activity'] * self.fusion_weights['acoustic'],
            env_result['activity'] * self.fusion_weights['environment']
        ]
        
        fused_activity = sum(activities) / sum(self.fusion_weights.values())
        fused_activity = self._smooth_activity(fused_activity)
        
        return {
            'count': max(0, fused_count),
            'positions': positions,
            'confidence': min(1.0, fused_confidence),
            'activity': float(np.clip(fused_activity, 0.0, 1.0))
        }

    def _calculate_movement(self, current_positions: List[Dict], 
                            previous_positions: List[Dict]) -> float:
        if not previous_positions or not current_positions:
            return 0.0
        
        min_len = min(len(current_positions), len(previous_positions))
        total_movement = 0.0
        
        for i in range(min_len):
            curr = current_positions[i]
            prev = previous_positions[i] if i < len(previous_positions) else previous_positions[-1]
            
            distance = np.sqrt(
                (curr['x'] - prev['x']) ** 2 + 
                (curr['y'] - prev['y']) ** 2
            )
            
            max_distance = np.sqrt(self.room_width ** 2 + self.room_height ** 2)
            total_movement += distance / max_distance
        
        avg_movement = total_movement / min_len if min_len > 0 else 0
        
        return float(np.clip(avg_movement * 5, 0.0, 1.0))

    def _smooth_activity(self, current_activity: float, alpha: float = 0.3) -> float:
        if not self._occupancy_history:
            return current_activity
        
        previous = self._occupancy_history[-1].get('activity_intensity', current_activity)
        smoothed = alpha * current_activity + (1 - alpha) * previous
        
        return smoothed

    def calibrate(self, background_temp: float, background_noise: float):
        self._background_temp = background_temp
        self._background_noise = background_noise
        self._calibrated = True
        logger.info(f"Detector calibrated: temp={background_temp}°C, noise={background_noise}dB")

    def get_occupancy_history(self, last_n: int = 10) -> List[Dict]:
        return self._occupancy_history[-last_n:]

    def get_average_occupancy(self, window: int = 30) -> Dict[str, float]:
        if not self._occupancy_history:
            return {'count': 0.0, 'activity': 0.0}
        
        recent = self._occupancy_history[-min(window, len(self._occupancy_history)):]
        
        return {
            'count': np.mean([h['person_count'] for h in recent]),
            'activity': np.mean([h['activity_intensity'] for h in recent])
        }
