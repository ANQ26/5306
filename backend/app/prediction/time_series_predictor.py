from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from datetime import datetime, timedelta
from collections import deque
import logging
import math

logger = logging.getLogger(__name__)


class TimeSeriesPredictor:
    def __init__(self, 
                 prediction_horizon: float = 300.0,
                 history_size: int = 100,
                 feature_count: int = 6):
        self.prediction_horizon = prediction_horizon
        self.history_size = history_size
        self.feature_count = feature_count
        
        self._histories: Dict[str, deque] = {
            'occupancy': deque(maxlen=history_size),
            'activity': deque(maxlen=history_size),
            'temperature': deque(maxlen=history_size),
            'humidity': deque(maxlen=history_size),
            'co2': deque(maxlen=history_size),
            'energy': deque(maxlen=history_size)
        }
        
        self._timestamps: deque = deque(maxlen=history_size)
        
        self._trend_factors: Dict[str, float] = {
            'occupancy': 0.0,
            'activity': 0.0,
            'temperature': 0.0,
            'humidity': 0.0,
            'co2': 0.0,
            'energy': 0.0
        }
        
        self._seasonal_patterns = self._initialize_seasonal_patterns()
        
        self._is_trained = False
        self._last_prediction: Optional[Dict] = None

    def _initialize_seasonal_patterns(self) -> Dict[str, Dict]:
        hourly_pattern = np.zeros(24)
        hourly_pattern[6:9] = 0.3
        hourly_pattern[9:12] = 0.8
        hourly_pattern[12:14] = 0.5
        hourly_pattern[14:17] = 0.9
        hourly_pattern[17:22] = 0.4
        hourly_pattern[22:24] = 0.1
        hourly_pattern[0:6] = 0.05
        
        weekday_multipliers = {
            0: 1.0,
            1: 1.1,
            2: 1.05,
            3: 1.0,
            4: 0.9,
            5: 0.3,
            6: 0.2
        }
        
        return {
            'hourly': hourly_pattern,
            'weekday': weekday_multipliers
        }

    def update_history(self, 
                       occupancy: int,
                       activity: float,
                       temperature: float,
                       humidity: float,
                       co2: float,
                       energy: float,
                       timestamp: Optional[datetime] = None):
        
        timestamp = timestamp or datetime.now()
        
        self._histories['occupancy'].append(occupancy)
        self._histories['activity'].append(activity)
        self._histories['temperature'].append(temperature)
        self._histories['humidity'].append(humidity)
        self._histories['co2'].append(co2)
        self._histories['energy'].append(energy)
        self._timestamps.append(timestamp)
        
        if len(self._histories['occupancy']) >= 10:
            self._update_trend_factors()
            self._is_trained = True

    def _update_trend_factors(self):
        for key in self._histories:
            history = list(self._histories[key])
            if len(history) >= 10:
                recent = history[-10:]
                older = history[-20:-10] if len(history) >= 20 else history[:10]
                
                recent_mean = np.mean(recent)
                older_mean = np.mean(older)
                
                if older_mean > 0:
                    trend = (recent_mean - older_mean) / older_mean
                else:
                    trend = 0.0
                
                self._trend_factors[key] = trend * 0.3 + self._trend_factors[key] * 0.7

    async def predict(self, 
                      prediction_type: str = 'all',
                      horizon_seconds: Optional[float] = None) -> Dict[str, Any]:
        
        horizon = horizon_seconds or self.prediction_horizon
        
        if not self._is_trained or len(self._histories['occupancy']) < 5:
            return self._generate_default_prediction(prediction_type, horizon)
        
        predictions = {}
        
        if prediction_type == 'all' or prediction_type == 'occupancy':
            predictions['occupancy'] = self._predict_occupancy(horizon)
        
        if prediction_type == 'all' or prediction_type == 'activity':
            predictions['activity'] = self._predict_activity(horizon)
        
        if prediction_type == 'all' or prediction_type == 'environment':
            predictions['temperature'] = self._predict_temperature(horizon)
            predictions['humidity'] = self._predict_humidity(horizon)
        
        if prediction_type == 'all' or prediction_type == 'energy':
            predictions['energy'] = self._predict_energy(horizon)
        
        result = {
            'predictions': predictions,
            'prediction_horizon_seconds': horizon,
            'prediction_type': prediction_type,
            'timestamp': datetime.now().isoformat(),
            'confidence': self._calculate_confidence()
        }
        
        self._last_prediction = result
        
        return result

    def _predict_occupancy(self, horizon: float) -> Dict[str, Any]:
        history = list(self._histories['occupancy'])
        
        if not history:
            return {'value': 0, 'confidence': 0.0}
        
        current = history[-1]
        recent_mean = np.mean(history[-min(10, len(history)):])
        
        seasonal_factor = self._get_seasonal_factor(horizon)
        
        trend = self._trend_factors['occupancy']
        horizon_factor = min(1.0, horizon / 3600.0)
        
        predicted = recent_mean * (1 + trend * horizon_factor) * seasonal_factor
        predicted = round(predicted)
        
        predicted = max(0, min(20, predicted))
        
        confidence = self._calculate_prediction_confidence('occupancy', horizon)
        
        return {
            'value': predicted,
            'confidence': confidence,
            'baseline': float(recent_mean),
            'trend_factor': float(trend),
            'seasonal_factor': float(seasonal_factor)
        }

    def _predict_activity(self, horizon: float) -> Dict[str, Any]:
        history = list(self._histories['activity'])
        
        if not history:
            return {'value': 0.0, 'confidence': 0.0}
        
        recent_mean = np.mean(history[-min(10, len(history)):])
        recent_std = np.std(history[-min(10, len(history)):])
        
        seasonal_factor = self._get_seasonal_factor(horizon)
        trend = self._trend_factors['activity']
        horizon_factor = min(1.0, horizon / 3600.0)
        
        predicted = recent_mean * (1 + trend * horizon_factor * 0.5) * seasonal_factor
        predicted = float(np.clip(predicted, 0.0, 1.0))
        
        confidence = self._calculate_prediction_confidence('activity', horizon)
        
        return {
            'value': predicted,
            'confidence': confidence,
            'baseline': float(recent_mean),
            'volatility': float(recent_std),
            'trend_factor': float(trend)
        }

    def _predict_temperature(self, horizon: float) -> Dict[str, Any]:
        history = list(self._histories['temperature'])
        
        if not history:
            return {'value': 24.0, 'confidence': 0.0}
        
        current = history[-1]
        recent_mean = np.mean(history[-min(20, len(history)):])
        
        time_offset = horizon / 3600.0
        daily_variation = 3.0 * np.sin((datetime.now().hour + time_offset - 8) * np.pi / 12)
        predicted_base = 24.0 + daily_variation
        
        trend = self._trend_factors['temperature']
        predicted = 0.7 * recent_mean + 0.3 * predicted_base
        predicted += trend * time_offset
        
        predicted = float(np.clip(predicted, 16.0, 32.0))
        
        confidence = self._calculate_prediction_confidence('temperature', horizon)
        
        return {
            'value': round(predicted, 1),
            'confidence': confidence,
            'baseline': float(recent_mean),
            'daily_variation': float(daily_variation)
        }

    def _predict_humidity(self, horizon: float) -> Dict[str, Any]:
        history = list(self._histories['humidity'])
        
        if not history:
            return {'value': 50.0, 'confidence': 0.0}
        
        recent_mean = np.mean(history[-min(20, len(history)):])
        
        time_offset = horizon / 3600.0
        daily_variation = -10.0 * np.sin((datetime.now().hour + time_offset - 14) * np.pi / 12)
        predicted_base = 50.0 + daily_variation
        
        predicted = 0.8 * recent_mean + 0.2 * predicted_base
        
        predicted = float(np.clip(predicted, 20.0, 80.0))
        
        confidence = self._calculate_prediction_confidence('humidity', horizon)
        
        return {
            'value': round(predicted, 1),
            'confidence': confidence,
            'baseline': float(recent_mean)
        }

    def _predict_energy(self, horizon: float) -> Dict[str, Any]:
        history = list(self._histories['energy'])
        
        if not history:
            return {'value': 0.0, 'confidence': 0.0}
        
        recent_mean = np.mean(history[-min(15, len(history)):])
        
        occupancy_pred = self._predict_occupancy(horizon)
        activity_pred = self._predict_activity(horizon)
        temp_pred = self._predict_temperature(horizon)
        
        occupancy_factor = (occupancy_pred['value'] / max(1, np.mean(list(self._histories['occupancy'])[-10:]))) if self._histories['occupancy'] else 1.0
        activity_factor = (activity_pred['value'] / max(0.1, np.mean(list(self._histories['activity'])[-10:]))) if self._histories['activity'] else 1.0
        
        temp_target = 24.0
        temp_deviation = abs(temp_pred['value'] - temp_target)
        temp_factor = 1.0 + temp_deviation * 0.1
        
        seasonal_factor = self._get_seasonal_factor(horizon)
        
        predicted = recent_mean * occupancy_factor * activity_factor * temp_factor * seasonal_factor
        
        confidence = self._calculate_prediction_confidence('energy', horizon)
        
        return {
            'value': round(predicted, 2),
            'confidence': confidence,
            'baseline': float(recent_mean),
            'factors': {
                'occupancy': float(occupancy_factor),
                'activity': float(activity_factor),
                'temperature': float(temp_factor),
                'seasonal': float(seasonal_factor)
            }
        }

    def _get_seasonal_factor(self, horizon: float) -> float:
        now = datetime.now()
        future_hour = (now.hour + (now.minute + horizon / 60) / 60) % 24
        
        hour_idx = int(future_hour)
        hour_frac = future_hour - hour_idx
        next_hour_idx = (hour_idx + 1) % 24
        
        hourly = self._seasonal_patterns['hourly']
        current_hourly = hourly[hour_idx] * (1 - hour_frac) + hourly[next_hour_idx] * hour_frac
        
        weekday = now.weekday()
        weekday_factor = self._seasonal_patterns['weekday'].get(weekday, 1.0)
        
        return float(current_hourly * weekday_factor + 0.1)

    def _calculate_prediction_confidence(self, feature: str, horizon: float) -> float:
        history_length = len(self._histories[feature])
        
        length_factor = min(1.0, history_length / 20.0)
        
        horizon_factor = max(0.3, 1.0 - horizon / 1800.0)
        
        recent = list(self._histories[feature])[-min(10, history_length):]
        if len(recent) > 1:
            std = np.std(recent)
            mean = np.mean(recent)
            if mean > 0:
                volatility_factor = max(0.5, 1.0 - std / mean)
            else:
                volatility_factor = 1.0
        else:
            volatility_factor = 0.5
        
        confidence = 0.4 * length_factor + 0.3 * horizon_factor + 0.3 * volatility_factor
        
        return float(np.clip(confidence, 0.0, 1.0))

    def _calculate_confidence(self) -> float:
        if not self._is_trained:
            return 0.0
        
        confidences = []
        for key in self._histories:
            if len(self._histories[key]) > 0:
                confidences.append(self._calculate_prediction_confidence(key, self.prediction_horizon))
        
        return float(np.mean(confidences)) if confidences else 0.0

    def _generate_default_prediction(self, prediction_type: str, horizon: float) -> Dict[str, Any]:
        defaults = {
            'occupancy': {'value': 0, 'confidence': 0.0},
            'activity': {'value': 0.0, 'confidence': 0.0},
            'temperature': {'value': 24.0, 'confidence': 0.0},
            'humidity': {'value': 50.0, 'confidence': 0.0},
            'energy': {'value': 0.0, 'confidence': 0.0}
        }
        
        if prediction_type == 'all':
            predictions = defaults
        else:
            predictions = {prediction_type: defaults.get(prediction_type, {'value': 0, 'confidence': 0.0})}
        
        return {
            'predictions': predictions,
            'prediction_horizon_seconds': horizon,
            'prediction_type': prediction_type,
            'timestamp': datetime.now().isoformat(),
            'confidence': 0.0,
            'note': 'Insufficient history data for accurate prediction'
        }

    def get_prediction_series(self, 
                               feature: str,
                               steps: int = 10,
                               step_interval: float = 60.0) -> List[Dict[str, Any]]:
        
        series = []
        base_time = datetime.now()
        
        for i in range(steps):
            horizon = (i + 1) * step_interval
            prediction = self._predict_single_feature(feature, horizon)
            
            series.append({
                'step': i + 1,
                'horizon_seconds': horizon,
                'predicted_time': (base_time + timedelta(seconds=horizon)).isoformat(),
                'value': prediction['value'],
                'confidence': prediction['confidence']
            })
        
        return series

    def _predict_single_feature(self, feature: str, horizon: float) -> Dict[str, Any]:
        predictors = {
            'occupancy': self._predict_occupancy,
            'activity': self._predict_activity,
            'temperature': self._predict_temperature,
            'humidity': self._predict_humidity,
            'energy': self._predict_energy,
            'co2': lambda h: {'value': 400.0, 'confidence': 0.5}
        }
        
        if feature in predictors:
            return predictors[feature](horizon)
        return {'value': 0, 'confidence': 0.0}
