from typing import Dict, Any, List, Optional
import numpy as np
from datetime import datetime
from .base_sensor import BaseSensor


class AcousticSensor(BaseSensor):
    def __init__(self, sensor_id: str, update_interval: float = 0.1,
                 sample_rate: int = 44100, fft_size: int = 1024):
        super().__init__(sensor_id, "acoustic", update_interval)
        self.sample_rate = sample_rate
        self.fft_size = fft_size
        self._base_noise = 30.0
        self._activity_profiles = {
            'quiet': {'db': 30, 'freq_range': (100, 500), 'weight': 0.1},
            'walking': {'db': 45, 'freq_range': (200, 1500), 'weight': 0.3},
            'talking': {'db': 60, 'freq_range': (300, 3400), 'weight': 0.5},
            'shouting': {'db': 75, 'freq_range': (200, 8000), 'weight': 0.8},
            'equipment': {'db': 55, 'freq_range': (100, 10000), 'weight': 0.4}
        }

    async def read(self, activity_intensity: float = 0.0,
                   activity_type: str = 'quiet',
                   people_count: int = 0) -> Dict[str, Any]:
        activity_type = self._map_intensity_to_activity(activity_intensity, activity_type)
        
        db_level = self._calculate_sound_level(activity_type, people_count, activity_intensity)
        
        frequency_spectrum = self._generate_frequency_spectrum(activity_type, db_level)
        
        features = self._extract_audio_features(frequency_spectrum, db_level)
        
        self._last_value = {
            **self.get_metadata(),
            "sound_level_db": round(db_level, 1),
            "dominant_frequency_hz": float(features['dominant_freq']),
            "frequency_spectrum": frequency_spectrum.tolist(),
            "activity_type": activity_type,
            "audio_features": {
                "spectral_centroid": float(features['spectral_centroid']),
                "spectral_bandwidth": float(features['spectral_bandwidth']),
                "spectral_rolloff": float(features['spectral_rolloff']),
                "zero_crossing_rate": float(features['zero_crossing_rate']),
                "rms_energy": float(features['rms_energy'])
            },
            "activity_estimate": features['activity_estimate']
        }
        
        return self._last_value

    def _map_intensity_to_activity(self, intensity: float, default: str) -> str:
        if intensity < 0.1:
            return 'quiet'
        elif intensity < 0.3:
            return 'walking'
        elif intensity < 0.6:
            return 'talking'
        elif intensity < 0.85:
            return 'shouting'
        else:
            return 'equipment' if default == 'equipment' else 'shouting'

    def _calculate_sound_level(self, activity_type: str, 
                                people_count: int,
                                intensity: float) -> float:
        profile = self._activity_profiles.get(activity_type, self._activity_profiles['quiet'])
        
        base_db = profile['db']
        
        if people_count > 0:
            base_db += 10 * np.log10(people_count)
        
        base_db += intensity * 10
        
        return self.add_noise(base_db, 2.0)

    def _generate_frequency_spectrum(self, activity_type: str, db_level: float) -> np.ndarray:
        freq_bins = np.fft.fftfreq(self.fft_size, 1.0 / self.sample_rate)[:self.fft_size // 2]
        spectrum = np.zeros(len(freq_bins))
        
        profile = self._activity_profiles.get(activity_type, self._activity_profiles['quiet'])
        freq_min, freq_max = profile['freq_range']
        
        center_idx = np.argmin(np.abs(freq_bins - (freq_min + freq_max) / 2))
        
        sigma = (freq_max - freq_min) / 4
        x = np.arange(len(freq_bins))
        gaussian = np.exp(-(x - center_idx) ** 2 / (2 * (sigma * len(freq_bins) / self.sample_rate) ** 2))
        
        noise = np.random.normal(0, 0.05, len(freq_bins))
        
        spectrum = gaussian + noise
        
        spectrum = spectrum / np.max(spectrum) * (db_level / 100)
        
        return spectrum

    def _extract_audio_features(self, spectrum: np.ndarray, db_level: float) -> Dict[str, Any]:
        freq_bins = np.fft.fftfreq(self.fft_size, 1.0 / self.sample_rate)[:self.fft_size // 2]
        
        if np.sum(spectrum) == 0:
            return {
                'dominant_freq': 0,
                'spectral_centroid': 0,
                'spectral_bandwidth': 0,
                'spectral_rolloff': 0,
                'zero_crossing_rate': 0,
                'rms_energy': 0,
                'activity_estimate': 0.0
            }
        
        dominant_idx = np.argmax(spectrum)
        dominant_freq = freq_bins[dominant_idx]
        
        spectral_centroid = np.sum(freq_bins * spectrum) / np.sum(spectrum)
        
        spectral_bandwidth = np.sqrt(
            np.sum(((freq_bins - spectral_centroid) ** 2) * spectrum) / np.sum(spectrum)
        )
        
        cumulative = np.cumsum(spectrum)
        rolloff_idx = np.where(cumulative >= 0.85 * cumulative[-1])[0]
        spectral_rolloff = freq_bins[rolloff_idx[0]] if len(rolloff_idx) > 0 else 0
        
        rms_energy = np.sqrt(np.mean(spectrum ** 2))
        
        zcr_estimate = min(1.0, dominant_freq / 4000)
        
        activity_estimate = self._estimate_activity(db_level, spectral_centroid, rms_energy)
        
        return {
            'dominant_freq': dominant_freq,
            'spectral_centroid': spectral_centroid,
            'spectral_bandwidth': spectral_bandwidth,
            'spectral_rolloff': spectral_rolloff,
            'zero_crossing_rate': zcr_estimate,
            'rms_energy': rms_energy,
            'activity_estimate': activity_estimate
        }

    def _estimate_activity(self, db_level: float, 
                           spectral_centroid: float,
                           rms_energy: float) -> float:
        db_factor = np.clip((db_level - 30) / 50, 0.0, 1.0)
        freq_factor = np.clip(spectral_centroid / 2000, 0.0, 1.0)
        energy_factor = np.clip(rms_energy * 10, 0.0, 1.0)
        
        activity = 0.4 * db_factor + 0.3 * freq_factor + 0.3 * energy_factor
        
        return float(np.clip(activity, 0.0, 1.0))

    def detect_activity_change(self, current_features: Dict, 
                                previous_features: Dict,
                                threshold: float = 0.2) -> bool:
        if not previous_features:
            return True
        
        prev_activity = previous_features.get('activity_estimate', 0.0)
        curr_activity = current_features.get('activity_estimate', 0.0)
        
        return abs(curr_activity - prev_activity) > threshold
