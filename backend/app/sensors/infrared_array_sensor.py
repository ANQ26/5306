from typing import Dict, Any, List, Tuple
import numpy as np
from datetime import datetime
from .base_sensor import BaseSensor


class InfraredArraySensor(BaseSensor):
    def __init__(self, sensor_id: str, grid_size: Tuple[int, int] = (8, 8), 
                 update_interval: float = 0.1,
                 room_width: float = 10.0, room_height: float = 8.0):
        super().__init__(sensor_id, "infrared_array", update_interval)
        self.grid_size = grid_size
        self.room_width = room_width
        self.room_height = room_height
        self._base_temp = 24.0
        self._person_temp = 36.5
        self._person_sigma = 0.8

    async def read(self, people_positions: List[Dict[str, float]] = None,
                   background_temp: float = 24.0) -> Dict[str, Any]:
        people_positions = people_positions or []
        self._base_temp = background_temp
        
        grid = self._generate_thermal_grid(people_positions)
        
        hotspots = self._detect_hotspots(grid)
        
        self._last_value = {
            **self.get_metadata(),
            "grid_size": list(self.grid_size),
            "thermal_grid": grid.tolist(),
            "min_temp": float(np.min(grid)),
            "max_temp": float(np.max(grid)),
            "avg_temp": float(np.mean(grid)),
            "hotspots": hotspots,
            "detected_persons": len(hotspots)
        }
        
        return self._last_value

    def _generate_thermal_grid(self, people_positions: List[Dict[str, float]]) -> np.ndarray:
        rows, cols = self.grid_size
        grid = np.full((rows, cols), self._base_temp, dtype=np.float32)
        
        x_coords = np.linspace(0, self.room_width, cols)
        y_coords = np.linspace(0, self.room_height, rows)
        xx, yy = np.meshgrid(x_coords, y_coords)
        
        for person in people_positions:
            px = person.get('x', np.random.uniform(0, self.room_width))
            py = person.get('y', np.random.uniform(0, self.room_height))
            
            distance = np.sqrt((xx - px) ** 2 + (yy - py) ** 2)
            temp_increase = (self._person_temp - self._base_temp) * \
                            np.exp(-distance ** 2 / (2 * self._person_sigma ** 2))
            
            grid += temp_increase
        
        grid = self.add_noise(grid, 0.2)
        
        return np.clip(grid, self._base_temp - 2.0, self._person_temp + 1.0)

    def _detect_hotspots(self, grid: np.ndarray, temp_threshold: float = 2.0) -> List[Dict]:
        hotspots = []
        threshold = self._base_temp + temp_threshold
        
        rows, cols = grid.shape
        visited = np.zeros_like(grid, dtype=bool)
        
        for i in range(rows):
            for j in range(cols):
                if not visited[i, j] and grid[i, j] > threshold:
                    region_temp, region_coords = self._flood_fill(grid, i, j, threshold, visited)
                    
                    x_center = np.mean([c[1] for c in region_coords]) / (cols - 1) * self.room_width
                    y_center = np.mean([c[0] for c in region_coords]) / (rows - 1) * self.room_height
                    
                    hotspots.append({
                        "position": {"x": float(x_center), "y": float(y_center)},
                        "temperature": float(region_temp),
                        "size": len(region_coords),
                        "confidence": min(1.0, (region_temp - threshold) / 5.0 + 0.5)
                    })
        
        return hotspots

    def _flood_fill(self, grid: np.ndarray, start_i: int, start_j: int, 
                    threshold: float, visited: np.ndarray) -> Tuple[float, List[Tuple]]:
        rows, cols = grid.shape
        stack = [(start_i, start_j)]
        region_temp = 0.0
        region_coords = []
        
        while stack:
            i, j = stack.pop()
            if 0 <= i < rows and 0 <= j < cols and not visited[i, j] and grid[i, j] > threshold:
                visited[i, j] = True
                region_temp = max(region_temp, grid[i, j])
                region_coords.append((i, j))
                
                for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    stack.append((i + di, j + dj))
        
        return region_temp, region_coords

    def estimate_people_count(self, hotspots: List[Dict], 
                               min_confidence: float = 0.5) -> int:
        return len([h for h in hotspots if h.get('confidence', 0) >= min_confidence])

    def get_room_heatmap(self, high_res: bool = True) -> Dict[str, Any]:
        if 'thermal_grid' not in self._last_value:
            return {}
        
        grid = np.array(self._last_value['thermal_grid'])
        
        if high_res:
            from scipy.ndimage import zoom
            grid = zoom(grid, 4, order=3)
        
        return {
            "heatmap": grid.tolist(),
            "shape": list(grid.shape),
            "min_temp": float(np.min(grid)),
            "max_temp": float(np.max(grid))
        }
