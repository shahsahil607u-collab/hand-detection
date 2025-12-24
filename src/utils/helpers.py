"""
Utility Functions
=================
Common utilities for the hand gesture recognition system.
"""

import cv2
import numpy as np
import json
import time
from pathlib import Path
from typing import Optional, Tuple, List
from datetime import datetime


def ensure_dir(path: str) -> Path:
    """Ensure directory exists, create if not."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_screenshot(frame: np.ndarray, directory: str = "screenshots") -> str:
    """
    Save a screenshot.
    
    Args:
        frame: Frame to save
        directory: Output directory
        
    Returns:
        Path to saved file
    """
    ensure_dir(directory)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"screenshot_{timestamp}.png"
    path = Path(directory) / filename
    cv2.imwrite(str(path), frame)
    print(f"[Screenshot] Saved: {path}")
    return str(path)


def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """
    Normalize landmarks to be translation and scale invariant.
    
    Args:
        landmarks: (21, 3) array of landmark positions
        
    Returns:
        Normalized landmarks
    """
    # Center at wrist
    centered = landmarks - landmarks[0]
    
    # Scale by distance from wrist to middle MCP
    scale = np.linalg.norm(centered[9])  # Middle MCP
    if scale > 1e-6:
        centered = centered / scale
    
    return centered


def landmarks_to_features(landmarks: np.ndarray) -> np.ndarray:
    """
    Convert landmarks to flat feature vector.
    
    Args:
        landmarks: (21, 3) array
        
    Returns:
        (63,) feature vector
    """
    normalized = normalize_landmarks(landmarks)
    return normalized.flatten()


def angle_between_vectors(v1: np.ndarray, v2: np.ndarray) -> float:
    """
    Calculate angle between two vectors in degrees.
    """
    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
    cos_angle = np.clip(cos_angle, -1, 1)
    return np.degrees(np.arccos(cos_angle))


def rotation_matrix_from_vectors(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """
    Calculate rotation matrix that rotates v1 to v2.
    """
    v1 = v1 / (np.linalg.norm(v1) + 1e-8)
    v2 = v2 / (np.linalg.norm(v2) + 1e-8)
    
    cross = np.cross(v1, v2)
    dot = np.dot(v1, v2)
    
    if np.linalg.norm(cross) < 1e-8:
        if dot > 0:
            return np.eye(3)
        else:
            # 180 degree rotation
            return -np.eye(3)
    
    skew = np.array([
        [0, -cross[2], cross[1]],
        [cross[2], 0, -cross[0]],
        [-cross[1], cross[0], 0]
    ])
    
    R = np.eye(3) + skew + skew @ skew * (1 / (1 + dot))
    return R


def lerp(a: float, b: float, t: float) -> float:
    """Linear interpolation."""
    return a + (b - a) * t


def smooth_value(current: float, target: float, speed: float, dt: float) -> float:
    """Smooth value transition."""
    return current + (target - current) * min(1.0, speed * dt)


class Timer:
    """Simple timer for performance measurement."""
    
    def __init__(self, name: str = "Timer"):
        self.name = name
        self.start_time = 0.0
        self.times: List[float] = []
    
    def start(self):
        self.start_time = time.perf_counter()
    
    def stop(self) -> float:
        elapsed = (time.perf_counter() - self.start_time) * 1000  # ms
        self.times.append(elapsed)
        if len(self.times) > 100:
            self.times.pop(0)
        return elapsed
    
    @property
    def avg_ms(self) -> float:
        return sum(self.times) / len(self.times) if self.times else 0.0
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, *args):
        self.stop()
        return False


class CircularBuffer:
    """Fixed-size circular buffer."""
    
    def __init__(self, size: int):
        self.size = size
        self.buffer: List = []
        self.index = 0
    
    def add(self, item):
        if len(self.buffer) < self.size:
            self.buffer.append(item)
        else:
            self.buffer[self.index] = item
            self.index = (self.index + 1) % self.size
    
    def get_all(self) -> List:
        return self.buffer.copy()
    
    def clear(self):
        self.buffer = []
        self.index = 0


def create_checkerboard(size: Tuple[int, int] = (640, 480),
                        square_size: int = 40) -> np.ndarray:
    """Create a checkerboard pattern for calibration."""
    img = np.zeros((*size[::-1], 3), dtype=np.uint8)
    
    for i in range(0, size[1], square_size):
        for j in range(0, size[0], square_size):
            if (i // square_size + j // square_size) % 2 == 0:
                img[i:i+square_size, j:j+square_size] = 255
    
    return img


def draw_3d_axes(frame: np.ndarray, origin: Tuple[int, int],
                 rotation: np.ndarray = None, length: int = 50):
    """Draw 3D coordinate axes on frame."""
    if rotation is None:
        rotation = np.eye(3)
    
    axes = np.array([
        [length, 0, 0],  # X - red
        [0, length, 0],  # Y - green
        [0, 0, length],  # Z - blue
    ])
    
    # Apply rotation
    axes_rotated = (rotation @ axes.T).T
    
    # Project to 2D (simple orthographic)
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]
    labels = ['X', 'Y', 'Z']
    
    for i, (axis, color, label) in enumerate(zip(axes_rotated, colors, labels)):
        end = (int(origin[0] + axis[0]), int(origin[1] - axis[1]))
        cv2.arrowedLine(frame, origin, end, color, 2, tipLength=0.2)
        cv2.putText(frame, label, (end[0] + 5, end[1]),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


class Logger:
    """Simple logger for debugging."""
    
    LEVELS = {'DEBUG': 0, 'INFO': 1, 'WARNING': 2, 'ERROR': 3}
    
    def __init__(self, name: str, level: str = 'INFO'):
        self.name = name
        self.level = self.LEVELS.get(level.upper(), 1)
    
    def _log(self, level: str, msg: str):
        if self.LEVELS.get(level, 0) >= self.level:
            timestamp = datetime.now().strftime("%H:%M:%S")
            print(f"[{timestamp}] [{level}] [{self.name}] {msg}")
    
    def debug(self, msg: str):
        self._log('DEBUG', msg)
    
    def info(self, msg: str):
        self._log('INFO', msg)
    
    def warning(self, msg: str):
        self._log('WARNING', msg)
    
    def error(self, msg: str):
        self._log('ERROR', msg)
