"""
Hand Tracking Core Module
=========================
MediaPipe-based hand detection and landmark extraction with
advanced filtering (Kalman, EMA) for smooth, stable tracking.

Uses MediaPipe Tasks API (compatible with Python 3.13+)
"""

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from typing import Optional, List, Tuple, NamedTuple, Callable
from dataclasses import dataclass, field
from enum import Enum
import time
import os
import urllib.request

from ..config import CONFIG, MediaPipeConfig, FilterConfig

# Model download URL
HAND_LANDMARKER_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")


class HandLandmark(Enum):
    """MediaPipe hand landmark indices."""
    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_MCP = 5
    INDEX_PIP = 6
    INDEX_DIP = 7
    INDEX_TIP = 8
    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_DIP = 11
    MIDDLE_TIP = 12
    RING_MCP = 13
    RING_PIP = 14
    RING_DIP = 15
    RING_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20


# Hand skeleton connections for drawing
HAND_CONNECTIONS = [
    (HandLandmark.WRIST, HandLandmark.THUMB_CMC),
    (HandLandmark.THUMB_CMC, HandLandmark.THUMB_MCP),
    (HandLandmark.THUMB_MCP, HandLandmark.THUMB_IP),
    (HandLandmark.THUMB_IP, HandLandmark.THUMB_TIP),
    (HandLandmark.WRIST, HandLandmark.INDEX_MCP),
    (HandLandmark.INDEX_MCP, HandLandmark.INDEX_PIP),
    (HandLandmark.INDEX_PIP, HandLandmark.INDEX_DIP),
    (HandLandmark.INDEX_DIP, HandLandmark.INDEX_TIP),
    (HandLandmark.WRIST, HandLandmark.MIDDLE_MCP),
    (HandLandmark.MIDDLE_MCP, HandLandmark.MIDDLE_PIP),
    (HandLandmark.MIDDLE_PIP, HandLandmark.MIDDLE_DIP),
    (HandLandmark.MIDDLE_DIP, HandLandmark.MIDDLE_TIP),
    (HandLandmark.WRIST, HandLandmark.RING_MCP),
    (HandLandmark.RING_MCP, HandLandmark.RING_PIP),
    (HandLandmark.RING_PIP, HandLandmark.RING_DIP),
    (HandLandmark.RING_DIP, HandLandmark.RING_TIP),
    (HandLandmark.WRIST, HandLandmark.PINKY_MCP),
    (HandLandmark.PINKY_MCP, HandLandmark.PINKY_PIP),
    (HandLandmark.PINKY_PIP, HandLandmark.PINKY_DIP),
    (HandLandmark.PINKY_DIP, HandLandmark.PINKY_TIP),
    (HandLandmark.INDEX_MCP, HandLandmark.MIDDLE_MCP),
    (HandLandmark.MIDDLE_MCP, HandLandmark.RING_MCP),
    (HandLandmark.RING_MCP, HandLandmark.PINKY_MCP),
]


@dataclass
class Landmark3D:
    """3D landmark with normalized coordinates."""
    x: float
    y: float
    z: float
    visibility: float = 1.0
    
    def to_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z])
    
    @staticmethod
    def from_array(arr: np.ndarray) -> 'Landmark3D':
        return Landmark3D(x=arr[0], y=arr[1], z=arr[2])


@dataclass
class HandData:
    """
    Complete hand data container with landmarks, handedness, and metadata.
    """
    landmarks: List[Landmark3D]
    landmarks_world: List[Landmark3D]  # World coordinates
    handedness: str  # "Left" or "Right"
    confidence: float
    bounding_box: Tuple[int, int, int, int]  # x, y, width, height
    timestamp: float = 0.0
    
    @property
    def wrist(self) -> Landmark3D:
        return self.landmarks[HandLandmark.WRIST.value]
    
    @property
    def palm_center(self) -> np.ndarray:
        """Calculate palm center from MCP joints."""
        mcp_indices = [
            HandLandmark.INDEX_MCP.value,
            HandLandmark.MIDDLE_MCP.value,
            HandLandmark.RING_MCP.value,
            HandLandmark.PINKY_MCP.value
        ]
        center = np.mean([self.landmarks[i].to_array() for i in mcp_indices], axis=0)
        return center
    
    @property
    def palm_normal(self) -> np.ndarray:
        """Calculate palm normal vector for orientation."""
        # Use cross product of two palm vectors
        wrist = self.landmarks[HandLandmark.WRIST.value].to_array()
        index_mcp = self.landmarks[HandLandmark.INDEX_MCP.value].to_array()
        pinky_mcp = self.landmarks[HandLandmark.PINKY_MCP.value].to_array()
        
        v1 = index_mcp - wrist
        v2 = pinky_mcp - wrist
        
        normal = np.cross(v1, v2)
        norm = np.linalg.norm(normal)
        
        if norm > 1e-6:
            normal = normal / norm
        
        return normal
    
    def get_finger_tips(self) -> List[Landmark3D]:
        """Get all finger tip landmarks."""
        tips = [
            HandLandmark.THUMB_TIP,
            HandLandmark.INDEX_TIP,
            HandLandmark.MIDDLE_TIP,
            HandLandmark.RING_TIP,
            HandLandmark.PINKY_TIP
        ]
        return [self.landmarks[t.value] for t in tips]
    
    def to_feature_vector(self) -> np.ndarray:
        """Convert landmarks to flat feature vector for ML."""
        features = []
        for lm in self.landmarks:
            features.extend([lm.x, lm.y, lm.z])
        return np.array(features, dtype=np.float32)


class KalmanFilter1D:
    """
    1D Kalman filter for smooth landmark tracking.
    
    State model: position and velocity
    Measurement: position only
    """
    
    def __init__(self, process_noise: float = 0.01, measurement_noise: float = 0.1):
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        
        # State: [position, velocity]
        self.state = np.array([0.0, 0.0])
        
        # Covariance matrix
        self.P = np.eye(2) * 1000  # High initial uncertainty
        
        # State transition matrix
        self.F = np.array([[1, 1], [0, 1]])
        
        # Measurement matrix
        self.H = np.array([[1, 0]])
        
        # Process noise covariance
        self.Q = np.array([[0.25, 0.5], [0.5, 1]]) * process_noise
        
        # Measurement noise covariance
        self.R = np.array([[measurement_noise]])
        
        self._initialized = False
    
    def update(self, measurement: float) -> float:
        """
        Update filter with new measurement.
        
        Args:
            measurement: New observed position
            
        Returns:
            Filtered position estimate
        """
        if not self._initialized:
            self.state[0] = measurement
            self._initialized = True
            return measurement
        
        # Predict
        state_pred = self.F @ self.state
        P_pred = self.F @ self.P @ self.F.T + self.Q
        
        # Update
        y = measurement - self.H @ state_pred
        S = self.H @ P_pred @ self.H.T + self.R
        K = P_pred @ self.H.T @ np.linalg.inv(S)
        
        self.state = state_pred + K.flatten() * y
        self.P = (np.eye(2) - K @ self.H) @ P_pred
        
        return self.state[0]
    
    def reset(self):
        """Reset filter state."""
        self.state = np.array([0.0, 0.0])
        self.P = np.eye(2) * 1000
        self._initialized = False


class KalmanFilter3D:
    """3D Kalman filter for landmark position smoothing."""
    
    def __init__(self, process_noise: float = 0.01, measurement_noise: float = 0.1):
        self.x_filter = KalmanFilter1D(process_noise, measurement_noise)
        self.y_filter = KalmanFilter1D(process_noise, measurement_noise)
        self.z_filter = KalmanFilter1D(process_noise, measurement_noise)
    
    def update(self, point: np.ndarray) -> np.ndarray:
        """Update with 3D point, return filtered point."""
        return np.array([
            self.x_filter.update(point[0]),
            self.y_filter.update(point[1]),
            self.z_filter.update(point[2])
        ])
    
    def reset(self):
        """Reset all filters."""
        self.x_filter.reset()
        self.y_filter.reset()
        self.z_filter.reset()


class EMAFilter:
    """Exponential Moving Average filter for smooth tracking."""
    
    def __init__(self, alpha: float = 0.4):
        """
        Initialize EMA filter.
        
        Args:
            alpha: Smoothing factor (0-1). Lower = smoother, higher = responsive
        """
        self.alpha = alpha
        self._value: Optional[np.ndarray] = None
    
    def update(self, value: np.ndarray) -> np.ndarray:
        """Update filter with new value."""
        if self._value is None:
            self._value = value.copy()
        else:
            self._value = self.alpha * value + (1 - self.alpha) * self._value
        return self._value
    
    def reset(self):
        """Reset filter state."""
        self._value = None


class LandmarkFilter:
    """
    Combined Kalman + EMA filtering for landmark smoothing.
    Manages filters for all 21 hand landmarks.
    """
    
    def __init__(self, config: Optional[FilterConfig] = None):
        self.config = config or CONFIG.filter
        
        # Create filters for each landmark
        self._kalman_filters: List[KalmanFilter3D] = []
        self._ema_filters: List[EMAFilter] = []
        
        for _ in range(21):  # 21 landmarks
            self._kalman_filters.append(
                KalmanFilter3D(
                    self.config.kalman_process_noise,
                    self.config.kalman_measurement_noise
                )
            )
            self._ema_filters.append(EMAFilter(self.config.ema_alpha))
        
        # Temporal smoothing buffer
        self._history: List[List[Landmark3D]] = []
    
    def filter_landmarks(self, landmarks: List[Landmark3D]) -> List[Landmark3D]:
        """
        Apply filtering to landmark list.
        
        Args:
            landmarks: Raw landmark list
            
        Returns:
            Filtered landmark list
        """
        filtered = []
        
        for i, lm in enumerate(landmarks):
            point = lm.to_array()
            
            # Apply Kalman filter
            if self.config.use_kalman:
                point = self._kalman_filters[i].update(point)
            
            # Apply EMA filter
            if self.config.use_ema:
                point = self._ema_filters[i].update(point)
            
            filtered.append(Landmark3D(
                x=point[0],
                y=point[1],
                z=point[2],
                visibility=lm.visibility
            ))
        
        # Apply temporal smoothing if enabled
        if self.config.temporal_smoothing:
            self._history.append(filtered)
            if len(self._history) > self.config.temporal_window_size:
                self._history.pop(0)
            
            if len(self._history) >= 2:
                filtered = self._temporal_smooth(filtered)
        
        return filtered
    
    def _temporal_smooth(self, current: List[Landmark3D]) -> List[Landmark3D]:
        """Apply temporal smoothing across frame history."""
        smoothed = []
        
        for i in range(len(current)):
            # Weighted average of history
            total_weight = 0
            weighted_sum = np.zeros(3)
            
            for j, frame in enumerate(self._history):
                weight = (j + 1) / len(self._history)  # Linear weighting
                weighted_sum += weight * frame[i].to_array()
                total_weight += weight
            
            avg = weighted_sum / total_weight
            smoothed.append(Landmark3D(
                x=avg[0], y=avg[1], z=avg[2],
                visibility=current[i].visibility
            ))
        
        return smoothed
    
    def reset(self):
        """Reset all filters."""
        for kf in self._kalman_filters:
            kf.reset()
        for ef in self._ema_filters:
            ef.reset()
        self._history.clear()


def _download_model():
    """Download the hand landmarker model if not present."""
    if not os.path.exists(MODEL_PATH):
        print(f"[HandTracker] Downloading hand landmarker model...")
        try:
            # Try with SSL context that doesn't verify
            import ssl
            ssl_context = ssl.create_default_context()
            ssl_context.check_hostname = False
            ssl_context.verify_mode = ssl.CERT_NONE
            
            with urllib.request.urlopen(HAND_LANDMARKER_MODEL_URL, context=ssl_context) as response:
                with open(MODEL_PATH, 'wb') as f:
                    f.write(response.read())
            print(f"[HandTracker] Model downloaded to {MODEL_PATH}")
        except Exception as e:
            print(f"[HandTracker] Failed to download model: {e}")
            print("[HandTracker] Trying alternative download method with curl...")
            try:
                import subprocess
                subprocess.run([
                    'curl', '-L', '-o', MODEL_PATH, HAND_LANDMARKER_MODEL_URL
                ], check=True)
                print(f"[HandTracker] Model downloaded via curl")
            except Exception as e2:
                print(f"[HandTracker] Curl also failed: {e2}")
                raise RuntimeError(
                    f"Could not download hand landmarker model.\n"
                    f"Please download manually from:\n{HAND_LANDMARKER_MODEL_URL}\n"
                    f"And place it at: {MODEL_PATH}"
                )


class HandTracker:
    """
    Main hand tracking class using MediaPipe Tasks API.
    
    Features:
    - Single and dual hand tracking
    - 21 landmarks per hand
    - Kalman + EMA smoothing
    - Bounding box calculation
    - FPS-stable processing
    
    Compatible with Python 3.13+ using MediaPipe Tasks.
    """
    
    def __init__(self, config: Optional[MediaPipeConfig] = None):
        self.config = config or CONFIG.mediapipe
        
        # Download model if needed
        _download_model()
        
        # Set up options for HandLandmarker
        base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
        
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=self.config.max_num_hands,
            min_hand_detection_confidence=self.config.min_detection_confidence,
            min_hand_presence_confidence=self.config.min_tracking_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence
        )
        
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        
        # Filters for each possible hand
        self._filters = {
            "Left": LandmarkFilter(),
            "Right": LandmarkFilter()
        }
        
        # Performance tracking
        self._process_times: List[float] = []
        
        print(f"[HandTracker] Initialized with MediaPipe Tasks API")
    
    def process(self, frame: np.ndarray, apply_filter: bool = True) -> List[HandData]:
        """
        Process a frame and extract hand data.
        
        Args:
            frame: BGR image from camera
            apply_filter: Whether to apply landmark smoothing
            
        Returns:
            List of HandData for detected hands
        """
        start_time = time.time()
        
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Process with MediaPipe Tasks
        results = self._landmarker.detect(mp_image)
        
        hands: List[HandData] = []
        
        if results.hand_landmarks:
            for idx, (hand_landmarks, hand_world_landmarks) in enumerate(zip(
                results.hand_landmarks,
                results.hand_world_landmarks
            )):
                # Extract handedness
                handedness_info = results.handedness[idx][0]
                hand_label = handedness_info.category_name
                confidence = handedness_info.score
                
                # Extract landmarks
                landmarks = self._extract_landmarks_tasks(hand_landmarks, frame.shape)
                world_landmarks = self._extract_world_landmarks_tasks(hand_world_landmarks)
                
                # Apply filtering
                if apply_filter:
                    landmarks = self._filters[hand_label].filter_landmarks(landmarks)
                
                # Calculate bounding box
                bbox = self._calculate_bounding_box(landmarks, frame.shape)
                
                hand_data = HandData(
                    landmarks=landmarks,
                    landmarks_world=world_landmarks,
                    handedness=hand_label,
                    confidence=confidence,
                    bounding_box=bbox,
                    timestamp=time.time()
                )
                
                hands.append(hand_data)
        
        # Track processing time
        process_time = time.time() - start_time
        self._process_times.append(process_time)
        if len(self._process_times) > 30:
            self._process_times.pop(0)
        
        return hands
    
    def _extract_landmarks_tasks(
        self,
        hand_landmarks,
        frame_shape: Tuple[int, int, int]
    ) -> List[Landmark3D]:
        """Extract landmarks from MediaPipe Tasks format."""
        landmarks = []
        
        for lm in hand_landmarks:
            landmarks.append(Landmark3D(
                x=lm.x,  # Already normalized 0-1
                y=lm.y,
                z=lm.z,  # Relative depth
                visibility=lm.visibility if hasattr(lm, 'visibility') and lm.visibility else 1.0
            ))
        
        return landmarks
    
    def _extract_world_landmarks_tasks(self, hand_world_landmarks) -> List[Landmark3D]:
        """Extract world coordinate landmarks from Tasks format (in meters)."""
        landmarks = []
        
        for lm in hand_world_landmarks:
            landmarks.append(Landmark3D(
                x=lm.x,
                y=lm.y,
                z=lm.z,
                visibility=1.0
            ))
        
        return landmarks
    
    def _extract_landmarks(
        self,
        hand_landmarks,
        frame_shape: Tuple[int, int, int]
    ) -> List[Landmark3D]:
        """Extract landmarks with normalized coordinates."""
        landmarks = []
        h, w = frame_shape[:2]
        
        for lm in hand_landmarks.landmark:
            landmarks.append(Landmark3D(
                x=lm.x,  # Already normalized 0-1
                y=lm.y,
                z=lm.z,  # Relative depth
                visibility=lm.visibility if hasattr(lm, 'visibility') else 1.0
            ))
        
        return landmarks
    
    def _extract_world_landmarks(self, hand_world_landmarks) -> List[Landmark3D]:
        """Extract world coordinate landmarks (in meters)."""
        landmarks = []
        
        for lm in hand_world_landmarks.landmark:
            landmarks.append(Landmark3D(
                x=lm.x,
                y=lm.y,
                z=lm.z,
                visibility=1.0
            ))
        
        return landmarks
    
    def _calculate_bounding_box(
        self,
        landmarks: List[Landmark3D],
        frame_shape: Tuple[int, int, int]
    ) -> Tuple[int, int, int, int]:
        """Calculate bounding box from landmarks."""
        h, w = frame_shape[:2]
        
        x_coords = [lm.x * w for lm in landmarks]
        y_coords = [lm.y * h for lm in landmarks]
        
        padding = 20
        
        x_min = max(0, int(min(x_coords)) - padding)
        y_min = max(0, int(min(y_coords)) - padding)
        x_max = min(w, int(max(x_coords)) + padding)
        y_max = min(h, int(max(y_coords)) + padding)
        
        return (x_min, y_min, x_max - x_min, y_max - y_min)
    
    @property
    def avg_process_time(self) -> float:
        """Average processing time in milliseconds."""
        if self._process_times:
            return (sum(self._process_times) / len(self._process_times)) * 1000
        return 0.0
    
    def reset_filters(self):
        """Reset all landmark filters."""
        for filter in self._filters.values():
            filter.reset()
    
    def close(self):
        """Release resources."""
        self._landmarker.close()
        print("[HandTracker] Closed")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


# Utility functions for hand geometry calculations

def calculate_distance(p1: Landmark3D, p2: Landmark3D) -> float:
    """Calculate Euclidean distance between two landmarks."""
    return np.linalg.norm(p1.to_array() - p2.to_array())


def calculate_angle(p1: Landmark3D, p2: Landmark3D, p3: Landmark3D) -> float:
    """
    Calculate angle at p2 formed by p1-p2-p3.
    
    Args:
        p1, p2, p3: Three landmarks defining the angle
        
    Returns:
        Angle in degrees
    """
    v1 = p1.to_array() - p2.to_array()
    v2 = p3.to_array() - p2.to_array()
    
    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    cos_angle = np.clip(cos_angle, -1, 1)
    
    return np.degrees(np.arccos(cos_angle))


def calculate_finger_curl(hand: HandData, finger_tip: HandLandmark, 
                          finger_pip: HandLandmark, 
                          finger_mcp: HandLandmark) -> float:
    """
    Calculate finger curl ratio (0=straight, 1=fully bent).
    
    Uses the ratio of tip-to-mcp distance vs fully extended distance.
    """
    tip = hand.landmarks[finger_tip.value]
    pip = hand.landmarks[finger_pip.value]
    mcp = hand.landmarks[finger_mcp.value]
    
    # Current distance from tip to MCP
    current_dist = calculate_distance(tip, mcp)
    
    # Extended distance (tip to PIP + PIP to MCP)
    extended_dist = calculate_distance(tip, pip) + calculate_distance(pip, mcp)
    
    # Curl ratio
    curl = 1.0 - (current_dist / (extended_dist + 1e-6))
    
    return np.clip(curl, 0.0, 1.0)
