"""
Configuration Settings Module
=============================
Central configuration for the Hand Gesture Recognition Engine.
All parameters are config-driven for easy tuning and experimentation.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
from enum import Enum, auto


class GestureType(Enum):
    """Enumeration of all supported gesture types."""
    UNKNOWN = auto()
    OPEN_PALM = auto()
    FIST = auto()
    OK_SIGN = auto()
    PEACE = auto()
    THUMBS_UP = auto()
    ROCK = auto()
    SHAKA = auto()


@dataclass
class CameraConfig:
    """Camera capture configuration."""
    device_id: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    buffer_size: int = 2
    flip_horizontal: bool = True
    use_threading: bool = True


@dataclass
class MediaPipeConfig:
    """MediaPipe Hands configuration."""
    static_image_mode: bool = False
    max_num_hands: int = 2
    model_complexity: int = 1  # 0=Lite, 1=Full
    min_detection_confidence: float = 0.7
    min_tracking_confidence: float = 0.5


@dataclass
class FilterConfig:
    """Landmark smoothing filter configuration."""
    use_kalman: bool = True
    use_ema: bool = True
    ema_alpha: float = 0.4  # Lower = smoother, higher = responsive
    kalman_process_noise: float = 0.01
    kalman_measurement_noise: float = 0.1
    temporal_window_size: int = 5  # Frames for temporal smoothing
    temporal_smoothing: bool = True  # Enable temporal smoothing across frames


@dataclass
class GestureConfig:
    """Gesture recognition configuration."""
    confidence_threshold: float = 0.50  # Lowered for better detection
    debounce_frames: int = 3  # Frames to hold gesture before confirming
    angle_tolerance: float = 15.0  # Degrees
    curl_threshold_bent: float = 0.45  # Finger considered bent above this (lowered)
    curl_threshold_straight: float = 0.35  # Finger considered straight below this (raised)
    temporal_smoothing: bool = True


@dataclass
class MLConfig:
    """Machine learning model configuration."""
    model_path: str = "models/gesture_classifier.pth"
    input_features: int = 63  # 21 landmarks * 3 (x, y, z)
    hidden_layers: List[int] = field(default_factory=lambda: [128, 64, 32])
    num_classes: int = 8  # Number of gesture types
    dropout_rate: float = 0.3
    learning_rate: float = 0.001
    batch_size: int = 32
    epochs: int = 100
    use_lstm: bool = False  # Use LSTM for temporal patterns
    sequence_length: int = 10  # LSTM sequence length


@dataclass
class RenderConfig:
    """3D rendering configuration."""
    window_width: int = 1280
    window_height: int = 720
    fov: float = 45.0
    near_plane: float = 0.1
    far_plane: float = 100.0
    background_color: Tuple[float, float, float, float] = (0.05, 0.05, 0.1, 1.0)
    
    # Hand rendering
    joint_radius: float = 0.02
    bone_radius: float = 0.01
    hand_scale: float = 1.0
    
    # Depth normalization
    depth_scale: float = 0.3
    use_relative_depth: bool = True
    
    # Animation
    interpolation_speed: float = 0.3
    smooth_rotations: bool = True


@dataclass
class EffectsConfig:
    """Visual effects configuration."""
    enabled: bool = True
    particle_count: int = 100
    glow_intensity: float = 1.5
    trail_length: int = 15
    bloom_threshold: float = 0.8
    bloom_intensity: float = 1.2
    
    # Gesture-specific colors (RGBA)
    gesture_colors: Dict[str, Tuple[float, float, float, float]] = field(
        default_factory=lambda: {
            "OPEN_PALM": (0.0, 0.8, 1.0, 1.0),      # Cyan energy wave
            "FIST": (1.0, 0.3, 0.1, 1.0),           # Orange compression
            "OK_SIGN": (1.0, 0.85, 0.0, 1.0),       # Golden ring
            "PEACE": (0.5, 0.0, 1.0, 1.0),          # Purple neon
            "THUMBS_UP": (0.0, 1.0, 0.3, 1.0),      # Green success
            "ROCK": (1.0, 0.0, 0.2, 1.0),           # Red lightning
            "SHAKA": (1.0, 0.5, 0.0, 1.0),          # Orange glow
        }
    )


@dataclass
class UIConfig:
    """UI overlay configuration."""
    show_fps: bool = True
    show_landmarks: bool = True
    show_bounding_box: bool = True
    show_gesture_label: bool = True
    show_confidence_bar: bool = True
    show_debug_info: bool = False
    show_depth_visualization: bool = False
    show_joint_angles: bool = False
    
    # UI colors
    text_color: Tuple[int, int, int] = (255, 255, 255)
    landmark_color: Tuple[int, int, int] = (0, 255, 128)
    connection_color: Tuple[int, int, int] = (0, 200, 100)
    bounding_box_color: Tuple[int, int, int] = (255, 200, 0)
    
    # Fonts and sizes
    font_scale: float = 0.7
    line_thickness: int = 2
    landmark_radius: int = 4


@dataclass
class KeyBindings:
    """Keyboard control bindings."""
    quit: str = 'q'
    debug_mode: str = 'd'
    toggle_3d: str = '3'
    toggle_effects: str = 'e'
    record_gesture: str = 'r'
    save_frame: str = 's'
    toggle_landmarks: str = 'l'
    toggle_ui: str = 'u'
    next_effect: str = 'n'
    reset_view: str = '0'


@dataclass
class AppConfig:
    """Main application configuration aggregating all configs."""
    camera: CameraConfig = field(default_factory=CameraConfig)
    mediapipe: MediaPipeConfig = field(default_factory=MediaPipeConfig)
    filter: FilterConfig = field(default_factory=FilterConfig)
    gesture: GestureConfig = field(default_factory=GestureConfig)
    ml: MLConfig = field(default_factory=MLConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    effects: EffectsConfig = field(default_factory=EffectsConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    keys: KeyBindings = field(default_factory=KeyBindings)
    
    # Application state
    app_name: str = "3D Hand Gesture Engine"
    version: str = "1.0.0"
    debug: bool = False
    log_level: str = "INFO"


# Global configuration instance
CONFIG = AppConfig()


def load_config_from_dict(config_dict: dict) -> AppConfig:
    """Load configuration from a dictionary (e.g., from JSON/YAML)."""
    config = AppConfig()
    
    for section_name, section_data in config_dict.items():
        if hasattr(config, section_name) and isinstance(section_data, dict):
            section = getattr(config, section_name)
            for key, value in section_data.items():
                if hasattr(section, key):
                    setattr(section, key, value)
    
    return config


def save_config_to_dict(config: AppConfig) -> dict:
    """Convert configuration to dictionary for serialization."""
    from dataclasses import asdict
    return asdict(config)
