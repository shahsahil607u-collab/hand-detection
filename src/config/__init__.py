"""
Configuration Package
=====================
Exports all configuration classes and the global CONFIG instance.
"""

from .settings import (
    AppConfig,
    CameraConfig,
    MediaPipeConfig,
    FilterConfig,
    GestureConfig,
    MLConfig,
    RenderConfig,
    EffectsConfig,
    UIConfig,
    KeyBindings,
    GestureType,
    CONFIG,
    load_config_from_dict,
    save_config_to_dict,
)

__all__ = [
    'AppConfig',
    'CameraConfig',
    'MediaPipeConfig',
    'FilterConfig',
    'GestureConfig',
    'MLConfig',
    'RenderConfig',
    'EffectsConfig',
    'UIConfig',
    'KeyBindings',
    'GestureType',
    'CONFIG',
    'load_config_from_dict',
    'save_config_to_dict',
]
