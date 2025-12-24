"""
Hand Tracking Package
=====================
Exports hand tracking classes, filters, and geometry utilities.
"""

from .tracker import (
    HandTracker,
    HandData,
    HandLandmark,
    Landmark3D,
    HAND_CONNECTIONS,
    LandmarkFilter,
    KalmanFilter1D,
    KalmanFilter3D,
    EMAFilter,
    calculate_distance,
    calculate_angle,
    calculate_finger_curl,
)

__all__ = [
    'HandTracker',
    'HandData',
    'HandLandmark',
    'Landmark3D',
    'HAND_CONNECTIONS',
    'LandmarkFilter',
    'KalmanFilter1D',
    'KalmanFilter3D',
    'EMAFilter',
    'calculate_distance',
    'calculate_angle',
    'calculate_finger_curl',
]
