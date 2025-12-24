"""
Gesture Recognition Engine
==========================
Advanced gesture classification using geometric features,
finger curl ratios, palm orientation, and temporal smoothing.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import deque
from enum import Enum
import time

from ..config import CONFIG, GestureConfig, GestureType
from ..hand_tracking import (
    HandData,
    HandLandmark,
    Landmark3D,
    calculate_distance,
    calculate_angle,
    calculate_finger_curl,
)


@dataclass
class GestureResult:
    """
    Result of gesture classification.
    """
    gesture: GestureType
    confidence: float
    raw_confidence: float  # Before temporal smoothing
    is_stable: bool  # True if gesture held for debounce period
    hold_duration: float  # How long gesture has been held
    features: Dict[str, float] = field(default_factory=dict)
    
    @property
    def label(self) -> str:
        """Human-readable gesture label."""
        labels = {
            GestureType.UNKNOWN: "Unknown",
            GestureType.OPEN_PALM: "OPEN PALM",
            GestureType.FIST: "FIST",
            GestureType.OK_SIGN: "OK SIGN",
            GestureType.PEACE: "PEACE",
            GestureType.THUMBS_UP: "THUMBS UP",
            GestureType.ROCK: "ROCK",
            GestureType.SHAKA: "SHAKA",
        }
        return labels.get(self.gesture, "Unknown")


@dataclass
class FingerState:
    """State of a single finger."""
    is_extended: bool
    is_bent: bool
    curl_ratio: float
    tip_angle: float  # Angle at DIP joint
    
    
class FeatureExtractor:
    """
    Extracts geometric features from hand landmarks for gesture recognition.
    
    Features include:
    - Finger curl ratios (5 fingers)
    - Finger extension states
    - Joint angles
    - Palm orientation vectors
    - Distance ratios
    - Thumb position relative to palm
    """
    
    # Finger landmark definitions
    FINGERS = {
        'thumb': (HandLandmark.THUMB_CMC, HandLandmark.THUMB_MCP, 
                  HandLandmark.THUMB_IP, HandLandmark.THUMB_TIP),
        'index': (HandLandmark.INDEX_MCP, HandLandmark.INDEX_PIP,
                  HandLandmark.INDEX_DIP, HandLandmark.INDEX_TIP),
        'middle': (HandLandmark.MIDDLE_MCP, HandLandmark.MIDDLE_PIP,
                   HandLandmark.MIDDLE_DIP, HandLandmark.MIDDLE_TIP),
        'ring': (HandLandmark.RING_MCP, HandLandmark.RING_PIP,
                 HandLandmark.RING_DIP, HandLandmark.RING_TIP),
        'pinky': (HandLandmark.PINKY_MCP, HandLandmark.PINKY_PIP,
                  HandLandmark.PINKY_DIP, HandLandmark.PINKY_TIP),
    }
    
    def __init__(self, config: Optional[GestureConfig] = None):
        self.config = config or CONFIG.gesture
    
    def extract_features(self, hand: HandData) -> Dict[str, float]:
        """
        Extract all gesture features from hand data.
        
        Args:
            hand: HandData object
            
        Returns:
            Dictionary of feature names to values
        """
        features = {}
        
        # Extract finger curl ratios
        curls = self.get_finger_curls(hand)
        for finger, curl in curls.items():
            features[f'{finger}_curl'] = curl
        
        # Extract finger states
        states = self.get_finger_states(hand)
        for finger, state in states.items():
            features[f'{finger}_extended'] = float(state.is_extended)
            features[f'{finger}_bent'] = float(state.is_bent)
            features[f'{finger}_angle'] = state.tip_angle
        
        # Palm orientation
        palm_normal = hand.palm_normal
        features['palm_normal_x'] = palm_normal[0]
        features['palm_normal_y'] = palm_normal[1]
        features['palm_normal_z'] = palm_normal[2]
        
        # Palm facing direction (up/down/forward/backward)
        features['palm_facing_up'] = float(palm_normal[1] < -0.5)
        features['palm_facing_down'] = float(palm_normal[1] > 0.5)
        features['palm_facing_camera'] = float(palm_normal[2] < -0.5)
        
        # Thumb-index distance (for OK sign)
        thumb_tip = hand.landmarks[HandLandmark.THUMB_TIP.value]
        index_tip = hand.landmarks[HandLandmark.INDEX_TIP.value]
        features['thumb_index_distance'] = calculate_distance(thumb_tip, index_tip)
        
        # Thumb position relative to palm center
        palm_center = hand.palm_center
        thumb_pos = hand.landmarks[HandLandmark.THUMB_TIP.value].to_array()
        features['thumb_palm_distance'] = np.linalg.norm(thumb_pos - palm_center)
        
        # Thumb direction (for thumbs up)
        thumb_tip_arr = thumb_tip.to_array()
        thumb_mcp = hand.landmarks[HandLandmark.THUMB_MCP.value].to_array()
        thumb_dir = thumb_tip_arr - thumb_mcp
        thumb_dir_norm = thumb_dir / (np.linalg.norm(thumb_dir) + 1e-6)
        features['thumb_pointing_up'] = float(thumb_dir_norm[1] < -0.7)
        features['thumb_dir_y'] = thumb_dir_norm[1]
        
        # Hand openness (average curl)
        avg_curl = np.mean(list(curls.values()))
        features['hand_openness'] = 1.0 - avg_curl
        
        # Finger spread (distance between fingertips)
        tips = hand.get_finger_tips()
        tip_distances = []
        for i in range(len(tips) - 1):
            tip_distances.append(calculate_distance(tips[i], tips[i+1]))
        features['finger_spread'] = np.mean(tip_distances) if tip_distances else 0
        
        # Wrist angle
        wrist = hand.landmarks[HandLandmark.WRIST.value].to_array()
        middle_mcp = hand.landmarks[HandLandmark.MIDDLE_MCP.value].to_array()
        middle_tip = hand.landmarks[HandLandmark.MIDDLE_TIP.value].to_array()
        
        wrist_to_mcp = middle_mcp - wrist
        mcp_to_tip = middle_tip - middle_mcp
        
        cos_wrist = np.dot(wrist_to_mcp, mcp_to_tip) / (
            np.linalg.norm(wrist_to_mcp) * np.linalg.norm(mcp_to_tip) + 1e-6
        )
        features['wrist_angle'] = np.degrees(np.arccos(np.clip(cos_wrist, -1, 1)))
        
        return features
    
    def get_finger_curls(self, hand: HandData) -> Dict[str, float]:
        """Calculate curl ratio for each finger."""
        curls = {}
        
        for finger, landmarks in self.FINGERS.items():
            if finger == 'thumb':
                # Thumb curl is calculated differently
                curls[finger] = self._calculate_thumb_curl(hand, landmarks)
            else:
                mcp, pip, dip, tip = landmarks
                curls[finger] = calculate_finger_curl(hand, tip, pip, mcp)
        
        return curls
    
    def _calculate_thumb_curl(self, hand: HandData, landmarks: tuple) -> float:
        """Calculate thumb curl using angle-based method."""
        cmc, mcp, ip, tip = landmarks
        
        # Use angle at MCP and IP joints
        mcp_angle = calculate_angle(
            hand.landmarks[cmc.value],
            hand.landmarks[mcp.value],
            hand.landmarks[ip.value]
        )
        
        ip_angle = calculate_angle(
            hand.landmarks[mcp.value],
            hand.landmarks[ip.value],
            hand.landmarks[tip.value]
        )
        
        # Normalize: straight thumb ~= 180 degrees, bent ~= 90 degrees
        curl = 1.0 - ((mcp_angle + ip_angle) / 360.0)
        
        return np.clip(curl, 0.0, 1.0)
    
    def get_finger_states(self, hand: HandData) -> Dict[str, FingerState]:
        """Determine extension state for each finger."""
        states = {}
        curls = self.get_finger_curls(hand)
        
        for finger, landmarks in self.FINGERS.items():
            curl = curls[finger]
            
            is_extended = curl < self.config.curl_threshold_straight
            is_bent = curl > self.config.curl_threshold_bent
            
            # Calculate tip angle (at DIP joint)
            if finger == 'thumb':
                dip_idx = landmarks[2].value  # IP for thumb
            else:
                dip_idx = landmarks[2].value  # DIP
            
            pip_idx = landmarks[1].value
            tip_idx = landmarks[3].value
            
            tip_angle = calculate_angle(
                hand.landmarks[pip_idx],
                hand.landmarks[dip_idx],
                hand.landmarks[tip_idx]
            )
            
            states[finger] = FingerState(
                is_extended=is_extended,
                is_bent=is_bent,
                curl_ratio=curl,
                tip_angle=tip_angle
            )
        
        return states


class GestureClassifier:
    """
    Rule-based gesture classifier with confidence scoring.
    
    Classifies gestures based on:
    - Finger extension patterns
    - Joint angles
    - Palm orientation
    - Relative distances
    """
    
    def __init__(self, config: Optional[GestureConfig] = None):
        self.config = config or CONFIG.gesture
        self.feature_extractor = FeatureExtractor(config)
        
        # Define gesture rules
        self._gesture_rules = {
            GestureType.OPEN_PALM: self._check_open_palm,
            GestureType.FIST: self._check_fist,
            GestureType.OK_SIGN: self._check_ok_sign,
            GestureType.PEACE: self._check_peace,
            GestureType.THUMBS_UP: self._check_thumbs_up,
            GestureType.ROCK: self._check_rock,
            GestureType.SHAKA: self._check_shaka,
        }
    
    def classify(self, hand: HandData) -> Tuple[GestureType, float, Dict[str, float]]:
        """
        Classify hand gesture.
        
        Args:
            hand: HandData object
            
        Returns:
            Tuple of (gesture_type, confidence, features)
        """
        features = self.feature_extractor.extract_features(hand)
        
        best_gesture = GestureType.UNKNOWN
        best_confidence = 0.0
        
        for gesture, check_func in self._gesture_rules.items():
            confidence = check_func(hand, features)
            
            if confidence > best_confidence:
                best_confidence = confidence
                best_gesture = gesture
        
        # Apply threshold
        if best_confidence < self.config.confidence_threshold:
            best_gesture = GestureType.UNKNOWN
        
        return best_gesture, best_confidence, features
    
    def _check_open_palm(self, hand: HandData, features: Dict[str, float]) -> float:
        """Check for open palm gesture (all fingers extended)."""
        extended_count = sum([
            features['thumb_extended'],
            features['index_extended'],
            features['middle_extended'],
            features['ring_extended'],
            features['pinky_extended']
        ])
        
        # At least 4 fingers should be extended for open palm
        if extended_count < 4:
            return 0.0
            
        fingers_score = extended_count / 5.0
        
        # Hand should be relatively open
        openness_score = features['hand_openness']
        
        # Give extra weight if all 5 are extended
        bonus = 0.1 if extended_count == 5 else 0.0
        
        return min(1.0, (fingers_score * 0.7 + openness_score * 0.3) + bonus)
    
    def _check_fist(self, hand: HandData, features: Dict[str, float]) -> float:
        """Check for fist gesture (all fingers curled)."""
        bent_count = sum([
            features['thumb_bent'],
            features['index_bent'],
            features['middle_bent'],
            features['ring_bent'],
            features['pinky_bent']
        ])
        
        # At least 4 fingers should be bent for fist
        if bent_count < 4:
            return 0.0
            
        fingers_score = bent_count / 5.0
        
        # Low openness (hand should be closed)
        openness_score = 1.0 - features['hand_openness']
        
        # Check if hand is actually closed
        if features['hand_openness'] > 0.5:
            return 0.0
        
        return (fingers_score * 0.6 + openness_score * 0.4)
    
    def _check_ok_sign(self, hand: HandData, features: Dict[str, float]) -> float:
        """Check for OK sign (thumb and index forming circle)."""
        # Thumb and index tips should be close (more lenient threshold)
        thumb_index_close = features['thumb_index_distance'] < 0.12
        
        # Other fingers should be somewhat extended
        other_extended_score = (
            features['middle_extended'] +
            features['ring_extended'] +
            features['pinky_extended']
        ) / 3.0
        
        if not thumb_index_close:
            return 0.0
        
        # Calculate confidence
        distance_score = 1.0 - (features['thumb_index_distance'] / 0.12)
        other_score = other_extended_score
        
        return (distance_score * 0.6 + other_score * 0.4)
    
    def _check_peace(self, hand: HandData, features: Dict[str, float]) -> float:
        """Check for peace sign (index and middle extended)."""
        # Index and middle should be extended
        index_ext = features['index_extended']
        middle_ext = features['middle_extended']
        
        # Ring and pinky should be bent
        ring_bent = features['ring_bent']
        pinky_bent = features['pinky_bent']
        
        # Basic check: at least index and middle should be extended
        if not (index_ext or features['index_curl'] < 0.4) or not (middle_ext or features['middle_curl'] < 0.4):
            return 0.0
        
        # Ring and pinky should be more curled than index/middle
        if features['ring_curl'] < features['index_curl'] or features['pinky_curl'] < features['middle_curl']:
            return 0.0
        
        # Calculate scores
        v_score = (1.0 - features['index_curl'] + 1.0 - features['middle_curl']) / 2.0
        bent_score = (features['ring_curl'] + features['pinky_curl']) / 2.0
        
        return (v_score * 0.5 + bent_score * 0.5)
    
    def _check_thumbs_up(self, hand: HandData, features: Dict[str, float]) -> float:
        """Check for thumbs up gesture."""
        # Thumb should be extended and pointing up
        thumb_dir_y = features['thumb_dir_y']
        
        # Other fingers should have higher curl than thumb
        other_curls = [
            features['index_curl'],
            features['middle_curl'],
            features['ring_curl'],
            features['pinky_curl']
        ]
        avg_other_curl = sum(other_curls) / 4.0
        
        # Thumb should be relatively straight
        thumb_curl = features['thumb_curl']
        
        # Check if thumb is more extended than others
        if thumb_curl > avg_other_curl:
            return 0.0
        
        # Thumb should be pointing somewhat upward (negative y means up)
        if thumb_dir_y > -0.3:
            return 0.0
        
        # Calculate confidence
        thumb_score = 1.0 - (thumb_dir_y + 1.0) / 2.0  # Higher when pointing up
        bent_score = avg_other_curl
        extension_diff = avg_other_curl - thumb_curl
        
        return (thumb_score * 0.4 + bent_score * 0.3 + extension_diff * 0.3)
    
    def _check_rock(self, hand: HandData, features: Dict[str, float]) -> float:
        """Check for rock sign (index and pinky extended, others bent)."""
        # Index and pinky extended
        horns = features['index_extended'] and features['pinky_extended']
        
        # Middle and ring bent
        middle_bent = features['middle_bent'] and features['ring_bent']
        
        if not horns:
            return 0.0
        
        # Calculate confidence
        horns_score = (features['index_extended'] + features['pinky_extended']) / 2.0
        bent_score = (features['middle_bent'] + features['ring_bent']) / 2.0
        
        return (horns_score * 0.5 + bent_score * 0.5)
    
    def _check_shaka(self, hand: HandData, features: Dict[str, float]) -> float:
        """Check for shaka sign (thumb and pinky extended)."""
        # Thumb and pinky extended
        shaka = features['thumb_extended'] and features['pinky_extended']
        
        # Index, middle, ring bent
        others_bent = (
            features['index_bent'] and
            features['middle_bent'] and
            features['ring_bent']
        )
        
        if not shaka:
            return 0.0
        
        # Calculate confidence
        extended_score = (features['thumb_extended'] + features['pinky_extended']) / 2.0
        bent_score = sum([
            features['index_bent'],
            features['middle_bent'],
            features['ring_bent']
        ]) / 3.0
        
        return (extended_score * 0.5 + bent_score * 0.5)


class GestureEngine:
    """
    Main gesture recognition engine with temporal smoothing and debouncing.
    
    Features:
    - Rule-based classification
    - Temporal confidence smoothing
    - Gesture debouncing for stability
    - History tracking
    """
    
    def __init__(self, config: Optional[GestureConfig] = None):
        self.config = config or CONFIG.gesture
        self.classifier = GestureClassifier(config)
        
        # Temporal smoothing
        self._confidence_history: Dict[str, deque] = {
            hand: deque(maxlen=10) for hand in ["Left", "Right"]
        }
        self._gesture_history: Dict[str, deque] = {
            hand: deque(maxlen=self.config.debounce_frames) 
            for hand in ["Left", "Right"]
        }
        
        # Debouncing state
        self._current_gesture: Dict[str, GestureType] = {
            "Left": GestureType.UNKNOWN,
            "Right": GestureType.UNKNOWN
        }
        self._gesture_start_time: Dict[str, float] = {
            "Left": 0.0,
            "Right": 0.0
        }
        self._last_stable_gesture: Dict[str, GestureType] = {
            "Left": GestureType.UNKNOWN,
            "Right": GestureType.UNKNOWN
        }
    
    def process(self, hand: HandData) -> GestureResult:
        """
        Process hand data and return gesture result.
        
        Args:
            hand: HandData object
            
        Returns:
            GestureResult with classified gesture
        """
        hand_key = hand.handedness
        
        # Classify gesture
        gesture, raw_confidence, features = self.classifier.classify(hand)
        
        # Update history
        self._confidence_history[hand_key].append(raw_confidence)
        self._gesture_history[hand_key].append(gesture)
        
        # Apply temporal smoothing
        smoothed_confidence = self._smooth_confidence(hand_key)
        
        # Apply debouncing
        is_stable, hold_duration = self._debounce_gesture(hand_key, gesture)
        
        # Update stable gesture if stable
        if is_stable:
            self._last_stable_gesture[hand_key] = gesture
        
        # Return current gesture (not just stable one) for immediate feedback
        return GestureResult(
            gesture=gesture,  # Always return the current detected gesture
            confidence=smoothed_confidence,
            raw_confidence=raw_confidence,
            is_stable=is_stable,
            hold_duration=hold_duration,
            features=features
        )
    
    def _smooth_confidence(self, hand_key: str) -> float:
        """Apply temporal smoothing to confidence values."""
        history = self._confidence_history[hand_key]
        
        if len(history) == 0:
            return 0.0
        
        # Weighted average (recent frames have higher weight)
        weights = np.linspace(0.5, 1.0, len(history))
        weighted_sum = sum(c * w for c, w in zip(history, weights))
        
        return weighted_sum / sum(weights)
    
    def _debounce_gesture(self, hand_key: str, gesture: GestureType) -> Tuple[bool, float]:
        """
        Apply debouncing to gesture detection.
        
        Returns:
            Tuple of (is_stable, hold_duration)
        """
        current_time = time.time()
        history = self._gesture_history[hand_key]
        
        # Check if gesture is consistent in history
        if len(history) >= self.config.debounce_frames:
            # All recent gestures should match
            consistent = all(g == gesture for g in list(history)[-self.config.debounce_frames:])
            
            if consistent and gesture != GestureType.UNKNOWN:
                # Gesture is stable
                if self._current_gesture[hand_key] != gesture:
                    # New stable gesture
                    self._current_gesture[hand_key] = gesture
                    self._gesture_start_time[hand_key] = current_time
                    self._last_stable_gesture[hand_key] = gesture
                
                hold_duration = current_time - self._gesture_start_time[hand_key]
                return True, hold_duration
        
        # Not stable yet
        if gesture != self._current_gesture[hand_key]:
            self._current_gesture[hand_key] = gesture
            self._gesture_start_time[hand_key] = current_time
        
        return False, 0.0
    
    def reset(self, hand_key: Optional[str] = None):
        """Reset gesture state."""
        hands = [hand_key] if hand_key else ["Left", "Right"]
        
        for hand in hands:
            self._confidence_history[hand].clear()
            self._gesture_history[hand].clear()
            self._current_gesture[hand] = GestureType.UNKNOWN
            self._gesture_start_time[hand] = 0.0
            self._last_stable_gesture[hand] = GestureType.UNKNOWN
    
    def get_gesture_counts(self, hand_key: str) -> Dict[GestureType, int]:
        """Get count of each gesture in recent history."""
        history = self._gesture_history[hand_key]
        counts = {}
        
        for gesture in GestureType:
            counts[gesture] = sum(1 for g in history if g == gesture)
        
        return counts
