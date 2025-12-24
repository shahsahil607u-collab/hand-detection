"""
UI Overlay System
=================
OpenCV-based UI overlay for debugging, visualization,
and user feedback during hand gesture recognition.
"""

import cv2
import numpy as np
from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass
import time

from ..config import CONFIG, UIConfig, GestureType
from ..hand_tracking import HandData, HandLandmark, HAND_CONNECTIONS
from ..gesture_engine import GestureResult


@dataclass
class FPSCounter:
    """Tracks and calculates FPS."""
    history: List[float] = None
    max_history: int = 30
    
    def __post_init__(self):
        self.history = []
        self._last_time = time.time()
    
    def update(self) -> float:
        """Update and return current FPS."""
        current = time.time()
        dt = current - self._last_time
        self._last_time = current
        
        if dt > 0:
            fps = 1.0 / dt
            self.history.append(fps)
            if len(self.history) > self.max_history:
                self.history.pop(0)
        
        return self.fps
    
    @property
    def fps(self) -> float:
        if self.history:
            return sum(self.history) / len(self.history)
        return 0.0


class UIOverlay:
    """
    Main UI overlay rendering class.
    
    Features:
    - FPS counter
    - Hand landmarks visualization
    - Bounding boxes
    - Gesture labels with confidence
    - Debug overlays
    - Depth visualization
    """
    
    def __init__(self, config: Optional[UIConfig] = None):
        self.config = config or CONFIG.ui
        
        self.fps_counter = FPSCounter()
        
        # UI state
        self.debug_mode = self.config.show_debug_info
        self.show_landmarks = self.config.show_landmarks
        
        # Animation state
        self._confidence_smoothed: Dict[str, float] = {}
        
        # Colors
        self.colors = {
            'text': self.config.text_color,
            'landmark': self.config.landmark_color,
            'connection': self.config.connection_color,
            'bbox': self.config.bounding_box_color,
        }
        
        # Gesture colors for display
        self.gesture_colors = {
            GestureType.OPEN_PALM: (255, 200, 0),    # Cyan
            GestureType.FIST: (50, 100, 255),        # Orange
            GestureType.OK_SIGN: (0, 215, 255),      # Gold
            GestureType.PEACE: (255, 0, 128),        # Purple
            GestureType.THUMBS_UP: (100, 255, 100),  # Green
            GestureType.ROCK: (50, 50, 255),         # Red
            GestureType.SHAKA: (0, 165, 255),        # Orange
            GestureType.UNKNOWN: (128, 128, 128),    # Gray
        }
    
    def render(
        self,
        frame: np.ndarray,
        hands: List[HandData] = None,
        gestures: Dict[str, GestureResult] = None,
        extra_info: Dict = None
    ) -> np.ndarray:
        """
        Render all UI elements onto the frame.
        
        Args:
            frame: Input frame (will be modified in place)
            hands: List of detected hands
            gestures: Dict of gesture results per hand
            extra_info: Additional info to display
            
        Returns:
            Frame with UI overlay
        """
        # Update FPS
        fps = self.fps_counter.update()
        
        # Draw FPS
        if self.config.show_fps:
            self._draw_fps(frame, fps)
        
        # Draw hands
        if hands:
            for hand in hands:
                if self.config.show_landmarks:
                    self._draw_landmarks(frame, hand)
                
                if self.config.show_bounding_box:
                    self._draw_bounding_box(frame, hand)
                
                # Get gesture for this hand
                gesture = gestures.get(hand.handedness) if gestures else None
                
                if gesture and self.config.show_gesture_label:
                    self._draw_gesture_label(frame, hand, gesture)
                
                if gesture and self.config.show_confidence_bar:
                    self._draw_confidence_bar(frame, hand, gesture)
        
        # Debug overlays
        if self.debug_mode:
            self._draw_debug_info(frame, hands, gestures, extra_info)
        
        return frame
    
    def _draw_fps(self, frame: np.ndarray, fps: float):
        """Draw FPS counter."""
        text = f"FPS: {fps:.1f}"
        
        # Background
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 
                                     self.config.font_scale, 2)
        cv2.rectangle(frame, (10, 10), (20 + w, 20 + h + 10), (0, 0, 0), -1)
        
        # Text
        color = (0, 255, 0) if fps >= 25 else (0, 165, 255) if fps >= 15 else (0, 0, 255)
        cv2.putText(frame, text, (15, 25 + h // 2),
                   cv2.FONT_HERSHEY_SIMPLEX, self.config.font_scale,
                   color, 2, cv2.LINE_AA)
    
    def _draw_landmarks(self, frame: np.ndarray, hand: HandData):
        """Draw hand landmarks and connections."""
        h, w = frame.shape[:2]
        
        # Draw connections first (below landmarks)
        for conn in HAND_CONNECTIONS:
            start_idx = conn[0].value
            end_idx = conn[1].value
            
            start = hand.landmarks[start_idx]
            end = hand.landmarks[end_idx]
            
            start_pt = (int(start.x * w), int(start.y * h))
            end_pt = (int(end.x * w), int(end.y * h))
            
            cv2.line(frame, start_pt, end_pt, 
                    self.colors['connection'], self.config.line_thickness)
        
        # Draw landmarks
        for i, lm in enumerate(hand.landmarks):
            pt = (int(lm.x * w), int(lm.y * h))
            
            # Different colors for different landmark types
            if i == 0:
                color = (0, 0, 255)  # Wrist - red
            elif i in [4, 8, 12, 16, 20]:
                color = (0, 255, 0)  # Tips - green
            else:
                color = self.colors['landmark']
            
            cv2.circle(frame, pt, self.config.landmark_radius, color, -1)
            
            # Landmark index in debug mode
            if self.debug_mode:
                cv2.putText(frame, str(i), (pt[0] + 5, pt[1] - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
    
    def _draw_bounding_box(self, frame: np.ndarray, hand: HandData):
        """Draw bounding box around hand."""
        x, y, w, h = hand.bounding_box
        
        color = self.colors['bbox']
        
        # Corners style
        corner_len = 20
        thickness = 2
        
        # Top-left
        cv2.line(frame, (x, y), (x + corner_len, y), color, thickness)
        cv2.line(frame, (x, y), (x, y + corner_len), color, thickness)
        
        # Top-right
        cv2.line(frame, (x + w, y), (x + w - corner_len, y), color, thickness)
        cv2.line(frame, (x + w, y), (x + w, y + corner_len), color, thickness)
        
        # Bottom-left
        cv2.line(frame, (x, y + h), (x + corner_len, y + h), color, thickness)
        cv2.line(frame, (x, y + h), (x, y + h - corner_len), color, thickness)
        
        # Bottom-right
        cv2.line(frame, (x + w, y + h), (x + w - corner_len, y + h), color, thickness)
        cv2.line(frame, (x + w, y + h), (x + w, y + h - corner_len), color, thickness)
        
        # Handedness label
        label = hand.handedness
        cv2.putText(frame, label, (x, y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    
    def _draw_gesture_label(self, frame: np.ndarray, hand: HandData, gesture: GestureResult):
        """Draw gesture label with icon."""
        x, y, w, h = hand.bounding_box
        
        # Get color for gesture
        color = self.gesture_colors.get(gesture.gesture, (255, 255, 255))
        
        # Label text
        label = gesture.label
        conf_text = f"{gesture.confidence:.0%}"
        
        # Stability indicator
        stability = "●" if gesture.is_stable else "○"
        
        full_text = f"{stability} {label} {conf_text}"
        
        # Background
        (text_w, text_h), _ = cv2.getTextSize(full_text, cv2.FONT_HERSHEY_SIMPLEX,
                                               self.config.font_scale, 2)
        
        bg_y = y + h + 10
        cv2.rectangle(frame, (x, bg_y), (x + text_w + 20, bg_y + text_h + 20),
                     (0, 0, 0), -1)
        cv2.rectangle(frame, (x, bg_y), (x + text_w + 20, bg_y + text_h + 20),
                     color, 2)
        
        # Text
        cv2.putText(frame, full_text, (x + 10, bg_y + text_h + 10),
                   cv2.FONT_HERSHEY_SIMPLEX, self.config.font_scale,
                   color, 2, cv2.LINE_AA)
    
    def _draw_confidence_bar(self, frame: np.ndarray, hand: HandData, gesture: GestureResult):
        """Draw animated confidence bar."""
        x, y, w, h = hand.bounding_box
        
        # Smooth confidence
        hand_key = hand.handedness
        if hand_key not in self._confidence_smoothed:
            self._confidence_smoothed[hand_key] = 0.0
        
        target = gesture.confidence
        self._confidence_smoothed[hand_key] += (target - self._confidence_smoothed[hand_key]) * 0.2
        conf = self._confidence_smoothed[hand_key]
        
        # Bar dimensions
        bar_width = 150
        bar_height = 12
        bar_x = x
        bar_y = y + h + 50
        
        # Background
        cv2.rectangle(frame, (bar_x, bar_y), 
                     (bar_x + bar_width, bar_y + bar_height),
                     (50, 50, 50), -1)
        
        # Fill
        fill_width = int(bar_width * conf)
        color = self.gesture_colors.get(gesture.gesture, (255, 255, 255))
        cv2.rectangle(frame, (bar_x, bar_y),
                     (bar_x + fill_width, bar_y + bar_height),
                     color, -1)
        
        # Border
        cv2.rectangle(frame, (bar_x, bar_y),
                     (bar_x + bar_width, bar_y + bar_height),
                     (255, 255, 255), 1)
    
    def _draw_debug_info(
        self,
        frame: np.ndarray,
        hands: List[HandData],
        gestures: Dict[str, GestureResult],
        extra_info: Dict
    ):
        """Draw debug information panel."""
        h, w = frame.shape[:2]
        
        # Semi-transparent panel
        panel_width = 300
        overlay = frame.copy()
        cv2.rectangle(overlay, (w - panel_width, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Debug text
        y_offset = 30
        line_height = 25
        
        def draw_line(text: str, color=(255, 255, 255)):
            nonlocal y_offset
            cv2.putText(frame, text, (w - panel_width + 10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            y_offset += line_height
        
        draw_line("=== DEBUG INFO ===", (0, 255, 255))
        draw_line(f"Hands detected: {len(hands) if hands else 0}")
        
        if hands:
            for hand in hands:
                draw_line(f"--- {hand.handedness} Hand ---", (255, 200, 0))
                draw_line(f"  Confidence: {hand.confidence:.2%}")
                draw_line(f"  Landmarks: 21")
                
                if gestures and hand.handedness in gestures:
                    g = gestures[hand.handedness]
                    draw_line(f"  Gesture: {g.gesture.name}")
                    draw_line(f"  Raw conf: {g.raw_confidence:.2%}")
                    draw_line(f"  Stable: {g.is_stable}")
                    draw_line(f"  Hold: {g.hold_duration:.1f}s")
                    
                    # Feature values
                    if g.features:
                        draw_line("  --- Features ---", (200, 200, 200))
                        for key in ['thumb_curl', 'index_curl', 'middle_curl']:
                            if key in g.features:
                                draw_line(f"    {key}: {g.features[key]:.2f}")
        
        if extra_info:
            draw_line("--- Extra ---", (200, 200, 200))
            for key, value in extra_info.items():
                draw_line(f"  {key}: {value}")
    
    def toggle_debug(self):
        """Toggle debug mode."""
        self.debug_mode = not self.debug_mode
        return self.debug_mode
    
    def toggle_landmarks(self):
        """Toggle landmark display."""
        self.show_landmarks = not self.show_landmarks
        return self.show_landmarks


class ControlsOverlay:
    """Displays keyboard controls information."""
    
    CONTROLS = [
        ("Q", "Quit"),
        ("D", "Debug mode"),
        ("3", "Toggle 3D"),
        ("E", "Effects on/off"),
        ("R", "Record gesture"),
        ("L", "Landmarks on/off"),
        ("S", "Screenshot"),
    ]
    
    @staticmethod
    def draw(frame: np.ndarray, show: bool = True):
        """Draw controls overlay."""
        if not show:
            return frame
        
        h, w = frame.shape[:2]
        
        # Panel at bottom
        panel_height = 40
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - panel_height), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Controls text
        x_offset = 20
        for key, desc in ControlsOverlay.CONTROLS:
            text = f"[{key}] {desc}"
            cv2.putText(frame, text, (x_offset, h - 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
            x_offset += 140
        
        return frame
