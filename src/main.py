"""
Real-Time 3D Hand Gesture Recognition & Interaction Engine
==========================================================

Main entry point for the desktop application.

Features:
- Real-time hand tracking via webcam
- Gesture recognition (7+ gestures)
- 3D hand visualization
- Visual effects
- ML-based classification

Controls:
    Q - Quit
    D - Toggle debug mode
    3 - Toggle 3D view
    E - Toggle effects
    R - Start/stop recording
    L - Toggle landmarks
    S - Save screenshot

Author: Advanced Computer Vision Engineer
"""

import cv2
import numpy as np
import time
import argparse
from typing import Dict, Optional

# Local imports
from src.config import CONFIG, GestureType
from src.camera import ThreadedCamera
from src.hand_tracking import HandTracker, HandData
from src.gesture_engine import GestureEngine, GestureResult
from src.effects import EffectsManager
from src.ui import UIOverlay, ControlsOverlay
from src.ml_model import DatasetGenerator, GesturePredictor
from src.utils import save_screenshot, Timer, Logger

# Optional 3D rendering (requires PyOpenGL)
try:
    from src.rendering_3d import Renderer3D, OPENGL_AVAILABLE
except ImportError:
    OPENGL_AVAILABLE = False
    Renderer3D = None


class HandGestureApp:
    """
    Main application class for the Hand Gesture Recognition Engine.
    
    Orchestrates all subsystems:
    - Camera capture
    - Hand tracking
    - Gesture recognition
    - Visual effects
    - UI overlay
    - 3D rendering (optional)
    """
    
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.logger = Logger("App", level=CONFIG.log_level)
        
        # State
        self.running = False
        self.show_3d = args.enable_3d and OPENGL_AVAILABLE
        self.effects_enabled = args.enable_effects
        self.recording = False
        self.show_controls = True
        
        # Performance tracking
        self.timers = {
            'capture': Timer("Capture"),
            'tracking': Timer("Tracking"),
            'gesture': Timer("Gesture"),
            'render': Timer("Render"),
        }
        
        # Initialize subsystems
        self._init_camera()
        self._init_tracking()
        self._init_gesture()
        self._init_effects()
        self._init_ui()
        self._init_ml()
        
        # Initialize 3D (None if not used)
        self.renderer_3d = None
        if self.show_3d:
            self._init_3d()
        
        self.logger.info("Application initialized")
    
    def _init_camera(self):
        """Initialize camera capture."""
        self.camera = ThreadedCamera(CONFIG.camera)
        self.logger.info("Camera initialized")
    
    def _init_tracking(self):
        """Initialize hand tracking."""
        self.tracker = HandTracker(CONFIG.mediapipe)
        self.logger.info("Hand tracker initialized")
    
    def _init_gesture(self):
        """Initialize gesture recognition."""
        self.gesture_engine = GestureEngine(CONFIG.gesture)
        self.gesture_results: Dict[str, GestureResult] = {}
        self.logger.info("Gesture engine initialized")
    
    def _init_effects(self):
        """Initialize visual effects."""
        self.effects = EffectsManager(CONFIG.effects)
        self.effects.enabled = self.effects_enabled
        self.logger.info("Effects manager initialized")
    
    def _init_ui(self):
        """Initialize UI overlay."""
        self.ui = UIOverlay(CONFIG.ui)
        self.logger.info("UI overlay initialized")
    
    def _init_ml(self):
        """Initialize ML components."""
        self.dataset_generator = DatasetGenerator()
        
        # Try to load pre-trained model
        self.ml_predictor: Optional[GesturePredictor] = None
        try:
            self.ml_predictor = GesturePredictor(
                model_path=CONFIG.ml.model_path,
                use_lstm=CONFIG.ml.use_lstm
            )
            self.logger.info("ML model loaded")
        except Exception as e:
            self.logger.warning(f"ML model not loaded: {e}")
    
    def _init_3d(self):
        """Initialize 3D rendering."""
        if Renderer3D is None:
            self.renderer_3d = None
            return
        
        self.renderer_3d = Renderer3D(CONFIG.render)
        self.logger.info("3D renderer initialized")
    
    def run(self):
        """Main application loop."""
        self.running = True
        
        # Start camera
        if not self.camera.start():
            self.logger.error("Failed to start camera")
            return
        
        # Initialize 3D window if enabled
        if self.show_3d and self.renderer_3d:
            if not self.renderer_3d.initialize():
                self.logger.warning("Failed to initialize 3D renderer")
                self.show_3d = False
        
        # Create OpenCV window
        window_name = CONFIG.app_name
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, CONFIG.camera.width, CONFIG.camera.height)
        
        self.logger.info("Starting main loop")
        
        last_time = time.time()
        
        try:
            while self.running:
                current_time = time.time()
                dt = current_time - last_time
                last_time = current_time
                
                # Capture frame
                with self.timers['capture']:
                    ret, frame = self.camera.read()
                
                if not ret or frame is None:
                    continue
                
                # Track hands
                with self.timers['tracking']:
                    hands = self.tracker.process(frame)
                
                # Process gestures for each hand
                with self.timers['gesture']:
                    self.gesture_results.clear()
                    
                    for hand in hands:
                        result = self.gesture_engine.process(hand)
                        self.gesture_results[hand.handedness] = result
                        
                        # Update effects
                        if self.effects_enabled:
                            self.effects.set_gesture(
                                result.gesture,
                                hand.palm_center
                            )
                            self.effects.update(hand.palm_center)
                        
                        # Recording mode
                        if self.recording:
                            features = hand.to_feature_vector()
                            self.dataset_generator.add_frame(features)
                
                # Update 3D renderer
                if self.show_3d and self.renderer_3d:
                    for hand in hands:
                        self.renderer_3d.update_hand(hand, dt)
                
                # Render UI overlay
                with self.timers['render']:
                    extra_info = {
                        'Tracking': f"{self.tracker.avg_process_time:.1f}ms",
                        'Mode': '3D' if self.show_3d else '2D',
                        'Effects': 'ON' if self.effects_enabled else 'OFF',
                        'Recording': 'REC' if self.recording else '-',
                    }
                    
                    frame = self.ui.render(
                        frame,
                        hands=hands,
                        gestures=self.gesture_results,
                        extra_info=extra_info if self.ui.debug_mode else None
                    )
                    
                    # Draw controls hint
                    if self.show_controls:
                        ControlsOverlay.draw(frame)
                
                # Show frame
                cv2.imshow(window_name, frame)
                
                # Render 3D window
                if self.show_3d and self.renderer_3d:
                    self.renderer_3d.render()
                    
                    if self.renderer_3d.should_close():
                        self.show_3d = False
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                self._handle_key(key, frame)
                
        except KeyboardInterrupt:
            self.logger.info("Interrupted by user")
        
        finally:
            self._cleanup()
    
    def _handle_key(self, key: int, frame: np.ndarray):
        """Handle keyboard input."""
        if key == 255:  # No key pressed
            return
        
        key_char = chr(key).lower()
        
        if key_char == CONFIG.keys.quit or key == 27:  # Q or ESC
            self.running = False
        
        elif key_char == CONFIG.keys.debug_mode:  # D
            debug = self.ui.toggle_debug()
            self.logger.info(f"Debug mode: {debug}")
        
        elif key_char == CONFIG.keys.toggle_3d:  # 3
            if OPENGL_AVAILABLE:
                self.show_3d = not self.show_3d
                if self.show_3d and self.renderer_3d:
                    self.renderer_3d.initialize()
                self.logger.info(f"3D mode: {self.show_3d}")
        
        elif key_char == CONFIG.keys.toggle_effects:  # E
            self.effects_enabled = not self.effects_enabled
            self.effects.enabled = self.effects_enabled
            self.logger.info(f"Effects: {self.effects_enabled}")
        
        elif key_char == CONFIG.keys.record_gesture:  # R
            self._toggle_recording()
        
        elif key_char == CONFIG.keys.toggle_landmarks:  # L
            landmarks = self.ui.toggle_landmarks()
            self.logger.info(f"Landmarks: {landmarks}")
        
        elif key_char == CONFIG.keys.save_frame:  # S
            save_screenshot(frame)
        
        elif key_char == CONFIG.keys.toggle_ui:  # U
            self.show_controls = not self.show_controls
    
    def _toggle_recording(self):
        """Toggle gesture recording mode."""
        if not self.recording:
            # Start recording - prompt for gesture type
            print("\nSelect gesture to record:")
            for i, g in enumerate(GestureType):
                if g != GestureType.UNKNOWN:
                    print(f"  {i}: {g.name}")
            
            try:
                choice = int(input("Enter number: "))
                gesture = list(GestureType)[choice]
                self.dataset_generator.start_recording(gesture)
                self.recording = True
                self.logger.info(f"Recording started for: {gesture.name}")
            except (ValueError, IndexError):
                self.logger.warning("Invalid selection")
        else:
            # Stop recording
            count = self.dataset_generator.stop_recording()
            self.recording = False
            self.logger.info(f"Recording stopped. Samples: {count}")
            
            # Save dataset
            self.dataset_generator.save()
    
    def _cleanup(self):
        """Clean up resources."""
        self.logger.info("Cleaning up...")
        
        self.camera.stop()
        self.tracker.close()
        
        if self.renderer_3d:
            self.renderer_3d.close()
        
        cv2.destroyAllWindows()
        
        self.logger.info("Application closed")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Real-Time 3D Hand Gesture Recognition Engine"
    )
    
    parser.add_argument(
        '--camera', '-c',
        type=int,
        default=0,
        help='Camera device ID (default: 0)'
    )
    
    parser.add_argument(
        '--width', '-w',
        type=int,
        default=1280,
        help='Camera width (default: 1280)'
    )
    
    parser.add_argument(
        '--height', '-ht',
        type=int,
        default=720,
        help='Camera height (default: 720)'
    )
    
    parser.add_argument(
        '--enable-3d',
        action='store_true',
        help='Enable 3D rendering (requires PyOpenGL)'
    )
    
    parser.add_argument(
        '--enable-effects',
        action='store_true',
        default=True,
        help='Enable visual effects (default: True)'
    )
    
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug mode'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        default='models/gesture_classifier.pth',
        help='Path to ML model file'
    )
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    
    # Update config with command line args
    CONFIG.camera.device_id = args.camera
    CONFIG.camera.width = args.width
    CONFIG.camera.height = args.height
    CONFIG.debug = args.debug
    CONFIG.ml.model_path = args.model
    
    if args.debug:
        CONFIG.log_level = "DEBUG"
        CONFIG.ui.show_debug_info = True
    
    print("""
    ╔═══════════════════════════════════════════════════════════╗
    ║   Real-Time 3D Hand Gesture Recognition Engine            ║
    ║   ─────────────────────────────────────────────           ║
    ║   Press Q to quit | D for debug | E for effects           ║
    ╚═══════════════════════════════════════════════════════════╝
    """)
    
    app = HandGestureApp(args)
    app.run()


if __name__ == "__main__":
    main()
