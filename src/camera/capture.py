"""
Threaded Camera Capture Module
==============================
High-performance, threaded video capture with buffer management.
Ensures consistent FPS by decoupling capture from processing.
"""

import cv2
import numpy as np
from threading import Thread, Lock
from queue import Queue
from typing import Optional, Tuple
import time
from dataclasses import dataclass

from ..config import CameraConfig, CONFIG


@dataclass
class FrameData:
    """Container for captured frame data with metadata."""
    frame: np.ndarray
    timestamp: float
    frame_id: int
    width: int
    height: int


class ThreadedCamera:
    """
    High-performance threaded camera capture.
    
    Features:
    - Separate capture thread for consistent FPS
    - Frame buffering to prevent blocking
    - Automatic reconnection on failure
    - FPS monitoring and statistics
    """
    
    def __init__(self, config: Optional[CameraConfig] = None):
        """
        Initialize threaded camera.
        
        Args:
            config: Camera configuration, uses global CONFIG if None
        """
        self.config = config or CONFIG.camera
        
        # Capture state
        self._cap: Optional[cv2.VideoCapture] = None
        self._running = False
        self._thread: Optional[Thread] = None
        self._lock = Lock()
        
        # Frame management
        self._frame_queue: Queue = Queue(maxsize=self.config.buffer_size)
        self._current_frame: Optional[FrameData] = None
        self._frame_id = 0
        
        # Performance metrics
        self._fps_history: list = []
        self._last_frame_time = 0.0
        self._start_time = 0.0
        
    def start(self) -> bool:
        """
        Start the camera capture thread.
        
        Returns:
            True if started successfully, False otherwise
        """
        if self._running:
            return True
            
        # Initialize capture
        self._cap = cv2.VideoCapture(self.config.device_id)
        
        if not self._cap.isOpened():
            print(f"[Camera] Failed to open device {self.config.device_id}")
            return False
        
        # Configure capture properties
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.config.fps)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, self.config.buffer_size)
        
        # Get actual properties
        actual_width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self._cap.get(cv2.CAP_PROP_FPS)
        
        print(f"[Camera] Initialized: {actual_width}x{actual_height} @ {actual_fps:.1f} FPS")
        
        self._running = True
        self._start_time = time.time()
        
        if self.config.use_threading:
            self._thread = Thread(target=self._capture_loop, daemon=True)
            self._thread.start()
            print("[Camera] Capture thread started")
        
        return True
    
    def stop(self) -> None:
        """Stop the camera capture and release resources."""
        self._running = False
        
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        
        # Clear queue
        while not self._frame_queue.empty():
            try:
                self._frame_queue.get_nowait()
            except:
                break
        
        print("[Camera] Stopped")
    
    def _capture_loop(self) -> None:
        """Main capture loop running in separate thread."""
        while self._running:
            ret, frame = self._cap.read()
            
            if not ret or frame is None:
                print("[Camera] Capture failed, attempting reconnect...")
                time.sleep(0.5)
                self._reconnect()
                continue
            
            # Process frame
            if self.config.flip_horizontal:
                frame = cv2.flip(frame, 1)
            
            # Create frame data
            current_time = time.time()
            frame_data = FrameData(
                frame=frame,
                timestamp=current_time,
                frame_id=self._frame_id,
                width=frame.shape[1],
                height=frame.shape[0]
            )
            
            # Update FPS metrics
            if self._last_frame_time > 0:
                fps = 1.0 / (current_time - self._last_frame_time)
                self._fps_history.append(fps)
                if len(self._fps_history) > 30:
                    self._fps_history.pop(0)
            
            self._last_frame_time = current_time
            self._frame_id += 1
            
            # Update current frame (thread-safe)
            with self._lock:
                self._current_frame = frame_data
            
            # Add to queue (non-blocking)
            if not self._frame_queue.full():
                try:
                    self._frame_queue.put_nowait(frame_data)
                except:
                    pass
    
    def _reconnect(self) -> bool:
        """Attempt to reconnect to the camera."""
        if self._cap is not None:
            self._cap.release()
        
        self._cap = cv2.VideoCapture(self.config.device_id)
        
        if self._cap.isOpened():
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
            self._cap.set(cv2.CAP_PROP_FPS, self.config.fps)
            print("[Camera] Reconnected successfully")
            return True
        
        return False
    
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read the latest frame (non-blocking).
        
        Returns:
            Tuple of (success, frame)
        """
        if not self._running:
            return False, None
        
        if self.config.use_threading:
            with self._lock:
                if self._current_frame is not None:
                    return True, self._current_frame.frame.copy()
                return False, None
        else:
            # Direct capture for non-threaded mode
            ret, frame = self._cap.read()
            if ret and self.config.flip_horizontal:
                frame = cv2.flip(frame, 1)
            return ret, frame
    
    def read_frame_data(self) -> Optional[FrameData]:
        """
        Read the latest frame with metadata.
        
        Returns:
            FrameData object or None if no frame available
        """
        if not self._running:
            return None
        
        with self._lock:
            if self._current_frame is not None:
                return FrameData(
                    frame=self._current_frame.frame.copy(),
                    timestamp=self._current_frame.timestamp,
                    frame_id=self._current_frame.frame_id,
                    width=self._current_frame.width,
                    height=self._current_frame.height
                )
        return None
    
    @property
    def fps(self) -> float:
        """Get current FPS."""
        if len(self._fps_history) > 0:
            return sum(self._fps_history) / len(self._fps_history)
        return 0.0
    
    @property
    def is_running(self) -> bool:
        """Check if camera is running."""
        return self._running
    
    @property
    def resolution(self) -> Tuple[int, int]:
        """Get actual camera resolution."""
        if self._cap is not None and self._cap.isOpened():
            return (
                int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            )
        return (self.config.width, self.config.height)
    
    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()
        return False


class CameraCalibration:
    """
    Camera calibration utilities for lens distortion correction.
    """
    
    def __init__(self):
        self.camera_matrix: Optional[np.ndarray] = None
        self.dist_coeffs: Optional[np.ndarray] = None
        self._calibrated = False
    
    def calibrate(self, images: list, pattern_size: Tuple[int, int] = (9, 6)) -> bool:
        """
        Calibrate camera using checkerboard pattern images.
        
        Args:
            images: List of calibration images
            pattern_size: Checkerboard inner corners (cols, rows)
            
        Returns:
            True if calibration successful
        """
        obj_points = []  # 3D points in real world
        img_points = []  # 2D points in image plane
        
        # Prepare object points
        objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
        
        for img in images:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
            
            ret, corners = cv2.findChessboardCorners(gray, pattern_size, None)
            
            if ret:
                obj_points.append(objp)
                corners2 = cv2.cornerSubPix(
                    gray, corners, (11, 11), (-1, -1),
                    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                )
                img_points.append(corners2)
        
        if len(obj_points) < 3:
            print("[Calibration] Not enough valid images")
            return False
        
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
            obj_points, img_points, gray.shape[::-1], None, None
        )
        
        if ret:
            self.camera_matrix = mtx
            self.dist_coeffs = dist
            self._calibrated = True
            print(f"[Calibration] Success! RMS error: {ret:.4f}")
            return True
        
        return False
    
    def undistort(self, frame: np.ndarray) -> np.ndarray:
        """
        Remove lens distortion from frame.
        
        Args:
            frame: Input frame
            
        Returns:
            Undistorted frame
        """
        if not self._calibrated:
            return frame
        
        return cv2.undistort(frame, self.camera_matrix, self.dist_coeffs)
    
    def save(self, path: str) -> None:
        """Save calibration data to file."""
        if self._calibrated:
            np.savez(path, 
                    camera_matrix=self.camera_matrix,
                    dist_coeffs=self.dist_coeffs)
    
    def load(self, path: str) -> bool:
        """Load calibration data from file."""
        try:
            data = np.load(path)
            self.camera_matrix = data['camera_matrix']
            self.dist_coeffs = data['dist_coeffs']
            self._calibrated = True
            return True
        except Exception as e:
            print(f"[Calibration] Failed to load: {e}")
            return False
