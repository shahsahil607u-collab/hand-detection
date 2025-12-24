"""
3D Hand Rendering Engine
========================
OpenGL-based 3D hand reconstruction and rendering with
smooth animations, bone constraints, and depth normalization.
"""

import numpy as np
from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass, field
from enum import Enum
import math

# OpenGL imports
try:
    import OpenGL.GL as gl
    import OpenGL.GLU as glu
    from OpenGL.arrays import vbo
    OPENGL_AVAILABLE = True
except ImportError:
    OPENGL_AVAILABLE = False
    print("[Warning] PyOpenGL not available. Install with: pip install PyOpenGL PyOpenGL_accelerate")

try:
    import glfw
    GLFW_AVAILABLE = True
except ImportError:
    GLFW_AVAILABLE = False
    print("[Warning] GLFW not available. Install with: pip install glfw")

from ..config import CONFIG, RenderConfig
from ..hand_tracking import HandData, HandLandmark, Landmark3D, HAND_CONNECTIONS


@dataclass
class Transform3D:
    """3D transformation with position, rotation, and scale."""
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rotation: np.ndarray = field(default_factory=lambda: np.zeros(3))  # Euler angles
    scale: np.ndarray = field(default_factory=lambda: np.ones(3))
    
    def get_matrix(self) -> np.ndarray:
        """Get 4x4 transformation matrix."""
        # Scale matrix
        S = np.diag([*self.scale, 1.0])
        
        # Rotation matrices
        rx, ry, rz = np.radians(self.rotation)
        
        Rx = np.array([
            [1, 0, 0, 0],
            [0, np.cos(rx), -np.sin(rx), 0],
            [0, np.sin(rx), np.cos(rx), 0],
            [0, 0, 0, 1]
        ])
        
        Ry = np.array([
            [np.cos(ry), 0, np.sin(ry), 0],
            [0, 1, 0, 0],
            [-np.sin(ry), 0, np.cos(ry), 0],
            [0, 0, 0, 1]
        ])
        
        Rz = np.array([
            [np.cos(rz), -np.sin(rz), 0, 0],
            [np.sin(rz), np.cos(rz), 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        
        R = Rz @ Ry @ Rx
        
        # Translation matrix
        T = np.eye(4)
        T[:3, 3] = self.position
        
        return T @ R @ S


@dataclass
class Joint:
    """Represents a single joint in the hand skeleton."""
    index: int
    position: np.ndarray
    rotation: np.ndarray = field(default_factory=lambda: np.zeros(3))
    parent: Optional[int] = None
    children: List[int] = field(default_factory=list)
    
    # Animation interpolation
    target_position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))


@dataclass
class Bone:
    """Represents a bone connecting two joints."""
    start_joint: int
    end_joint: int
    length: float = 0.0
    color: Tuple[float, float, float, float] = (0.8, 0.8, 0.9, 1.0)


class Hand3D:
    """
    3D hand model with skeleton, joints, and animation.
    
    Features:
    - 21 joint skeleton
    - Bone length constraints
    - Smooth position interpolation
    - Rotation from landmarks
    """
    
    # Standard bone length ratios (relative to palm width)
    BONE_RATIOS = {
        (0, 1): 0.25,   # Wrist to Thumb CMC
        (1, 2): 0.35,   # Thumb CMC to MCP
        (2, 3): 0.28,   # Thumb MCP to IP
        (3, 4): 0.22,   # Thumb IP to TIP
        (0, 5): 0.45,   # Wrist to Index MCP
        (5, 6): 0.28,   # Index MCP to PIP
        (6, 7): 0.18,   # Index PIP to DIP
        (7, 8): 0.15,   # Index DIP to TIP
        (0, 9): 0.48,   # Wrist to Middle MCP
        (9, 10): 0.30,
        (10, 11): 0.20,
        (11, 12): 0.16,
        (0, 13): 0.45,  # Wrist to Ring MCP
        (13, 14): 0.28,
        (14, 15): 0.18,
        (15, 16): 0.14,
        (0, 17): 0.40,  # Wrist to Pinky MCP
        (17, 18): 0.22,
        (18, 19): 0.14,
        (19, 20): 0.12,
    }
    
    def __init__(self, handedness: str = "Right", config: Optional[RenderConfig] = None):
        self.handedness = handedness
        self.config = config or CONFIG.render
        
        # Initialize joints
        self.joints: List[Joint] = []
        self._init_skeleton()
        
        # Initialize bones
        self.bones: List[Bone] = []
        self._init_bones()
        
        # Animation state
        self._interpolation_speed = self.config.interpolation_speed
        self._last_update_time = 0.0
        
        # Palm reference
        self.palm_center = np.zeros(3)
        self.palm_normal = np.array([0, 0, 1])
        self.palm_width = 1.0
    
    def _init_skeleton(self):
        """Initialize the 21-joint skeleton structure."""
        # Define parent-child relationships
        parent_map = {
            0: None,  # Wrist
            1: 0, 2: 1, 3: 2, 4: 3,     # Thumb
            5: 0, 6: 5, 7: 6, 8: 7,     # Index
            9: 0, 10: 9, 11: 10, 12: 11,  # Middle
            13: 0, 14: 13, 15: 14, 16: 15,  # Ring
            17: 0, 18: 17, 19: 18, 20: 19,  # Pinky
        }
        
        for i in range(21):
            joint = Joint(
                index=i,
                position=np.zeros(3),
                parent=parent_map[i]
            )
            self.joints.append(joint)
        
        # Set up children references
        for joint in self.joints:
            if joint.parent is not None:
                self.joints[joint.parent].children.append(joint.index)
    
    def _init_bones(self):
        """Initialize bones from hand connections."""
        colors = {
            'thumb': (0.9, 0.7, 0.5, 1.0),
            'index': (0.5, 0.8, 0.9, 1.0),
            'middle': (0.7, 0.9, 0.5, 1.0),
            'ring': (0.9, 0.8, 0.5, 1.0),
            'pinky': (0.9, 0.5, 0.7, 1.0),
            'palm': (0.8, 0.8, 0.9, 1.0),
        }
        
        for conn in HAND_CONNECTIONS:
            start_idx = conn[0].value
            end_idx = conn[1].value
            
            # Determine finger for coloring
            if start_idx <= 4 or end_idx <= 4:
                color = colors['thumb']
            elif start_idx <= 8 or end_idx <= 8:
                color = colors['index']
            elif start_idx <= 12 or end_idx <= 12:
                color = colors['middle']
            elif start_idx <= 16 or end_idx <= 16:
                color = colors['ring']
            elif start_idx <= 20 or end_idx <= 20:
                color = colors['pinky']
            else:
                color = colors['palm']
            
            bone = Bone(
                start_joint=start_idx,
                end_joint=end_idx,
                color=color
            )
            self.bones.append(bone)
    
    def update_from_landmarks(self, hand_data: HandData, dt: float = 0.033):
        """
        Update joint positions from hand landmarks.
        
        Args:
            hand_data: HandData from tracking
            dt: Delta time for interpolation
        """
        # Convert landmarks to 3D positions
        for i, landmark in enumerate(hand_data.landmarks):
            target = self._landmark_to_3d(landmark, hand_data)
            self.joints[i].target_position = target
        
        # Update palm reference
        self.palm_center = hand_data.palm_center
        self.palm_normal = hand_data.palm_normal
        self._estimate_palm_width(hand_data)
        
        # Smooth interpolation
        if self.config.smooth_rotations:
            self._interpolate_positions(dt)
        else:
            # Direct update
            for joint in self.joints:
                joint.position = joint.target_position.copy()
        
        # Update bone lengths
        self._update_bone_lengths()
    
    def _landmark_to_3d(self, landmark: Landmark3D, hand_data: HandData) -> np.ndarray:
        """
        Convert 2D landmark to pseudo-3D position.
        
        Uses relative Z depth and normalizes based on palm width.
        """
        # Normalized coordinates (0-1) to centered (-0.5 to 0.5)
        x = (landmark.x - 0.5) * 2.0
        y = -(landmark.y - 0.5) * 2.0  # Flip Y for OpenGL
        
        # Depth from relative Z
        if self.config.use_relative_depth:
            # Normalize Z relative to wrist
            wrist_z = hand_data.landmarks_world[0].z
            z = (landmark.z - wrist_z) * self.config.depth_scale
        else:
            z = landmark.z * self.config.depth_scale
        
        return np.array([x, y, z]) * self.config.hand_scale
    
    def _estimate_palm_width(self, hand_data: HandData):
        """Estimate palm width from MCP joints."""
        index_mcp = hand_data.landmarks[HandLandmark.INDEX_MCP.value].to_array()
        pinky_mcp = hand_data.landmarks[HandLandmark.PINKY_MCP.value].to_array()
        self.palm_width = np.linalg.norm(index_mcp - pinky_mcp)
    
    def _interpolate_positions(self, dt: float):
        """Smooth interpolation of joint positions."""
        speed = self._interpolation_speed
        
        for joint in self.joints:
            # Exponential smoothing
            diff = joint.target_position - joint.position
            joint.position += diff * min(1.0, speed * dt * 60)
    
    def _update_bone_lengths(self):
        """Calculate actual bone lengths."""
        for bone in self.bones:
            start_pos = self.joints[bone.start_joint].position
            end_pos = self.joints[bone.end_joint].position
            bone.length = np.linalg.norm(end_pos - start_pos)
    
    def get_joint_positions(self) -> np.ndarray:
        """Get all joint positions as (21, 3) array."""
        return np.array([j.position for j in self.joints])
    
    def get_bone_data(self) -> List[Tuple[np.ndarray, np.ndarray, Tuple]]:
        """Get bone start, end, and color for rendering."""
        data = []
        for bone in self.bones:
            start = self.joints[bone.start_joint].position
            end = self.joints[bone.end_joint].position
            data.append((start.copy(), end.copy(), bone.color))
        return data


class HandRenderer:
    """
    OpenGL renderer for 3D hand visualization.
    
    Features:
    - Sphere joints
    - Cylinder bones
    - Smooth shading
    - Customizable colors
    """
    
    def __init__(self, config: Optional[RenderConfig] = None):
        self.config = config or CONFIG.render
        
        # Rendering parameters
        self.joint_radius = self.config.joint_radius
        self.bone_radius = self.config.bone_radius
        
        # Sphere approximation
        self._sphere_slices = 16
        self._sphere_stacks = 16
        
        # Cylinder approximation
        self._cylinder_slices = 12
        
        # Pre-computed geometry (will be created on first render)
        self._sphere_vertices = None
        self._sphere_normals = None
    
    def render_hand(self, hand: Hand3D, effects_enabled: bool = True):
        """Render a 3D hand model."""
        if not OPENGL_AVAILABLE:
            return
        
        gl.glPushMatrix()
        
        # Render bones
        for start, end, color in hand.get_bone_data():
            self._render_bone(start, end, color)
        
        # Render joints
        for joint in hand.joints:
            self._render_joint(joint.position, joint.index)
        
        gl.glPopMatrix()
    
    def _render_joint(self, position: np.ndarray, index: int):
        """Render a single joint as a sphere."""
        # Color based on joint type
        if index == 0:
            color = (0.9, 0.2, 0.2, 1.0)  # Wrist - red
        elif index in [4, 8, 12, 16, 20]:
            color = (0.2, 0.9, 0.4, 1.0)  # Tips - green
        else:
            color = (0.3, 0.6, 0.9, 1.0)  # Others - blue
        
        gl.glPushMatrix()
        gl.glTranslatef(*position)
        
        gl.glColor4f(*color)
        
        # Draw sphere using quadric
        quadric = glu.gluNewQuadric()
        glu.gluQuadricNormals(quadric, glu.GLU_SMOOTH)
        glu.gluSphere(quadric, self.joint_radius, self._sphere_slices, self._sphere_stacks)
        glu.gluDeleteQuadric(quadric)
        
        gl.glPopMatrix()
    
    def _render_bone(self, start: np.ndarray, end: np.ndarray, color: Tuple):
        """Render a bone as a cylinder."""
        direction = end - start
        length = np.linalg.norm(direction)
        
        if length < 1e-6:
            return
        
        direction = direction / length
        
        # Calculate rotation to align cylinder with bone direction
        # Cylinder is drawn along Z axis by default
        z_axis = np.array([0, 0, 1])
        
        # Rotation axis and angle
        rotation_axis = np.cross(z_axis, direction)
        rotation_axis_len = np.linalg.norm(rotation_axis)
        
        if rotation_axis_len > 1e-6:
            rotation_axis = rotation_axis / rotation_axis_len
            cos_angle = np.dot(z_axis, direction)
            angle = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))
        else:
            rotation_axis = np.array([1, 0, 0])
            angle = 0 if np.dot(z_axis, direction) > 0 else 180
        
        gl.glPushMatrix()
        gl.glTranslatef(*start)
        gl.glRotatef(angle, *rotation_axis)
        
        gl.glColor4f(*color)
        
        # Draw cylinder
        quadric = glu.gluNewQuadric()
        glu.gluQuadricNormals(quadric, glu.GLU_SMOOTH)
        glu.gluCylinder(quadric, self.bone_radius, self.bone_radius, length, 
                        self._cylinder_slices, 1)
        glu.gluDeleteQuadric(quadric)
        
        gl.glPopMatrix()


class Renderer3D:
    """
    Main 3D rendering engine managing window, camera, and scene.
    
    Features:
    - OpenGL context management
    - Camera controls
    - Scene rendering
    - Multiple hand support
    """
    
    def __init__(self, config: Optional[RenderConfig] = None):
        self.config = config or CONFIG.render
        
        self._window = None
        self._initialized = False
        
        # Camera
        self.camera_position = np.array([0, 0, 3.0])
        self.camera_target = np.array([0, 0, 0])
        self.camera_up = np.array([0, 1, 0])
        
        # Hands
        self.hands: Dict[str, Hand3D] = {}
        self.hand_renderer = HandRenderer(config)
        
        # Lighting
        self._light_position = [2.0, 2.0, 3.0, 1.0]
        self._ambient = [0.3, 0.3, 0.35, 1.0]
        self._diffuse = [0.8, 0.8, 0.85, 1.0]
        self._specular = [1.0, 1.0, 1.0, 1.0]
    
    def initialize(self, width: Optional[int] = None, height: Optional[int] = None) -> bool:
        """Initialize OpenGL context and window."""
        if not GLFW_AVAILABLE or not OPENGL_AVAILABLE:
            print("[Renderer3D] OpenGL/GLFW not available")
            return False
        
        width = width or self.config.window_width
        height = height or self.config.window_height
        
        if not glfw.init():
            print("[Renderer3D] Failed to initialize GLFW")
            return False
        
        # Window hints
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.SAMPLES, 4)  # Anti-aliasing
        
        self._window = glfw.create_window(
            width, height,
            "3D Hand Gesture Engine",
            None, None
        )
        
        if not self._window:
            glfw.terminate()
            print("[Renderer3D] Failed to create window")
            return False
        
        glfw.make_context_current(self._window)
        
        # OpenGL setup
        self._setup_opengl(width, height)
        
        self._initialized = True
        print(f"[Renderer3D] Initialized {width}x{height}")
        
        return True
    
    def _setup_opengl(self, width: int, height: int):
        """Configure OpenGL state."""
        # Viewport
        gl.glViewport(0, 0, width, height)
        
        # Projection
        gl.glMatrixMode(gl.GL_PROJECTION)
        gl.glLoadIdentity()
        aspect = width / height
        glu.gluPerspective(self.config.fov, aspect, 
                          self.config.near_plane, self.config.far_plane)
        
        gl.glMatrixMode(gl.GL_MODELVIEW)
        
        # Enable features
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glEnable(gl.GL_LIGHTING)
        gl.glEnable(gl.GL_LIGHT0)
        gl.glEnable(gl.GL_COLOR_MATERIAL)
        gl.glEnable(gl.GL_MULTISAMPLE)
        
        gl.glColorMaterial(gl.GL_FRONT_AND_BACK, gl.GL_AMBIENT_AND_DIFFUSE)
        
        # Lighting
        gl.glLightfv(gl.GL_LIGHT0, gl.GL_POSITION, self._light_position)
        gl.glLightfv(gl.GL_LIGHT0, gl.GL_AMBIENT, self._ambient)
        gl.glLightfv(gl.GL_LIGHT0, gl.GL_DIFFUSE, self._diffuse)
        gl.glLightfv(gl.GL_LIGHT0, gl.GL_SPECULAR, self._specular)
        
        # Background color
        gl.glClearColor(*self.config.background_color)
        
        # Smooth shading
        gl.glShadeModel(gl.GL_SMOOTH)
    
    def update_hand(self, hand_data: HandData, dt: float = 0.033):
        """Update or create a hand model from tracking data."""
        hand_key = hand_data.handedness
        
        if hand_key not in self.hands:
            self.hands[hand_key] = Hand3D(hand_key, self.config)
        
        self.hands[hand_key].update_from_landmarks(hand_data, dt)
    
    def render(self, effects_callback=None):
        """Render the complete scene."""
        if not self._initialized:
            return
        
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
        
        gl.glLoadIdentity()
        glu.gluLookAt(
            *self.camera_position,
            *self.camera_target,
            *self.camera_up
        )
        
        # Render hands
        for hand in self.hands.values():
            self.hand_renderer.render_hand(hand)
        
        # Render effects if callback provided
        if effects_callback:
            effects_callback()
        
        glfw.swap_buffers(self._window)
        glfw.poll_events()
    
    def should_close(self) -> bool:
        """Check if window should close."""
        if self._window:
            return glfw.window_should_close(self._window)
        return True
    
    def close(self):
        """Clean up resources."""
        if self._window:
            glfw.destroy_window(self._window)
            self._window = None
        glfw.terminate()
        self._initialized = False
        print("[Renderer3D] Closed")
    
    def __enter__(self):
        self.initialize()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
