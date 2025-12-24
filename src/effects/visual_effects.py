"""
Visual Effects System
=====================
Gesture-driven visual effects including particles, trails,
glow effects, and animated shaders.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import time
import math

from ..config import CONFIG, EffectsConfig, GestureType


@dataclass
class Particle:
    """Single particle in the particle system."""
    position: np.ndarray
    velocity: np.ndarray
    color: np.ndarray  # RGBA
    size: float
    lifetime: float
    age: float = 0.0
    
    @property
    def is_alive(self) -> bool:
        return self.age < self.lifetime
    
    def update(self, dt: float):
        """Update particle state."""
        self.age += dt
        self.position += self.velocity * dt
        
        # Apply gravity
        self.velocity[1] -= 9.8 * dt * 0.1
        
        # Fade out
        alpha_factor = 1.0 - (self.age / self.lifetime)
        self.color[3] = alpha_factor


class ParticleEmitter:
    """
    Particle emitter for gesture effects.
    
    Supports different emission patterns:
    - Burst: All particles at once
    - Stream: Continuous emission
    - Explosion: Radial burst
    """
    
    def __init__(
        self,
        position: np.ndarray,
        max_particles: int = 100,
        emission_rate: float = 50.0,
        particle_lifetime: float = 1.0
    ):
        self.position = position.copy()
        self.max_particles = max_particles
        self.emission_rate = emission_rate
        self.particle_lifetime = particle_lifetime
        
        self.particles: List[Particle] = []
        self._emission_accumulator = 0.0
        
        # Emission properties
        self.color = np.array([1.0, 1.0, 1.0, 1.0])
        self.velocity_range = (-1.0, 1.0)
        self.size_range = (0.02, 0.05)
        self.active = True
    
    def emit_burst(self, count: int, direction: Optional[np.ndarray] = None):
        """Emit a burst of particles."""
        for _ in range(min(count, self.max_particles - len(self.particles))):
            self._spawn_particle(direction)
    
    def emit_explosion(self, count: int, power: float = 2.0):
        """Emit particles in all directions."""
        for i in range(min(count, self.max_particles - len(self.particles))):
            # Random direction on unit sphere
            theta = np.random.uniform(0, 2 * np.pi)
            phi = np.random.uniform(0, np.pi)
            
            direction = np.array([
                np.sin(phi) * np.cos(theta),
                np.sin(phi) * np.sin(theta),
                np.cos(phi)
            ]) * power
            
            self._spawn_particle(direction)
    
    def _spawn_particle(self, direction: Optional[np.ndarray] = None):
        """Create a single particle."""
        if direction is None:
            direction = np.random.uniform(
                self.velocity_range[0],
                self.velocity_range[1],
                size=3
            )
        
        particle = Particle(
            position=self.position.copy() + np.random.uniform(-0.01, 0.01, 3),
            velocity=direction + np.random.uniform(-0.2, 0.2, 3),
            color=self.color.copy(),
            size=np.random.uniform(*self.size_range),
            lifetime=self.particle_lifetime * np.random.uniform(0.8, 1.2)
        )
        
        self.particles.append(particle)
    
    def update(self, dt: float):
        """Update all particles."""
        # Update existing particles
        for particle in self.particles:
            particle.update(dt)
        
        # Remove dead particles
        self.particles = [p for p in self.particles if p.is_alive]
        
        # Emit new particles
        if self.active:
            self._emission_accumulator += self.emission_rate * dt
            while self._emission_accumulator >= 1.0 and len(self.particles) < self.max_particles:
                self._spawn_particle()
                self._emission_accumulator -= 1.0
    
    def get_particle_data(self) -> np.ndarray:
        """Get particle data for rendering."""
        if not self.particles:
            return np.array([]).reshape(0, 10)
        
        data = []
        for p in self.particles:
            data.append([
                *p.position,    # 3 floats
                *p.velocity,    # 3 floats
                *p.color,       # 4 floats
            ])
        
        return np.array(data, dtype=np.float32)


@dataclass
class TrailPoint:
    """Single point in a motion trail."""
    position: np.ndarray
    timestamp: float
    color: np.ndarray


class MotionTrail:
    """
    Motion trail effect for hand/finger tracking.
    """
    
    def __init__(
        self,
        max_points: int = 30,
        trail_lifetime: float = 0.5,
        width: float = 0.02
    ):
        self.max_points = max_points
        self.trail_lifetime = trail_lifetime
        self.width = width
        
        self.points: List[TrailPoint] = []
        self.color = np.array([0.5, 0.8, 1.0, 1.0])
    
    def add_point(self, position: np.ndarray):
        """Add a new point to the trail."""
        point = TrailPoint(
            position=position.copy(),
            timestamp=time.time(),
            color=self.color.copy()
        )
        
        self.points.append(point)
        
        # Limit trail length
        while len(self.points) > self.max_points:
            self.points.pop(0)
    
    def update(self, dt: float):
        """Update trail, removing old points."""
        current_time = time.time()
        self.points = [
            p for p in self.points
            if current_time - p.timestamp < self.trail_lifetime
        ]
    
    def get_vertices(self) -> np.ndarray:
        """Get trail vertices for rendering."""
        if len(self.points) < 2:
            return np.array([]).reshape(0, 7)
        
        vertices = []
        
        for i, point in enumerate(self.points):
            # Fade based on age
            age = time.time() - point.timestamp
            alpha = 1.0 - (age / self.trail_lifetime)
            
            # Width tapering
            width = self.width * (i / len(self.points))
            
            color = point.color.copy()
            color[3] = alpha
            
            vertices.append([
                *point.position,
                *color
            ])
        
        return np.array(vertices, dtype=np.float32)


class GestureEffect:
    """
    Base class for gesture-specific visual effects.
    """
    
    def __init__(self, gesture: GestureType, config: Optional[EffectsConfig] = None):
        self.gesture = gesture
        self.config = config or CONFIG.effects
        
        self.active = False
        self.intensity = 0.0
        self.start_time = 0.0
        
        # Get color for this gesture
        gesture_name = gesture.name
        self.color = np.array(
            self.config.gesture_colors.get(gesture_name, (1.0, 1.0, 1.0, 1.0))
        )
    
    def activate(self, position: np.ndarray):
        """Activate the effect at a position."""
        self.active = True
        self.intensity = 1.0
        self.start_time = time.time()
    
    def deactivate(self):
        """Deactivate the effect."""
        self.active = False
    
    def update(self, dt: float, position: np.ndarray):
        """Update effect state."""
        pass
    
    def get_render_data(self) -> Dict:
        """Get data needed for rendering."""
        return {
            'active': self.active,
            'color': self.color,
            'intensity': self.intensity
        }


class OpenPalmEffect(GestureEffect):
    """Expanding energy wave effect for Open Palm gesture."""
    
    def __init__(self, config: Optional[EffectsConfig] = None):
        super().__init__(GestureType.OPEN_PALM, config)
        self.wave_radius = 0.0
        self.max_radius = 0.5
        self.wave_speed = 2.0
    
    def activate(self, position: np.ndarray):
        super().activate(position)
        self.wave_radius = 0.0
        self.position = position.copy()
    
    def update(self, dt: float, position: np.ndarray):
        if not self.active:
            return
        
        self.wave_radius += self.wave_speed * dt
        self.intensity = 1.0 - (self.wave_radius / self.max_radius)
        
        if self.wave_radius > self.max_radius:
            self.wave_radius = 0.0
    
    def get_render_data(self) -> Dict:
        data = super().get_render_data()
        data['wave_radius'] = self.wave_radius
        data['position'] = getattr(self, 'position', np.zeros(3))
        return data


class FistEffect(GestureEffect):
    """Compression pulse effect for Fist gesture."""
    
    def __init__(self, config: Optional[EffectsConfig] = None):
        super().__init__(GestureType.FIST, config)
        self.pulse_phase = 0.0
        self.pulse_frequency = 5.0
        self.emitter = ParticleEmitter(
            position=np.zeros(3),
            max_particles=50,
            emission_rate=0,
            particle_lifetime=0.5
        )
        self.emitter.color = self.color
    
    def activate(self, position: np.ndarray):
        super().activate(position)
        self.emitter.position = position
        self.emitter.emit_burst(30, direction=None)
    
    def update(self, dt: float, position: np.ndarray):
        if not self.active:
            return
        
        self.pulse_phase += self.pulse_frequency * dt * 2 * np.pi
        self.intensity = 0.5 + 0.5 * np.sin(self.pulse_phase)
        
        self.emitter.position = position
        self.emitter.update(dt)


class OKSignEffect(GestureEffect):
    """Golden rotating ring effect for OK Sign gesture."""
    
    def __init__(self, config: Optional[EffectsConfig] = None):
        super().__init__(GestureType.OK_SIGN, config)
        self.ring_rotation = 0.0
        self.ring_scale = 0.1
    
    def update(self, dt: float, position: np.ndarray):
        if not self.active:
            return
        
        self.ring_rotation += dt * 180  # Degrees per second
        self.intensity = 0.8 + 0.2 * np.sin(time.time() * 3)
    
    def get_render_data(self) -> Dict:
        data = super().get_render_data()
        data['ring_rotation'] = self.ring_rotation
        data['ring_scale'] = self.ring_scale
        return data


class PeaceEffect(GestureEffect):
    """Neon V-shape trail effect for Peace gesture."""
    
    def __init__(self, config: Optional[EffectsConfig] = None):
        super().__init__(GestureType.PEACE, config)
        self.trail_index = MotionTrail(max_points=20, trail_lifetime=0.3)
        self.trail_middle = MotionTrail(max_points=20, trail_lifetime=0.3)
        self.trail_index.color = self.color
        self.trail_middle.color = self.color
    
    def update(self, dt: float, position: np.ndarray):
        self.trail_index.update(dt)
        self.trail_middle.update(dt)
    
    def add_finger_positions(self, index_tip: np.ndarray, middle_tip: np.ndarray):
        """Add finger tip positions to trails."""
        if self.active:
            self.trail_index.add_point(index_tip)
            self.trail_middle.add_point(middle_tip)


class RockEffect(GestureEffect):
    """Red lightning sparks effect for Rock gesture."""
    
    def __init__(self, config: Optional[EffectsConfig] = None):
        super().__init__(GestureType.ROCK, config)
        self.spark_emitter = ParticleEmitter(
            position=np.zeros(3),
            max_particles=80,
            emission_rate=100,
            particle_lifetime=0.3
        )
        self.spark_emitter.color = self.color
        self.spark_emitter.velocity_range = (-3.0, 3.0)
        self.spark_emitter.size_range = (0.01, 0.03)
    
    def activate(self, position: np.ndarray):
        super().activate(position)
        self.spark_emitter.active = True
    
    def deactivate(self):
        super().deactivate()
        self.spark_emitter.active = False
    
    def update(self, dt: float, position: np.ndarray):
        self.spark_emitter.position = position
        self.spark_emitter.update(dt)


class ThumbsUpEffect(GestureEffect):
    """Green success glow effect for Thumbs Up gesture."""
    
    def __init__(self, config: Optional[EffectsConfig] = None):
        super().__init__(GestureType.THUMBS_UP, config)
        self.glow_intensity = 0.0
        self.target_intensity = 0.0
    
    def activate(self, position: np.ndarray):
        super().activate(position)
        self.target_intensity = 1.5
    
    def deactivate(self):
        super().deactivate()
        self.target_intensity = 0.0
    
    def update(self, dt: float, position: np.ndarray):
        # Smooth transition
        self.glow_intensity += (self.target_intensity - self.glow_intensity) * dt * 5
        self.intensity = self.glow_intensity


class ShakaEffect(GestureEffect):
    """Orange glow effect for Shaka gesture."""
    
    def __init__(self, config: Optional[EffectsConfig] = None):
        super().__init__(GestureType.SHAKA, config)
        self.wave_offset = 0.0
    
    def update(self, dt: float, position: np.ndarray):
        if self.active:
            self.wave_offset += dt * 5
            self.intensity = 0.7 + 0.3 * np.sin(self.wave_offset)


class EffectsManager:
    """
    Central manager for all visual effects.
    
    Handles:
    - Effect creation and lifecycle
    - Gesture-to-effect mapping
    - Rendering coordination
    """
    
    def __init__(self, config: Optional[EffectsConfig] = None):
        self.config = config or CONFIG.effects
        self.enabled = self.config.enabled
        
        # Initialize all gesture effects
        self.effects: Dict[GestureType, GestureEffect] = {
            GestureType.OPEN_PALM: OpenPalmEffect(config),
            GestureType.FIST: FistEffect(config),
            GestureType.OK_SIGN: OKSignEffect(config),
            GestureType.PEACE: PeaceEffect(config),
            GestureType.THUMBS_UP: ThumbsUpEffect(config),
            GestureType.ROCK: RockEffect(config),
            GestureType.SHAKA: ShakaEffect(config),
        }
        
        # General particle system for ambient effects
        self.ambient_particles = ParticleEmitter(
            position=np.zeros(3),
            max_particles=50,
            emission_rate=10
        )
        self.ambient_particles.color = np.array([0.5, 0.7, 1.0, 0.5])
        
        # Currently active effect
        self.active_gesture: Optional[GestureType] = None
        
        # Performance tracking
        self._last_update = time.time()
    
    def set_gesture(self, gesture: GestureType, position: np.ndarray):
        """Set the current active gesture effect."""
        if not self.enabled:
            return
        
        # Deactivate previous effect
        if self.active_gesture and self.active_gesture != gesture:
            if self.active_gesture in self.effects:
                self.effects[self.active_gesture].deactivate()
        
        # Activate new effect
        self.active_gesture = gesture
        
        if gesture != GestureType.UNKNOWN and gesture in self.effects:
            self.effects[gesture].activate(position)
    
    def update(self, position: np.ndarray):
        """Update all effects."""
        current_time = time.time()
        dt = current_time - self._last_update
        self._last_update = current_time
        
        # Update active effect
        if self.active_gesture and self.active_gesture in self.effects:
            self.effects[self.active_gesture].update(dt, position)
        
        # Update ambient particles
        self.ambient_particles.update(dt)
    
    def get_active_effect_data(self) -> Optional[Dict]:
        """Get render data for current active effect."""
        if self.active_gesture and self.active_gesture in self.effects:
            return self.effects[self.active_gesture].get_render_data()
        return None
    
    def get_gesture_color(self, gesture: GestureType) -> np.ndarray:
        """Get color for a gesture."""
        if gesture in self.effects:
            return self.effects[gesture].color
        return np.array([1.0, 1.0, 1.0, 1.0])
    
    def toggle(self):
        """Toggle effects on/off."""
        self.enabled = not self.enabled
        if not self.enabled:
            # Deactivate all effects
            for effect in self.effects.values():
                effect.deactivate()
            self.active_gesture = None
