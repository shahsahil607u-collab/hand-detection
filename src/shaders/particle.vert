// Particle Effect Vertex Shader
// =============================
// Handles particle positioning, scaling, and animation

#version 330 core

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aVelocity;
layout(location = 2) in vec4 aColor;
layout(location = 3) in float aSize;
layout(location = 4) in float aLifetime;
layout(location = 5) in float aAge;

out vec4 vColor;
out float vAge;

uniform mat4 uViewMatrix;
uniform mat4 uProjectionMatrix;
uniform float uTime;

void main() {
    // Calculate age ratio (0 = just born, 1 = about to die)
    float ageRatio = aAge / aLifetime;
    vAge = ageRatio;
    
    // Animate position based on velocity and time
    vec3 position = aPosition + aVelocity * aAge;
    
    // Apply gravity effect
    position.y -= 0.5 * 9.8 * aAge * aAge * 0.01;
    
    // Transform to view space
    vec4 viewPos = uViewMatrix * vec4(position, 1.0);
    gl_Position = uProjectionMatrix * viewPos;
    
    // Size attenuation based on distance
    float dist = length(viewPos.xyz);
    float sizeScale = 1.0 - ageRatio * 0.5;  // Shrink as particle ages
    gl_PointSize = (aSize * sizeScale * 100.0) / dist;
    
    // Fade out as particle ages
    vColor = aColor;
    vColor.a *= 1.0 - ageRatio;
}
