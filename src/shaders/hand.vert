// Hand Rendering Vertex Shader
// ============================
// Transforms vertices and passes data to fragment shader
// Includes per-vertex lighting calculation for performance

#version 330 core

// Input attributes
layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aTexCoord;
layout(location = 3) in vec4 aColor;

// Output to fragment shader
out vec3 vWorldPos;
out vec3 vNormal;
out vec2 vTexCoord;
out vec4 vColor;
out float vDepth;

// Uniforms
uniform mat4 uModelMatrix;
uniform mat4 uViewMatrix;
uniform mat4 uProjectionMatrix;
uniform mat3 uNormalMatrix;
uniform float uTime;

// Animation parameters
uniform float uPulseAmount;
uniform float uPulseSpeed;

void main() {
    // Apply model transformation
    vec4 worldPosition = uModelMatrix * vec4(aPosition, 1.0);
    
    // Optional pulse animation based on depth
    if (uPulseAmount > 0.0) {
        float pulse = sin(uTime * uPulseSpeed + worldPosition.z * 5.0) * uPulseAmount;
        worldPosition.xyz += aNormal * pulse;
    }
    
    // Transform to view and projection space
    vec4 viewPosition = uViewMatrix * worldPosition;
    gl_Position = uProjectionMatrix * viewPosition;
    
    // Pass to fragment shader
    vWorldPos = worldPosition.xyz;
    vNormal = normalize(uNormalMatrix * aNormal);
    vTexCoord = aTexCoord;
    vColor = aColor;
    
    // Normalized depth for effects (0 = near, 1 = far)
    vDepth = (-viewPosition.z - 0.1) / (10.0 - 0.1);
    vDepth = clamp(vDepth, 0.0, 1.0);
}
