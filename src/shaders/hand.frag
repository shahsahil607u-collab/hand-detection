// Hand Rendering Fragment Shader
// ==============================
// Per-pixel lighting with depth-based coloring,
// glow effects, and animated gradients

#version 330 core

// Input from vertex shader
in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vTexCoord;
in vec4 vColor;
in float vDepth;

// Output
out vec4 FragColor;

// Uniforms
uniform vec3 uCameraPos;
uniform float uTime;

// Lighting
uniform vec3 uLightPos;
uniform vec3 uLightColor;
uniform float uAmbientStrength;
uniform float uSpecularStrength;
uniform float uShininess;

// Effect parameters
uniform vec4 uGestureColor;
uniform float uGlowIntensity;
uniform float uDepthColorBlend;
uniform bool uEnableGlow;

// Depth-based color palette
uniform vec3 uNearColor;  // Color for objects close to camera
uniform vec3 uFarColor;   // Color for objects far from camera

// Function to calculate Blinn-Phong lighting
vec3 calculateLighting(vec3 normal, vec3 fragPos, vec3 viewDir) {
    // Light direction
    vec3 lightDir = normalize(uLightPos - fragPos);
    
    // Ambient
    vec3 ambient = uAmbientStrength * uLightColor;
    
    // Diffuse
    float diff = max(dot(normal, lightDir), 0.0);
    vec3 diffuse = diff * uLightColor;
    
    // Specular (Blinn-Phong)
    vec3 halfwayDir = normalize(lightDir + viewDir);
    float spec = pow(max(dot(normal, halfwayDir), 0.0), uShininess);
    vec3 specular = uSpecularStrength * spec * uLightColor;
    
    return ambient + diffuse + specular;
}

// Function to calculate glow based on view angle (rim lighting)
float calculateRimGlow(vec3 normal, vec3 viewDir) {
    float rim = 1.0 - max(dot(normal, viewDir), 0.0);
    rim = smoothstep(0.4, 1.0, rim);
    return rim;
}

// Animated color shift
vec3 animatedColor(vec3 baseColor, float t) {
    float shift = sin(t * 2.0) * 0.1;
    return baseColor + vec3(shift, shift * 0.5, -shift);
}

void main() {
    // Normalize interpolated normal
    vec3 normal = normalize(vNormal);
    
    // View direction
    vec3 viewDir = normalize(uCameraPos - vWorldPos);
    
    // Calculate base lighting
    vec3 lighting = calculateLighting(normal, vWorldPos, viewDir);
    
    // Base color from vertex or gesture
    vec3 baseColor = vColor.rgb;
    
    // Blend with depth-based color
    if (uDepthColorBlend > 0.0) {
        vec3 depthColor = mix(uNearColor, uFarColor, vDepth);
        baseColor = mix(baseColor, depthColor, uDepthColorBlend);
    }
    
    // Apply gesture color influence
    if (uGestureColor.a > 0.0) {
        baseColor = mix(baseColor, uGestureColor.rgb, uGestureColor.a * 0.5);
    }
    
    // Combine lighting with color
    vec3 finalColor = baseColor * lighting;
    
    // Add animated gradient
    finalColor = animatedColor(finalColor, uTime + vWorldPos.y);
    
    // Add glow effect
    if (uEnableGlow) {
        float rimGlow = calculateRimGlow(normal, viewDir);
        vec3 glowColor = uGestureColor.rgb;
        if (uGestureColor.a < 0.1) {
            glowColor = vec3(0.3, 0.7, 1.0);  // Default cyan glow
        }
        finalColor += rimGlow * glowColor * uGlowIntensity;
    }
    
    // Output with alpha
    float alpha = vColor.a;
    FragColor = vec4(finalColor, alpha);
}
