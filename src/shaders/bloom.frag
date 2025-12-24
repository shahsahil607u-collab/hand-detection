// Glow/Bloom Effect Fragment Shader
// ==================================
// Two-pass bloom: horizontal + vertical Gaussian blur
// with additive blending for final glow effect

#version 330 core

in vec2 vTexCoord;

out vec4 FragColor;

uniform sampler2D uSceneTexture;
uniform sampler2D uBloomTexture;
uniform bool uHorizontalPass;
uniform float uBloomThreshold;
uniform float uBloomIntensity;

// Gaussian kernel weights (sigma ~= 3.0, 9 samples)
const float weights[5] = float[](
    0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216
);

// Extract bright pixels for bloom
vec3 extractBright(vec3 color) {
    float brightness = dot(color, vec3(0.2126, 0.7152, 0.0722));
    if (brightness > uBloomThreshold) {
        return color;
    }
    return vec3(0.0);
}

// Gaussian blur pass
vec3 blur(sampler2D tex, vec2 texCoord, vec2 direction) {
    vec2 texelSize = 1.0 / textureSize(tex, 0);
    vec3 result = texture(tex, texCoord).rgb * weights[0];
    
    for (int i = 1; i < 5; ++i) {
        vec2 offset = direction * texelSize * float(i);
        result += texture(tex, texCoord + offset).rgb * weights[i];
        result += texture(tex, texCoord - offset).rgb * weights[i];
    }
    
    return result;
}

void main() {
    if (uHorizontalPass) {
        // First pass: horizontal blur on bright pixels
        vec3 color = texture(uSceneTexture, vTexCoord).rgb;
        vec3 bright = extractBright(color);
        vec3 blurred = blur(uSceneTexture, vTexCoord, vec2(1.0, 0.0));
        FragColor = vec4(blurred, 1.0);
    } else {
        // Second pass: vertical blur and combine
        vec3 sceneColor = texture(uSceneTexture, vTexCoord).rgb;
        vec3 bloomColor = blur(uBloomTexture, vTexCoord, vec2(0.0, 1.0));
        
        // Additive blending
        vec3 finalColor = sceneColor + bloomColor * uBloomIntensity;
        
        // Tone mapping (simple Reinhard)
        finalColor = finalColor / (finalColor + vec3(1.0));
        
        // Gamma correction
        finalColor = pow(finalColor, vec3(1.0 / 2.2));
        
        FragColor = vec4(finalColor, 1.0);
    }
}
