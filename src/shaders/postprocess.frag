// Post-Processing Fragment Shader
// ================================
// Various post-processing effects for final output

#version 330 core

in vec2 vTexCoord;

out vec4 FragColor;

uniform sampler2D uSceneTexture;
uniform float uTime;

// Effect toggles
uniform bool uEnableVignette;
uniform bool uEnableChromatic;
uniform bool uEnableScanlines;
uniform bool uEnableFilmGrain;

// Effect parameters
uniform float uVignetteStrength;
uniform float uChromaticAmount;
uniform float uScanlineIntensity;
uniform float uGrainAmount;

// Vignette effect
vec3 applyVignette(vec3 color, vec2 uv) {
    vec2 center = uv - 0.5;
    float dist = length(center);
    float vignette = 1.0 - dist * uVignetteStrength;
    vignette = clamp(vignette, 0.0, 1.0);
    vignette = smoothstep(0.0, 1.0, vignette);
    return color * vignette;
}

// Chromatic aberration
vec3 applyChromaticAberration(sampler2D tex, vec2 uv) {
    vec2 offset = (uv - 0.5) * uChromaticAmount;
    
    float r = texture(tex, uv + offset).r;
    float g = texture(tex, uv).g;
    float b = texture(tex, uv - offset).b;
    
    return vec3(r, g, b);
}

// CRT scanlines
vec3 applyScanlines(vec3 color, vec2 uv) {
    float scanline = sin(uv.y * 800.0) * 0.5 + 0.5;
    scanline = pow(scanline, 1.5);
    return color * mix(1.0, scanline, uScanlineIntensity);
}

// Film grain
vec3 applyFilmGrain(vec3 color, vec2 uv) {
    float noise = fract(sin(dot(uv * uTime, vec2(12.9898, 78.233))) * 43758.5453);
    noise = (noise - 0.5) * uGrainAmount;
    return color + vec3(noise);
}

void main() {
    vec3 color;
    
    // Apply chromatic aberration if enabled
    if (uEnableChromatic) {
        color = applyChromaticAberration(uSceneTexture, vTexCoord);
    } else {
        color = texture(uSceneTexture, vTexCoord).rgb;
    }
    
    // Apply vignette
    if (uEnableVignette) {
        color = applyVignette(color, vTexCoord);
    }
    
    // Apply scanlines
    if (uEnableScanlines) {
        color = applyScanlines(color, vTexCoord);
    }
    
    // Apply film grain
    if (uEnableFilmGrain) {
        color = applyFilmGrain(color, vTexCoord);
    }
    
    FragColor = vec4(color, 1.0);
}
