// Particle Effect Fragment Shader
// ================================
// Renders particles with soft edges and glow

#version 330 core

in vec4 vColor;
in float vAge;

out vec4 FragColor;

uniform bool uSoftParticles;
uniform sampler2D uDepthTexture;
uniform float uSoftness;

void main() {
    // Create circular particle with soft edge
    vec2 coord = gl_PointCoord - vec2(0.5);
    float dist = length(coord);
    
    // Discard pixels outside circle
    if (dist > 0.5) {
        discard;
    }
    
    // Soft edge falloff
    float alpha = 1.0 - smoothstep(0.3, 0.5, dist);
    
    // Apply glow effect (brighter in center)
    float glow = 1.0 - dist * 2.0;
    glow = max(0.0, glow);
    glow = glow * glow;  // Quadratic falloff
    
    // Combine color with alpha and glow
    vec3 color = vColor.rgb + vColor.rgb * glow * 0.5;
    alpha *= vColor.a;
    
    // Add slight color variation based on age
    color = mix(color, color * vec3(1.2, 0.8, 0.6), vAge * 0.3);
    
    FragColor = vec4(color, alpha);
}
