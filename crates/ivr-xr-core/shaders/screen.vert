#version 450

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec2 in_uv;

layout(push_constant) uniform PushConstants {
    mat4 mvp;
    vec4 region;   // xy offset, zw size in texture UV
    float sharpen; // 0..1 CAS sharpness
    float mip_bias;// negative LOD bias (e.g. -sharpness * 0.8)
} pc;

layout(location = 0) out vec2 out_uv;

void main() {
    gl_Position = pc.mvp * vec4(in_pos, 1.0);
    out_uv = in_uv;
}
