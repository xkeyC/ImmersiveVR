#version 450

layout(location = 0) in vec3 in_pos;

layout(push_constant) uniform PushConstants {
    mat4 mvp;
    vec4 tint;
} pc;

void main() {
    gl_Position = pc.mvp * vec4(in_pos, 1.0);
}
