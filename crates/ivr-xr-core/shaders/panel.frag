#version 450

layout(set = 0, binding = 0) uniform sampler2D u_panel;

layout(location = 0) in vec2 in_uv;
layout(location = 0) out vec4 out_color;

void main() {
    out_color = texture(u_panel, in_uv);
}
