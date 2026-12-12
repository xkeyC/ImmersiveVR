#version 450

layout(push_constant) uniform PushConstants {
    vec4 region;        // xy offset, zw size in source UV
    float linearize;    // 1.0 = output linear RGB for SRGB/FP16 render targets
    float hdr_mode;     // 1.0 = input is 10-bit PQ BT.2020 HDR; 0.0 = SDR sRGB
    float hdr_min_nits; // User-calibrated HDR black floor (0..1000 nits)
    float hdr_max_nits; // User-calibrated HDR peak luminance (0..1000 nits)
    float target_gamut; // 0.0 = Rec.709, 1.0 = BT.2020, 2.0 = Display P3
} pc;

layout(location = 0) out vec2 out_uv;

void main() {
    vec2 pos = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    gl_Position = vec4(pos * 2.0 - 1.0, 0.0, 1.0);
    out_uv = pc.region.xy + pos * pc.region.zw;
}
