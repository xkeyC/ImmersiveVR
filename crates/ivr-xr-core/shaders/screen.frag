#version 450

layout(set = 0, binding = 0) uniform sampler2D u_frame;

layout(push_constant) uniform PushConstants {
    mat4 mvp;
    vec4 region;   // xy offset, zw size in texture UV
    float sharpen; // 0..1 CAS sharpness
    float mip_bias;// negative LOD bias
} pc;

layout(location = 0) in vec2 in_uv;
layout(location = 0) out vec4 out_color;

void main() {
    vec2 pad = vec2(0.0, 0.0005);
    vec2 lo = pc.region.xy + pad;
    vec2 hi = pc.region.xy + pc.region.zw - pad;
    vec2 p = clamp(pc.region.xy + in_uv * pc.region.zw, lo, hi);

    if (pc.sharpen <= 0.001) {
        vec3 c = texture(u_frame, p, pc.mip_bias).rgb;
        out_color = vec4(c, 1.0);
        return;
    }

    vec3 c = texture(u_frame, p, pc.mip_bias).rgb;
    vec2 dx = dFdx(p);
    vec2 dy = dFdy(p);
    vec3 n = texture(u_frame, clamp(p - dy, lo, hi), pc.mip_bias).rgb;
    vec3 s = texture(u_frame, clamp(p + dy, lo, hi), pc.mip_bias).rgb;
    vec3 w = texture(u_frame, clamp(p - dx, lo, hi), pc.mip_bias).rgb;
    vec3 e = texture(u_frame, clamp(p + dx, lo, hi), pc.mip_bias).rgb;

    vec3 mn = min(c, min(min(n, s), min(w, e)));
    vec3 mx = max(c, max(max(n, s), max(w, e)));
    vec3 amp = sqrt(clamp(min(mn, 1.0 - mx) / max(mx, vec3(1e-4)), 0.0, 1.0));
    vec3 weight = -amp * (pc.sharpen * 0.16);
    vec3 sharpened = (c + (n + s + w + e) * weight) / (1.0 + 4.0 * weight);
    out_color = vec4(clamp(sharpened, 0.0, 1.0), 1.0);
}
