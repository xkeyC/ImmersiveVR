#version 450

layout(set = 0, binding = 0) uniform sampler2D u_src;

layout(push_constant) uniform PushConstants {
    vec4 region;        // xy offset, zw size in source UV
    float linearize;    // 1.0 = output linear RGB for SRGB/FP16 render targets
    float hdr_mode;     // 1.0 = input is 10-bit PQ BT.2020 HDR; 0.0 = SDR sRGB
    float hdr_min_nits; // User-calibrated HDR black floor (0..1000 nits)
    float hdr_max_nits; // User-calibrated HDR peak luminance (0..1000 nits)
    float target_gamut; // 0.0 = Rec.709, 1.0 = BT.2020, 2.0 = Display P3
} pc;

layout(location = 0) in vec2 in_uv;
layout(location = 0) out vec4 out_color;

vec3 srgb_to_linear(vec3 c) {
    vec3 lo = c / 12.92;
    vec3 hi = pow((c + 0.055) / 1.055, vec3(2.4));
    return mix(lo, hi, step(vec3(0.04045), c));
}

vec3 linear_to_srgb(vec3 l) {
    vec3 x = clamp(l, 0.0, 1.0);
    vec3 lo = 12.92 * x;
    vec3 hi = 1.055 * pow(x, vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, step(vec3(0.0031308), x));
}

vec3 pq_to_linear_nits(vec3 pq) {
    const float m1 = 0.1593017578125;
    const float m2 = 78.84375;
    const float c1 = 0.8359375;
    const float c2 = 18.8515625;
    const float c3 = 18.6875;
    vec3 p = pow(clamp(pq, 0.0, 1.0), vec3(1.0 / m2));
    vec3 num = max(p - vec3(c1), vec3(0.0));
    vec3 den = max(vec3(c2) - vec3(c3) * p, vec3(1e-6));
    return pow(num / den, vec3(1.0 / m1)) * 10000.0;
}

// ITU-R BT.2446 Method A (exact libplacebo formulation) with smooth transition
// when max_n <= 100 nits. Maps input HDR peak [min_n, max_n] cleanly into linear
// display light [0, 1] without blowing out bright highlights.
float bt2446a_map(float sig_nits, float min_n, float max_n) {
    float span = max(max_n - min_n, 10.0);
    if (sig_nits <= min_n) {
        return 0.0;
    }
    float x_lin = clamp((sig_nits - min_n) / span, 0.0, 1.0);
    const float out_max = 100.0;
    if (max_n <= out_max) {
        return x_lin;
    }
    float phdr = 1.0 + 32.0 * pow(max_n / 10000.0, 1.0 / 2.4);
    float psdr = 1.0 + 32.0 * pow(out_max / 10000.0, 1.0 / 2.4);
    float x = pow(x_lin, 1.0 / 2.4);
    x = log(1.0 + (phdr - 1.0) * x) / log(phdr);
    if (x <= 0.7399) {
        x = 1.0770 * x;
    } else if (x < 0.9909) {
        x = (-1.1510 * x + 2.7811) * x - 0.6302;
    } else {
        x = 0.5 * x + 0.5;
    }
    x = (pow(psdr, x) - 1.0) / (psdr - 1.0);
    float y_hdr = clamp(pow(max(x, 0.0), 2.4), 0.0, 1.0);
    float w = smoothstep(out_max, out_max * 1.6, max_n);
    return mix(x_lin, y_hdr, w);
}

// Luminance-preserving colorimetric gamut clip (pulls out-of-gamut primaries
// radially toward achromatic luma without shifting hue or blowing out highlights).
vec3 gamut_clip(vec3 rgb, float luma) {
    float lo = min(min(rgb.r, rgb.g), rgb.b);
    if (lo < 0.0) {
        float t = luma / max(luma - lo, 1e-5);
        rgb = mix(vec3(luma), rgb, clamp(t, 0.0, 1.0));
    }
    float hi = max(max(rgb.r, rgb.g), rgb.b);
    if (hi > 1.0) {
        float t = (1.0 - luma) / max(hi - luma, 1e-5);
        rgb = mix(vec3(luma), rgb, clamp(t, 0.0, 1.0));
    }
    return clamp(rgb, 0.0, 1.0);
}

void main() {
    vec3 rgb = clamp(texture(u_src, in_uv).rgb, 0.0, 1.0);
    if (pc.hdr_mode > 0.5) {
        // 1. Exact SMPTE ST 2084 PQ EOTF -> linear BT.2020 luminance in nits (0..10000).
        vec3 nits = pq_to_linear_nits(rgb);
        float min_n = clamp(pc.hdr_min_nits, 0.0, 990.0);
        float max_n = max(clamp(pc.hdr_max_nits, 10.0, 1000.0), min_n + 10.0);

        // 2. MaxRGB ITU-R BT.2446 Method A mapping over [min_n, max_n]:
        //    - Raising max_n smoothly pulls down highlights up to max_n to prevent overexposure.
        //    - Raising min_n cleanly anchors the black floor to 0.0.
        //    - Scaling by MaxRGB guarantees every channel stays <= 1.0 with exact hue
        //      (avoids pure-luma over-boosting saturated blues/reds into clipped white blobs).
        float sig = max(max(nits.r, nits.g), nits.b);
        vec3 lin2020 = vec3(0.0);
        if (sig > min_n + 1e-5) {
            float mapped = bt2446a_map(sig, min_n, max_n);
            lin2020 = nits * (mapped / sig);
        }

        // 3. Preserve full wide color gamut when OpenXR XR_FB_color_space is BT.2020 or P3.
        const vec3 luma_2020 = vec3(0.2627, 0.6780, 0.0593);
        float out_luma = dot(lin2020, luma_2020);
        vec3 lin_out;
        if (pc.target_gamut > 1.5) {
            // BT.2020 -> Display P3
            const mat3 m2020_to_p3 = mat3(
                 1.3435782, -0.0652974,  0.0028218,
                -0.2821797,  1.0757879, -0.0195985,
                -0.0613985, -0.0104905,  1.0167767
            );
            lin_out = gamut_clip(m2020_to_p3 * lin2020, out_luma);
        } else if (pc.target_gamut > 0.5) {
            // Native BT.2020 into XR_COLOR_SPACE_REC2020_FB swapchain
            lin_out = clamp(lin2020, 0.0, 1.0);
        } else {
            // BT.2020 -> Rec.709
            const mat3 m2020_to_709 = mat3(
                 1.6604910, -0.1245505, -0.0181508,
                -0.5876411,  1.1328999, -0.1005789,
                -0.0728499, -0.0083494,  1.1187297
            );
            lin_out = gamut_clip(m2020_to_709 * lin2020, out_luma);
        }
        rgb = (pc.linearize > 0.5) ? lin_out : linear_to_srgb(lin_out);
    } else if (pc.linearize > 0.5) {
        rgb = srgb_to_linear(rgb);
    }
    out_color = vec4(rgb, 1.0);
}
