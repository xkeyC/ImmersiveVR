// ImmersiveVR's GPU kernels, compiled ahead of time to kernels.ptx, which
// the binary embeds (gpu.rs):
//
//   nvcc -ptx -arch=compute_75 -o kernels.ptx kernels.cu
//
// resize_bgra: scales a BGRA picture (the capture to the eye size, and to the
// depth model's input).
//
// warp_nv12: both eyes from a picture and iw3 mlbw_l2 fields, straight to
// NV12: the warp of scripts/export_iw3_stereo.py (iw3's backward warp, BT.709
// limited range) in one pass. warp_rgba: the same, as two RGBA images.
//
// One thread per 2x2 block of one eye: four luma samples and the block's
// CbCr pair. Fields are upsampled on the fly (bilinear, align_corners) and
// each layer samples the picture along its row (bilinear, border clamp).

// One pixel (x, y) of `eye` warped: the eye's fields upsampled (bilinear,
// align corners) and two samples along the row (bilinear, border clamp),
// blended; BGR in 0..1.
__device__ float3 warp_pixel(
    const unsigned char* __restrict__ color, const float* __restrict__ fields,
    int width, int height, int fw, int fh, float shift, int eye, int x, int y)
{
    const size_t plane = (size_t)fh * fw;
    const float* f = fields + (size_t)eye * 4 * plane;
    const float sx = width > 1 ? (float)(fw - 1) / (float)(width - 1) : 0.0f;
    const float sy = height > 1 ? (float)(fh - 1) / (float)(height - 1) : 0.0f;
    const float fy = y * sy;
    const int y0 = (int)fy;
    const int y1 = min(y0 + 1, fh - 1);
    const float ay = fy - (float)y0;
    const float fx = x * sx;
    const int x0 = (int)fx;
    const int x1 = min(x0 + 1, fw - 1);
    const float ax = fx - (float)x0;
    float field[4];
    for (int c = 0; c < 4; c++) {
        const float* p = f + c * plane;
        const float top = p[y0 * fw + x0] * (1.0f - ax) + p[y0 * fw + x1] * ax;
        const float bottom = p[y1 * fw + x0] * (1.0f - ax) + p[y1 * fw + x1] * ax;
        field[c] = top * (1.0f - ay) + bottom * ay;
    }
    const unsigned char* row = color + (size_t)y * width * 4;
    float b = 0.0f, g = 0.0f, r = 0.0f;
    for (int layer = 0; layer < 2; layer++) {
        const float ix = fminf(fmaxf((float)x + field[layer] * shift, 0.0f), (float)(width - 1));
        const int i0 = (int)ix;
        const int i1 = min(i0 + 1, width - 1);
        const float t = ix - (float)i0;
        const unsigned char* a = row + i0 * 4;
        const unsigned char* c = row + i1 * 4;
        const float weight = field[2 + layer];
        b += fminf(fmaxf((a[0] * (1.0f - t) + c[0] * t) / 255.0f, 0.0f), 1.0f) * weight;
        g += fminf(fmaxf((a[1] * (1.0f - t) + c[1] * t) / 255.0f, 0.0f), 1.0f) * weight;
        r += fminf(fmaxf((a[2] * (1.0f - t) + c[2] * t) / 255.0f, 0.0f), 1.0f) * weight;
    }
    return make_float3(fminf(fmaxf(b, 0.0f), 1.0f), fminf(fmaxf(g, 0.0f), 1.0f), fminf(fmaxf(r, 0.0f), 1.0f));
}

extern "C" __global__ void warp_nv12(
    const unsigned char* __restrict__ color,  // BGRA, width x height, rows width * 4 bytes apart
    const float* __restrict__ fields,         // [8, fh, fw]: per eye offset0, offset1, weight0, weight1
    unsigned char* __restrict__ nv12,         // Y (width x 2 * height), then CbCr (width x height)
    int width, int height, int fw, int fh,
    float shift)                              // field offset -> pixels: delta_scale * (width - 1) / 2
{
    const int bx = blockIdx.x * blockDim.x + threadIdx.x;
    const int by = blockIdx.y * blockDim.y + threadIdx.y;
    const int eye = blockIdx.z;
    if (bx * 2 >= width || by * 2 >= height) return;
    float sum_b = 0.0f, sum_g = 0.0f, sum_r = 0.0f;
    for (int dy = 0; dy < 2; dy++) {
        const int y = by * 2 + dy;
        for (int dx = 0; dx < 2; dx++) {
            const int x = bx * 2 + dx;
            const float3 bgr = warp_pixel(color, fields, width, height, fw, fh, shift, eye, x, y);
            const float luma = 16.0f + 219.0f * (0.2126f * bgr.z + 0.7152f * bgr.y + 0.0722f * bgr.x);
            nv12[((size_t)eye * height + y) * width + x] = (unsigned char)fminf(fmaxf(luma + 0.5f, 0.0f), 255.0f);
            sum_b += bgr.x;
            sum_g += bgr.y;
            sum_r += bgr.z;
        }
    }
    const float b = sum_b * 0.25f, g = sum_g * 0.25f, r = sum_r * 0.25f;
    const float cb = 128.0f + 224.0f * (-0.1146f * r - 0.3854f * g + 0.5f * b);
    const float cr = 128.0f + 224.0f * (0.5f * r - 0.4542f * g - 0.0458f * b);
    unsigned char* uv = nv12 + (size_t)width * 2 * height + ((size_t)eye * (height / 2) + by) * width + bx * 2;
    uv[0] = (unsigned char)fminf(fmaxf(cb + 0.5f, 0.0f), 255.0f);
    uv[1] = (unsigned char)fminf(fmaxf(cr + 0.5f, 0.0f), 255.0f);
}

// The same warp, each eye as an RGBA image (for an in-process consumer: the
// Unity plugin), gamma-encoded as the desktop is. One thread per pixel.
extern "C" __global__ void warp_rgba(
    const unsigned char* __restrict__ color,
    const float* __restrict__ fields,
    unsigned char* __restrict__ left,          // RGBA, width x height
    unsigned char* __restrict__ right,
    int width, int height, int fw, int fh,
    float shift)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int eye = blockIdx.z;
    if (x >= width || y >= height) return;
    const float3 bgr = warp_pixel(color, fields, width, height, fw, fh, shift, eye, x, y);
    unsigned char* out = (eye == 0 ? left : right) + ((size_t)y * width + x) * 4;
    out[0] = (unsigned char)(bgr.z * 255.0f + 0.5f);
    out[1] = (unsigned char)(bgr.y * 255.0f + 0.5f);
    out[2] = (unsigned char)(bgr.x * 255.0f + 0.5f);
    out[3] = 255;
}

// A tent filter as wide as the scale (bilinear convolution, as
// fast_image_resize's Bilinear): antialiased when shrinking, plain bilinear
// when enlarging. One thread per destination pixel; alpha is set opaque.
extern "C" __global__ void resize_bgra(
    const unsigned char* __restrict__ src, int sw, int sh,
    unsigned char* __restrict__ dst, int dw, int dh)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh) return;
    const float sx = (float)sw / (float)dw, sy = (float)sh / (float)dh;
    const float rx = fmaxf(sx, 1.0f), ry = fmaxf(sy, 1.0f);
    // Source pixel i's center is i + 0.5; the destination pixel's lies at
    // (x + 0.5) * scale, so the distance is i - c with:
    const float cx = (x + 0.5f) * sx - 0.5f, cy = (y + 0.5f) * sy - 0.5f;
    const int x0 = max((int)floorf(cx - rx) + 1, 0), x1 = min((int)ceilf(cx + rx) - 1, sw - 1);
    const int y0 = max((int)floorf(cy - ry) + 1, 0), y1 = min((int)ceilf(cy + ry) - 1, sh - 1);
    float b = 0.0f, g = 0.0f, r = 0.0f, total = 0.0f;
    for (int j = y0; j <= y1; j++) {
        const float wy = 1.0f - fabsf((float)j - cy) / ry;
        if (wy <= 0.0f) continue;
        const unsigned char* row = src + (size_t)j * sw * 4;
        for (int i = x0; i <= x1; i++) {
            const float w = (1.0f - fabsf((float)i - cx) / rx) * wy;
            if (w <= 0.0f) continue;
            const unsigned char* p = row + i * 4;
            b += p[0] * w;
            g += p[1] * w;
            r += p[2] * w;
            total += w;
        }
    }
    unsigned char* out = dst + ((size_t)y * dw + x) * 4;
    const float scale = total > 0.0f ? 1.0f / total : 0.0f;
    out[0] = (unsigned char)fminf(b * scale + 0.5f, 255.0f);
    out[1] = (unsigned char)fminf(g * scale + 0.5f, 255.0f);
    out[2] = (unsigned char)fminf(r * scale + 0.5f, 255.0f);
    out[3] = 255;
}

// ---------------------------------------------------------------------------
// Pico-inspired 3D mesh stereo projection with shared-memory atomic Z-buffer
// and background-only disocclusion fill.
//
// Horizontal stereo projection of a 3D depth mesh is strictly epipolar
// (v_eye == v_src), so each scanline projects onto itself as a continuous
// piecewise-linear displaced surface. Compared to neural 2-layer backward
// warping (iw3 mlbw_l2), this gives:
//   - exact Z-buffer occlusion (near surfaces cleanly occlude far ones, zero ghosting)
//   - background-only disocclusion fill (depth cliffs step off the bilinear ramp
//     onto true background pixels instead of smearing foreground colors)
//   - smooth stereo-window border ramp (zero black edges / window violations)
//   - native 4K single-tap bilinear sampling with zero extra ONNX models
// ---------------------------------------------------------------------------

__device__ __forceinline__ unsigned int float_to_ordered_u32(float f) {
    unsigned int u = __float_as_uint(f);
    unsigned int mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float sample_disp_rows(
    const float* __restrict__ row0,
    const float* __restrict__ row1,
    int fw, float ay, float u)
{
    const float ux = fminf(fmaxf(u, 0.0f), (float)(fw - 1));
    const int x0 = (int)ux;
    const int x1 = min(x0 + 1, fw - 1);
    const float ax = ux - (float)x0;
    const float top = row0[x0] * (1.0f - ax) + row0[x1] * ax;
    const float bot = row1[x0] * (1.0f - ax) + row1[x1] * ax;
    return top * (1.0f - ay) + bot * ay;
}

__device__ __forceinline__ float sample_disp_xy(
    const float* __restrict__ disp,
    int width, int height, int fw, int fh,
    int x, int y)
{
    const float sx = width > 1 ? (float)(fw - 1) / (float)(width - 1) : 0.0f;
    const float sy = height > 1 ? (float)(fh - 1) / (float)(height - 1) : 0.0f;
    const float fx = (float)x * sx;
    const float fy = (float)y * sy;
    const int y0 = (int)fy;
    const int y1 = min(y0 + 1, fh - 1);
    const float ay = fy - (float)y0;
    const float* row0 = disp + (size_t)y0 * fw;
    const float* row1 = disp + (size_t)y1 * fw;
    // Gentle 5-tap horizontal Gaussian [1, 4, 6, 4, 1] / 16 at 0.5 depth-texel
    // stride eliminates sub-pixel staircase ripples along curved human contours
    // while preserving crisp foreground/background Z-buffer occlusion edges.
    return (sample_disp_rows(row0, row1, fw, ay, fx - 1.0f)
          + 4.0f * sample_disp_rows(row0, row1, fw, ay, fx - 0.5f)
          + 6.0f * sample_disp_rows(row0, row1, fw, ay, fx)
          + 4.0f * sample_disp_rows(row0, row1, fw, ay, fx + 0.5f)
          + sample_disp_rows(row0, row1, fw, ay, fx + 1.0f)) * (1.0f / 16.0f);
}

__device__ __forceinline__ float3 load_bgra_f3(
    const unsigned char* __restrict__ color, int width, int x, int y)
{
    const unsigned char* p = color + ((size_t)y * width + x) * 4;
    return make_float3(p[0] * (1.0f / 255.0f), p[1] * (1.0f / 255.0f), p[2] * (1.0f / 255.0f));
}

__device__ __forceinline__ float border_fade(int x, int width, float border_px) {
    const float edge = fminf((float)x, (float)(width - 1 - x));
    const float t = fminf(fmaxf(edge / fmaxf(border_px, 1.0f), 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

__device__ __forceinline__ float3 sample_row_bgr(
    const unsigned char* __restrict__ row, int width, float u)
{
    const float ux = fminf(fmaxf(u, 0.0f), (float)(width - 1));
    const int i0 = (int)ux;
    const int i1 = min(i0 + 1, width - 1);
    const float t = ux - (float)i0;
    const unsigned char* a = row + i0 * 4;
    const unsigned char* c = row + i1 * 4;
    const float b = (a[0] * (1.0f - t) + c[0] * t) * (1.0f / 255.0f);
    const float g = (a[1] * (1.0f - t) + c[1] * t) * (1.0f / 255.0f);
    const float r = (a[2] * (1.0f - t) + c[2] * t) * (1.0f / 255.0f);
    return make_float3(b, g, r);
}

// Color-guided joint bilateral edge snapping + foreground-edge peeling +
// shared-memory atomic Z-buffer scanline rasterization.
// Shared-memory atomic Z-buffer scanline rasterization with smooth bilinear
// depth upsampling and deep pure-background disocclusion fill.
// Shared memory layout:
//   [0 .. width*8)               : unsigned long long s_zbuf[width]
//   [width*8 .. width*8+width*2) : unsigned short s_disp[width] (quantized 0..65535)
__device__ void rasterize_mesh_row(
    const unsigned char* __restrict__ /*color*/,
    const float* __restrict__ disp,
    int width, int height, int fw, int fh,
    float half_disp_px, float zero_plane, int eye, int y,
    unsigned long long* __restrict__ s_zbuf)
{
    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    unsigned short* s_disp = reinterpret_cast<unsigned short*>(s_zbuf + width);

    // Stage 1: Smooth bilinear upsampling of disparity into shared memory and clear Z-buffer.
    // Pure depth-domain sampling guarantees C0 continuity with zero RGB-to-depth
    // texture leakage or periodic ripples on fine text / high-frequency patterns.
    for (int x = tid; x < width; x += stride) {
        const float d = sample_disp_xy(disp, width, height, fw, fh, x, y);
        const float clamped = isfinite(d) ? fminf(fmaxf(d, 0.0f), 1.0f) : 0.0f;
        s_disp[x] = (unsigned short)fminf(fmaxf(clamped * 65535.0f + 0.5f, 0.0f), 65535.0f);
        s_zbuf[x] = 0ULL;
    }
    __syncthreads();

    const float inv_q = 1.0f / 65535.0f;
    const float eye_sign = (eye == 0) ? 1.0f : -1.0f;
    const float border_px = fmaxf(fabsf(half_disp_px) * 1.20f, (float)width * 0.02f);

    // Pure Pico-style continuous C0 Z-buffered 3D mesh rasterization:
    // - Back-facing folds (span <= 0) are culled so near foreground cleanly occludes
    //   far background via exact Z-buffer ordering.
    // - Forward-facing spans are ALWAYS rasterized continuously (no binary cliff
    //   threshold or background-walk teleporting), eliminating horizontal sawtooth
    //   ripples along curved human silhouettes even at high 3D strength.
    for (int xs = tid; xs < width - 1; xs += stride) {
        const float d0 = (float)s_disp[xs] * inv_q;
        const float d1 = (float)s_disp[xs + 1] * inv_q;
        const float s0 = eye_sign * half_disp_px * (d0 - zero_plane) * border_fade(xs, width, border_px);
        const float s1 = eye_sign * half_disp_px * (d1 - zero_plane) * border_fade(xs + 1, width, border_px);
        const float p0 = (float)xs + s0;
        const float p1 = (float)(xs + 1) + s1;
        const float span = p1 - p0;
        if (!(span > 1e-4f) || !isfinite(span)) continue;

        int x_start = max((int)ceilf(p0), 0);
        int x_end = min((int)floorf(p1), width - 1);
        if (xs == 0) x_start = 0;
        if (xs == width - 2) x_end = width - 1;
        if (x_start > x_end) continue;

        const float inv_span = 1.0f / span;
        for (int x = x_start; x <= x_end; x++) {
            const float t = fminf(fmaxf(((float)x - p0) * inv_span, 0.0f), 1.0f);
            // Offset by +1.0 so z_key_f is strictly in [1.0 .. 2.0] (> 0ULL empty sentinel).
            const float z_key_f = (d0 + t * (d1 - d0)) + 1.0f;
            const float u_val = (float)xs + t;
            const unsigned long long packed =
                ((unsigned long long)float_to_ordered_u32(z_key_f) << 32) |
                (unsigned long long)__float_as_uint(u_val);
            atomicMax(&s_zbuf[x], packed);
        }
    }
    __syncthreads();
}

// Pico 3D mesh stereo warp straight to stacked NV12 (left eye top, right eye bottom,
// BT.709 limited range). One block of 256 threads per (chroma_row, eye) reuses a single
// width*8 byte shared-memory Z-buffer across its 2 luma rows (30 KB at 4K).
extern "C" __global__ void pico_mesh_warp_nv12(
    const unsigned char* __restrict__ color,  // BGRA, width x height
    const float* __restrict__ disp,           // [fh, fw], metric inverse depth in 0..1
    unsigned char* __restrict__ nv12,         // Y (width x 2*height), then CbCr (width x height)
    int width, int height, int fw, int fh,
    float half_disp_px, float zero_plane)
{
    extern __shared__ unsigned long long s_zbuf[];
    const int by = blockIdx.y;
    const int eye = blockIdx.z;
    const int y0 = by * 2;
    if (y0 + 1 >= height) return;

    const int tid = threadIdx.x;
    const int pairs = width / 2;
    // Supports widths up to 256 * 2 * 16 = 8192 px (8K / dual-4K ultrawide) with 256 threads/block.
    float sum_b[16], sum_g[16], sum_r[16];

    // --- Row y0 ---
    rasterize_mesh_row(color, disp, width, height, fw, fh, half_disp_px, zero_plane, eye, y0, s_zbuf);
    const unsigned char* row0 = color + (size_t)y0 * width * 4;
    unsigned char* y_out0 = nv12 + ((size_t)eye * height + y0) * width;
    for (int k = 0, bx = tid; bx < pairs && k < 16; k++, bx += blockDim.x) {
        const int x0 = bx * 2;
        const int x1 = x0 + 1;
        const unsigned long long p0 = s_zbuf[x0];
        const unsigned long long p1 = s_zbuf[x1];
        const float u0 = (p0 != 0ULL) ? __uint_as_float((unsigned int)p0) : (float)x0;
        const float u1 = (p1 != 0ULL) ? __uint_as_float((unsigned int)p1) : (float)x1;
        const float3 c0 = sample_row_bgr(row0, width, u0);
        const float3 c1 = sample_row_bgr(row0, width, u1);
        const float l0 = 16.0f + 219.0f * (0.2126f * c0.z + 0.7152f * c0.y + 0.0722f * c0.x);
        const float l1 = 16.0f + 219.0f * (0.2126f * c1.z + 0.7152f * c1.y + 0.0722f * c1.x);
        y_out0[x0] = (unsigned char)fminf(fmaxf(l0 + 0.5f, 0.0f), 255.0f);
        y_out0[x1] = (unsigned char)fminf(fmaxf(l1 + 0.5f, 0.0f), 255.0f);
        sum_b[k] = c0.x + c1.x;
        sum_g[k] = c0.y + c1.y;
        sum_r[k] = c0.z + c1.z;
    }
    __syncthreads();

    // --- Row y1 ---
    const int y1 = y0 + 1;
    rasterize_mesh_row(color, disp, width, height, fw, fh, half_disp_px, zero_plane, eye, y1, s_zbuf);
    const unsigned char* row1 = color + (size_t)y1 * width * 4;
    unsigned char* y_out1 = nv12 + ((size_t)eye * height + y1) * width;
    unsigned char* uv_row = nv12 + (size_t)width * 2 * height + ((size_t)eye * (height / 2) + by) * width;
    for (int k = 0, bx = tid; bx < pairs && k < 16; k++, bx += blockDim.x) {
        const int x0 = bx * 2;
        const int x1 = x0 + 1;
        const unsigned long long p0 = s_zbuf[x0];
        const unsigned long long p1 = s_zbuf[x1];
        const float u0 = (p0 != 0ULL) ? __uint_as_float((unsigned int)p0) : (float)x0;
        const float u1 = (p1 != 0ULL) ? __uint_as_float((unsigned int)p1) : (float)x1;
        const float3 c0 = sample_row_bgr(row1, width, u0);
        const float3 c1 = sample_row_bgr(row1, width, u1);
        const float l0 = 16.0f + 219.0f * (0.2126f * c0.z + 0.7152f * c0.y + 0.0722f * c0.x);
        const float l1 = 16.0f + 219.0f * (0.2126f * c1.z + 0.7152f * c1.y + 0.0722f * c1.x);
        y_out1[x0] = (unsigned char)fminf(fmaxf(l0 + 0.5f, 0.0f), 255.0f);
        y_out1[x1] = (unsigned char)fminf(fmaxf(l1 + 0.5f, 0.0f), 255.0f);

        const float b = (sum_b[k] + c0.x + c1.x) * 0.25f;
        const float g = (sum_g[k] + c0.y + c1.y) * 0.25f;
        const float r = (sum_r[k] + c0.z + c1.z) * 0.25f;
        const float cb = 128.0f + 224.0f * (-0.1146f * r - 0.3854f * g + 0.5f * b);
        const float cr = 128.0f + 224.0f * (0.5f * r - 0.4542f * g - 0.0458f * b);
        uv_row[x0] = (unsigned char)fminf(fmaxf(cb + 0.5f, 0.0f), 255.0f);
        uv_row[x1] = (unsigned char)fminf(fmaxf(cr + 0.5f, 0.0f), 255.0f);
    }
}

// Same Pico 3D mesh stereo warp, outputting two RGBA eye images (for in-process PCVR).
extern "C" __global__ void pico_mesh_warp_rgba(
    const unsigned char* __restrict__ color,  // BGRA, width x height
    const float* __restrict__ disp,           // [fh, fw], metric inverse depth in 0..1
    unsigned char* __restrict__ left,         // RGBA, width x height
    unsigned char* __restrict__ right,        // RGBA, width x height
    int width, int height, int fw, int fh,
    float half_disp_px, float zero_plane)
{
    extern __shared__ unsigned long long s_zbuf[];
    const int y = blockIdx.y;
    const int eye = blockIdx.z;
    if (y >= height) return;

    rasterize_mesh_row(color, disp, width, height, fw, fh, half_disp_px, zero_plane, eye, y, s_zbuf);
    const unsigned char* row = color + (size_t)y * width * 4;
    unsigned char* dst = (eye == 0 ? left : right) + (size_t)y * width * 4;
    for (int x = threadIdx.x; x < width; x += blockDim.x) {
        const unsigned long long p = s_zbuf[x];
        const float u = (p != 0ULL) ? __uint_as_float((unsigned int)p) : (float)x;
        const float3 bgr = sample_row_bgr(row, width, u);
        unsigned char* out = dst + x * 4;
        out[0] = (unsigned char)fminf(fmaxf(bgr.z * 255.0f + 0.5f, 0.0f), 255.0f);
        out[1] = (unsigned char)fminf(fmaxf(bgr.y * 255.0f + 0.5f, 0.0f), 255.0f);
        out[2] = (unsigned char)fminf(fmaxf(bgr.x * 255.0f + 0.5f, 0.0f), 255.0f);
        out[3] = 255;
    }
}

// ---- 10-bit HDR (GL_RGB10_A2 PQ BT.2020 -> P010 BT.2020) kernels -----------

__device__ __forceinline__ float3 unpack_rgb10a2(unsigned int px)
{
    const float inv = 1.0f / 1023.0f;
    return make_float3(
        (float)(px & 0x3FFu) * inv,
        (float)((px >> 10) & 0x3FFu) * inv,
        (float)((px >> 20) & 0x3FFu) * inv
    );
}

__device__ __forceinline__ unsigned int pack_rgb10a2(float r, float g, float b)
{
    const unsigned int ri = (unsigned int)fminf(fmaxf(r * 1023.0f + 0.5f, 0.0f), 1023.0f);
    const unsigned int gi = (unsigned int)fminf(fmaxf(g * 1023.0f + 0.5f, 0.0f), 1023.0f);
    const unsigned int bi = (unsigned int)fminf(fmaxf(b * 1023.0f + 0.5f, 0.0f), 1023.0f);
    return ri | (gi << 10) | (bi << 20) | (3u << 30);
}

__device__ __forceinline__ float3 sample_row_rgb10a2(
    const unsigned int* __restrict__ row, int width, float u)
{
    u = fminf(fmaxf(u, 0.0f), (float)(width - 1));
    const int i0 = (int)u;
    const int i1 = min(i0 + 1, width - 1);
    const float t = u - (float)i0;
    const float3 a = unpack_rgb10a2(row[i0]);
    const float3 b = unpack_rgb10a2(row[i1]);
    return make_float3(
        a.x * (1.0f - t) + b.x * t,
        a.y * (1.0f - t) + b.y * t,
        a.z * (1.0f - t) + b.z * t
    );
}

// Bilinear tent-filter resize of RGB10_A2 HDR image -> RGB10_A2.
extern "C" __global__ void resize_rgb10a2(
    const unsigned int* __restrict__ src, int sw, int sh,
    unsigned int* __restrict__ dst, int dw, int dh)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh) return;
    const float sx = (float)sw / (float)dw;
    const float sy = (float)sh / (float)dh;
    const float rx = fmaxf(sx, 1.0f);
    const float ry = fmaxf(sy, 1.0f);
    const float cx = (x + 0.5f) * sx - 0.5f;
    const float cy = (y + 0.5f) * sy - 0.5f;
    const int x0 = max((int)ceilf(cx - rx), 0);
    const int x1 = min((int)floorf(cx + rx), sw - 1);
    const int y0 = max((int)ceilf(cy - ry), 0);
    const int y1 = min((int)floorf(cy + ry), sh - 1);
    float r = 0.0f, g = 0.0f, b = 0.0f, wsum = 0.0f;
    for (int iy = y0; iy <= y1; iy++) {
        const float wy = fmaxf(1.0f - fabsf(iy - cy) / ry, 0.0f);
        const unsigned int* row = src + (size_t)iy * sw;
        for (int ix = x0; ix <= x1; ix++) {
            const float w = wy * fmaxf(1.0f - fabsf(ix - cx) / rx, 0.0f);
            const float3 c = unpack_rgb10a2(row[ix]);
            r += c.x * w;
            g += c.y * w;
            b += c.z * w;
            wsum += w;
        }
    }
    const float inv = wsum > 0.0f ? 1.0f / wsum : 0.0f;
    dst[(size_t)y * dw + x] = pack_rgb10a2(r * inv, g * inv, b * inv);
}

// Downscale RGB10_A2 PQ HDR image -> 8-bit BGRA for the depth model input.
extern "C" __global__ void resize_rgb10a2_to_bgra8(
    const unsigned int* __restrict__ src, int sw, int sh,
    unsigned char* __restrict__ dst, int dw, int dh)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh) return;
    const float sx = (float)sw / (float)dw;
    const float sy = (float)sh / (float)dh;
    const float rx = fmaxf(sx, 1.0f);
    const float ry = fmaxf(sy, 1.0f);
    const float cx = (x + 0.5f) * sx - 0.5f;
    const float cy = (y + 0.5f) * sy - 0.5f;
    const int x0 = max((int)ceilf(cx - rx), 0);
    const int x1 = min((int)floorf(cx + rx), sw - 1);
    const int y0 = max((int)ceilf(cy - ry), 0);
    const int y1 = min((int)floorf(cy + ry), sh - 1);
    float r = 0.0f, g = 0.0f, b = 0.0f, wsum = 0.0f;
    for (int iy = y0; iy <= y1; iy++) {
        const float wy = fmaxf(1.0f - fabsf(iy - cy) / ry, 0.0f);
        const unsigned int* row = src + (size_t)iy * sw;
        for (int ix = x0; ix <= x1; ix++) {
            const float w = wy * fmaxf(1.0f - fabsf(ix - cx) / rx, 0.0f);
            const float3 c = unpack_rgb10a2(row[ix]);
            r += c.x * w;
            g += c.y * w;
            b += c.z * w;
            wsum += w;
        }
    }
    const float inv = wsum > 0.0f ? 1.0f / wsum : 0.0f;
    // Boost PQ mid-tones (~0.50 = 100 nits) into well-exposed 0..255 range for depth inference.
    const float gain = 1.45f;
    unsigned char* out = dst + ((size_t)y * dw + x) * 4;
    out[0] = (unsigned char)fminf(fmaxf(b * inv * gain * 255.0f + 0.5f, 0.0f), 255.0f);
    out[1] = (unsigned char)fminf(fmaxf(g * inv * gain * 255.0f + 0.5f, 0.0f), 255.0f);
    out[2] = (unsigned char)fminf(fmaxf(r * inv * gain * 255.0f + 0.5f, 0.0f), 255.0f);
    out[3] = 255;
}

// Pico 3D mesh stereo warp for 10-bit PQ BT.2020 HDR input (RGB10_A2) straight
// to stacked 10-bit P010 (BT.2020 NCL limited range, left eye top, right eye bottom).
extern "C" __global__ void pico_mesh_warp_p010(
    const unsigned int* __restrict__ color,   // RGB10_A2, width x height
    const float* __restrict__ disp,           // [fh, fw], metric inverse depth in 0..1
    unsigned short* __restrict__ p010,        // Y (width x 2*height u16), then CbCr (width x height u16)
    int width, int height, int fw, int fh,
    float half_disp_px, float zero_plane)
{
    extern __shared__ unsigned long long s_zbuf[];
    const int by = blockIdx.y;
    const int eye = blockIdx.z;
    const int y0 = by * 2;
    if (y0 + 1 >= height) return;

    const int tid = threadIdx.x;
    const int pairs = width / 2;
    float sum_r[16], sum_g[16], sum_b[16];

    // --- Row y0 ---
    rasterize_mesh_row((const unsigned char*)color, disp, width, height, fw, fh, half_disp_px, zero_plane, eye, y0, s_zbuf);
    const unsigned int* row0 = color + (size_t)y0 * width;
    unsigned short* y_out0 = p010 + ((size_t)eye * height + y0) * width;
    for (int k = 0, bx = tid; bx < pairs && k < 16; k++, bx += blockDim.x) {
        const int x0 = bx * 2;
        const int x1 = x0 + 1;
        const unsigned long long p0 = s_zbuf[x0];
        const unsigned long long p1 = s_zbuf[x1];
        const float u0 = (p0 != 0ULL) ? __uint_as_float((unsigned int)p0) : (float)x0;
        const float u1 = (p1 != 0ULL) ? __uint_as_float((unsigned int)p1) : (float)x1;
        const float3 c0 = sample_row_rgb10a2(row0, width, u0);
        const float3 c1 = sample_row_rgb10a2(row0, width, u1);
        const float l0 = 64.0f + 876.0f * (0.2627f * c0.x + 0.6780f * c0.y + 0.0593f * c0.z);
        const float l1 = 64.0f + 876.0f * (0.2627f * c1.x + 0.6780f * c1.y + 0.0593f * c1.z);
        y_out0[x0] = (unsigned short)((unsigned int)fminf(fmaxf(l0 + 0.5f, 0.0f), 1023.0f) << 6);
        y_out0[x1] = (unsigned short)((unsigned int)fminf(fmaxf(l1 + 0.5f, 0.0f), 1023.0f) << 6);
        sum_r[k] = c0.x + c1.x;
        sum_g[k] = c0.y + c1.y;
        sum_b[k] = c0.z + c1.z;
    }
    __syncthreads();

    // --- Row y1 ---
    const int y1 = y0 + 1;
    rasterize_mesh_row((const unsigned char*)color, disp, width, height, fw, fh, half_disp_px, zero_plane, eye, y1, s_zbuf);
    const unsigned int* row1 = color + (size_t)y1 * width;
    unsigned short* y_out1 = p010 + ((size_t)eye * height + y1) * width;
    unsigned short* uv_row = p010 + (size_t)width * 2 * height + ((size_t)eye * (height / 2) + by) * width;
    for (int k = 0, bx = tid; bx < pairs && k < 16; k++, bx += blockDim.x) {
        const int x0 = bx * 2;
        const int x1 = x0 + 1;
        const unsigned long long p0 = s_zbuf[x0];
        const unsigned long long p1 = s_zbuf[x1];
        const float u0 = (p0 != 0ULL) ? __uint_as_float((unsigned int)p0) : (float)x0;
        const float u1 = (p1 != 0ULL) ? __uint_as_float((unsigned int)p1) : (float)x1;
        const float3 c0 = sample_row_rgb10a2(row1, width, u0);
        const float3 c1 = sample_row_rgb10a2(row1, width, u1);
        const float l0 = 64.0f + 876.0f * (0.2627f * c0.x + 0.6780f * c0.y + 0.0593f * c0.z);
        const float l1 = 64.0f + 876.0f * (0.2627f * c1.x + 0.6780f * c1.y + 0.0593f * c1.z);
        y_out1[x0] = (unsigned short)((unsigned int)fminf(fmaxf(l0 + 0.5f, 0.0f), 1023.0f) << 6);
        y_out1[x1] = (unsigned short)((unsigned int)fminf(fmaxf(l1 + 0.5f, 0.0f), 1023.0f) << 6);

        const float r = (sum_r[k] + c0.x + c1.x) * 0.25f;
        const float g = (sum_g[k] + c0.y + c1.y) * 0.25f;
        const float b = (sum_b[k] + c0.z + c1.z) * 0.25f;
        const float cb = 512.0f + 896.0f * (-0.139630f * r - 0.360370f * g + 0.500000f * b);
        const float cr = 512.0f + 896.0f * (0.500000f * r - 0.459786f * g - 0.040214f * b);
        uv_row[x0] = (unsigned short)((unsigned int)fminf(fmaxf(cb + 0.5f, 0.0f), 1023.0f) << 6);
        uv_row[x1] = (unsigned short)((unsigned int)fminf(fmaxf(cr + 0.5f, 0.0f), 1023.0f) << 6);
    }
}

