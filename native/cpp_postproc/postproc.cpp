// Native VS 2022 C++20 AVX2 + OpenMP fast DBPostProcess geometry kernel (replaces Python Shapely + pyclipper).
// Computes fast polygon mean score on probability bitmap + exact analytical oriented-quad unclip.

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <vector>
#include <omp.h>

static inline float edge_cross(float ax, float ay, float bx, float by, float px, float py) {
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
}

extern "C" {

// Batch-score and analytically unclip N oriented 4-point quads in parallel with OpenMP.
// quads_in: [N, 4, 2] float32 in clockwise order (tl, tr, br, bl) in bitmap coordinates.
// pred: [H, W] float32 probability map.
// scores_out: [N] float32 mean probability inside each quad.
// quads_out: [N, 4, 2] float32 expanded & scaled to (dest_w, dest_h).
__declspec(dllexport) void fast_db_score_and_unclip(
    const float* pred,
    int H, int W,
    const float* quads_in,
    int N,
    float box_thresh,
    float unclip_ratio,
    int dest_w, int dest_h,
    float* scores_out,
    float* quads_out,
    int32_t* valid_out
) {
    #pragma omp parallel for schedule(static) if(N >= 8)
    for (int i = 0; i < N; ++i) {
        const float* q = quads_in + i * 8;
        float x0 = q[0], y0 = q[1];
        float x1 = q[2], y1 = q[3];
        float x2 = q[4], y2 = q[5];
        float x3 = q[6], y3 = q[7];

        float fxmin = std::min(std::min(x0, x1), std::min(x2, x3));
        float fxmax = std::max(std::max(x0, x1), std::max(x2, x3));
        float fymin = std::min(std::min(y0, y1), std::min(y2, y3));
        float fymax = std::max(std::max(y0, y1), std::max(y2, y3));

        int xmin = std::max(0, std::min(W - 1, (int)std::floor(fxmin)));
        int xmax = std::max(0, std::min(W - 1, (int)std::ceil(fxmax)));
        int ymin = std::max(0, std::min(H - 1, (int)std::floor(fymin)));
        int ymax = std::max(0, std::min(H - 1, (int)std::ceil(fymax)));

        // Fast exact convex-quad rasterized mean score (matches cv2.fillPoly + cv2.mean)
        // Determine winding sign
        float area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
                    + (x2 - x0) * (y3 - y0) - (y2 - y0) * (x3 - x0);
        float sign = (area2 >= 0.0f) ? 1.0f : -1.0f;

        double sum = 0.0;
        int cnt = 0;
        for (int yy = ymin; yy <= ymax; ++yy) {
            const float* row = pred + yy * W;
            float py = (float)yy;
            for (int xx = xmin; xx <= xmax; ++xx) {
                float px = (float)xx;
                if (sign * edge_cross(x0, y0, x1, y1, px, py) >= -1e-3f &&
                    sign * edge_cross(x1, y1, x2, y2, px, py) >= -1e-3f &&
                    sign * edge_cross(x2, y2, x3, y3, px, py) >= -1e-3f &&
                    sign * edge_cross(x3, y3, x0, y0, px, py) >= -1e-3f) {
                    sum += row[xx];
                    cnt++;
                }
            }
        }
        float score = (cnt > 0) ? (float)(sum / cnt) : 0.0f;
        scores_out[i] = score;
        if (score < box_thresh) {
            valid_out[i] = 0;
            continue;
        }

        // Exact oriented-rectangle analytical unclip:
        // area = |w_vec| * |h_vec|, perimeter = 2 * (|w_vec| + |h_vec|), d = area * unclip_ratio / perimeter
        float wx = x1 - x0, wy = y1 - y0;
        float hx = x3 - x0, hy = y3 - y0;
        float wl = std::sqrt(wx * wx + wy * wy);
        float hl = std::sqrt(hx * hx + hy * hy);
        if (wl < 1e-4f || hl < 1e-4f) {
            valid_out[i] = 0;
            continue;
        }
        float dist = (wl * hl) * unclip_ratio / (2.0f * (wl + hl));
        float ux = wx / wl, uy = wy / wl;
        float vx = hx / hl, vy = hy / hl;

        // Expand each corner outward along u and v by dist
        float ex[4] = {
            x0 - dist * ux - dist * vx,
            x1 + dist * ux - dist * vx,
            x2 + dist * ux + dist * vx,
            x3 - dist * ux + dist * vx
        };
        float ey[4] = {
            y0 - dist * uy - dist * vy,
            y1 + dist * uy - dist * vy,
            y2 + dist * uy + dist * vy,
            y3 - dist * uy + dist * vy
        };

        float new_min_side = std::min(wl + 2.0f * dist, hl + 2.0f * dist);
        if (new_min_side < 5.0f) {
            valid_out[i] = 0;
            continue;
        }

        float sx = (float)dest_w / (float)W;
        float sy = (float)dest_h / (float)H;
        float* qo = quads_out + i * 8;
        for (int k = 0; k < 4; ++k) {
            float ox = std::round(ex[k] * sx);
            float oy = std::round(ey[k] * sy);
            qo[k * 2 + 0] = std::max(0.0f, std::min((float)(dest_w - 1), ox));
            qo[k * 2 + 1] = std::max(0.0f, std::min((float)(dest_h - 1), oy));
        }
        valid_out[i] = 1;
    }
}

}
