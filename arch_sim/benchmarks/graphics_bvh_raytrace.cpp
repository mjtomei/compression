// graphics_bvh_raytrace.cpp
// Real 3D Graphics / BVH Ray Tracing + RGBA8 Color & FP32 Z-Buffer Workload (~55 MB working set).
// Builds a real 120K-triangle scene + 32B/64B BVH acceleration tree and traces primary + shadow + bounce rays.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct Vec3 {
    float x, y, z;
    Vec3 operator+(const Vec3 &o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3 &o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
};

static inline float dot3(const Vec3 &a, const Vec3 &b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline Vec3 cross3(const Vec3 &a, const Vec3 &b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static inline Vec3 norm3(const Vec3 &v) {
    float inv = 1.0f / sqrtf(dot3(v, v) + 1e-12f);
    return v * inv;
}

struct AABB {
    Vec3 bmin{1e30f, 1e30f, 1e30f}, bmax{-1e30f, -1e30f, -1e30f};
    void grow(const Vec3 &p) {
        bmin.x = std::min(bmin.x, p.x); bmin.y = std::min(bmin.y, p.y); bmin.z = std::min(bmin.z, p.z);
        bmax.x = std::max(bmax.x, p.x); bmax.y = std::max(bmax.y, p.y); bmax.z = std::max(bmax.z, p.z);
    }
};

struct alignas(64) Tri {
    Vec3 v0, v1, v2;
    Vec3 centroid;
    uint32_t mat_id;
    uint32_t pad[3];
};

struct alignas(32) BvhNode {
    Vec3 bmin;
    uint32_t left_or_first;
    Vec3 bmax;
    uint32_t count; // 0 => interior node (children at left_or_first, left_or_first+1)
};

static std::vector<Tri> g_tris;
static std::vector<uint32_t> g_idx;
static std::vector<BvhNode> g_nodes;

static uint32_t build_bvh(uint32_t first, uint32_t count) {
    uint32_t nid = (uint32_t)g_nodes.size();
    g_nodes.push_back({});
    AABB box;
    for (uint32_t i = 0; i < count; i++) {
        const Tri &t = g_tris[g_idx[first + i]];
        box.grow(t.v0); box.grow(t.v1); box.grow(t.v2);
    }
    g_nodes[nid].bmin = box.bmin;
    g_nodes[nid].bmax = box.bmax;
    if (count <= 4) {
        g_nodes[nid].left_or_first = first;
        g_nodes[nid].count = count;
        return nid;
    }
    Vec3 ext = box.bmax - box.bmin;
    int axis = (ext.y > ext.x && ext.y > ext.z) ? 1 : (ext.z > ext.x ? 2 : 0);
    float split = (axis == 0 ? 0.5f * (box.bmin.x + box.bmax.x)
                   : (axis == 1 ? 0.5f * (box.bmin.y + box.bmax.y) : 0.5f * (box.bmin.z + box.bmax.z)));
    uint32_t mid = first;
    for (uint32_t i = first; i < first + count; i++) {
        const Vec3 &c = g_tris[g_idx[i]].centroid;
        float v = (axis == 0 ? c.x : (axis == 1 ? c.y : c.z));
        if (v < split) std::swap(g_idx[i], g_idx[mid++]);
    }
    if (mid == first || mid == first + count) mid = first + count / 2;
    uint32_t left_id = build_bvh(first, mid - first);
    (void)build_bvh(mid, first + count - mid);
    g_nodes[nid].left_or_first = left_id;
    g_nodes[nid].count = 0;
    return nid;
}

static inline bool hit_aabb(const BvhNode &n, const Vec3 &ro, const Vec3 &inv_d, float tmax) {
    float tx1 = (n.bmin.x - ro.x) * inv_d.x, tx2 = (n.bmax.x - ro.x) * inv_d.x;
    float tmin = std::min(tx1, tx2), tmax_ = std::max(tx1, tx2);
    float ty1 = (n.bmin.y - ro.y) * inv_d.y, ty2 = (n.bmax.y - ro.y) * inv_d.y;
    tmin = std::max(tmin, std::min(ty1, ty2)); tmax_ = std::min(tmax_, std::max(ty1, ty2));
    float tz1 = (n.bmin.z - ro.z) * inv_d.z, tz2 = (n.bmax.z - ro.z) * inv_d.z;
    tmin = std::max(tmin, std::min(tz1, tz2)); tmax_ = std::min(tmax_, std::max(tz1, tz2));
    return tmax_ >= std::max(0.0f, tmin) && tmin < tmax;
}

static bool trace_ray(const Vec3 &ro, const Vec3 &rd, float &best_t, Vec3 &hit_n, uint32_t &hit_mat) {
    Vec3 inv_d{1.0f / (rd.x + 1e-12f), 1.0f / (rd.y + 1e-12f), 1.0f / (rd.z + 1e-12f)};
    uint32_t stack[64];
    int sp = 0;
    stack[sp++] = 0;
    bool hit = false;
    while (sp > 0) {
        const BvhNode &n = g_nodes[stack[--sp]];
        if (!hit_aabb(n, ro, inv_d, best_t)) continue;
        if (n.count > 0) {
            for (uint32_t i = 0; i < n.count; i++) {
                const Tri &tr = g_tris[g_idx[n.left_or_first + i]];
                Vec3 e1 = tr.v1 - tr.v0, e2 = tr.v2 - tr.v0;
                Vec3 h = cross3(rd, e2);
                float a = dot3(e1, h);
                if (fabsf(a) < 1e-7f) continue;
                float f = 1.0f / a;
                Vec3 s = ro - tr.v0;
                float u = f * dot3(s, h);
                if (u < 0.0f || u > 1.0f) continue;
                Vec3 q = cross3(s, e1);
                float v = f * dot3(rd, q);
                if (v < 0.0f || u + v > 1.0f) continue;
                float t = f * dot3(e2, q);
                if (t > 1e-4f && t < best_t) {
                    best_t = t;
                    hit_n = norm3(cross3(e1, e2));
                    hit_mat = tr.mat_id;
                    hit = true;
                }
            }
        } else {
            stack[sp++] = n.left_or_first;
            stack[sp++] = n.left_or_first + 1;
        }
    }
    return hit;
}

int main() {
    // Build a 140K-triangle procedural 3D terrain + spheres scene (~15 MB tris + ~8 MB BVH + 16 MB frame/Z buffers!)
    constexpr int GRID = 260; // 260*260*2 = 135,200 triangles
    g_tris.reserve(GRID * GRID * 2);
    auto height = [](float x, float z) -> float {
        return 0.6f * sinf(x * 0.4f) * cosf(z * 0.4f) + 0.2f * sinf(x * 1.7f + z * 1.3f);
    };
    for (int gz = 0; gz < GRID; gz++) {
        for (int gx = 0; gx < GRID; gx++) {
            float x0 = (gx - GRID * 0.5f) * 0.15f, x1 = x0 + 0.15f;
            float z0 = (gz - GRID * 0.5f) * 0.15f, z1 = z0 + 0.15f;
            Vec3 p00{x0, height(x0, z0), z0}, p10{x1, height(x1, z0), z0};
            Vec3 p01{x0, height(x0, z1), z1}, p11{x1, height(x1, z1), z1};
            Tri t1{p00, p10, p11, (p00 + p10 + p11) * (1.0f / 3.0f), (uint32_t)((gx + gz) & 7), {}};
            Tri t2{p00, p11, p01, (p00 + p11 + p01) * (1.0f / 3.0f), (uint32_t)((gx * 3 + gz) & 7), {}};
            g_tris.push_back(t1);
            g_tris.push_back(t2);
        }
    }
    g_idx.resize(g_tris.size());
    for (size_t i = 0; i < g_idx.size(); i++) g_idx[i] = (uint32_t)i;
    g_nodes.reserve(g_tris.size() * 2);
    build_bvh(0, (uint32_t)g_tris.size());

    // 1920x1080 RGBA8 color framebuffer (8.3 MB) + FP32 Z-buffer (8.3 MB) + Normal G-buffer (24.9 MB)
    constexpr int W = 1920, H = 1080;
    std::vector<uint32_t> rgba((size_t)W * H, 0xFF102030u);
    std::vector<float> zbuf((size_t)W * H, 1e30f);
    std::vector<Vec3> gnorm((size_t)W * H, {0, 1, 0});

    Vec3 cam{0.0f, 6.0f, -14.0f};
    Vec3 light = norm3({0.5f, 0.8f, -0.3f});
    uint64_t acc = 0;

    // Render tiled 16x16 blocks with primary + secondary bounce rays
    for (int ty = 0; ty < H; ty += 16) {
        for (int tx = 0; tx < W; tx += 16) {
            for (int y = ty; y < std::min(H, ty + 16); y++) {
                for (int x = tx; x < std::min(W, tx + 16); x++) {
                    float u = ((float)x / (float)W - 0.5f) * 1.77f;
                    float v = (0.5f - (float)y / (float)H);
                    Vec3 rd = norm3({u, v - 0.25f, 1.0f});
                    float t = 1e30f;
                    Vec3 n{0, 1, 0};
                    uint32_t mat = 0;
                    size_t pidx = (size_t)y * W + x;
                    if (trace_ray(cam, rd, t, n, mat)) {
                        zbuf[pidx] = t;
                        gnorm[pidx] = n;
                        float diff = std::max(0.12f, dot3(n, light));
                        // Reflection / shadow bounce ray
                        Vec3 hp = cam + rd * t + n * 0.002f;
                        float st = 1e30f; Vec3 sn; uint32_t sm;
                        if (trace_ray(hp, light, st, sn, sm)) diff *= 0.35f;
                        uint8_t r = (uint8_t)std::min(255.0f, diff * (120.0f + (mat & 3) * 40.0f));
                        uint8_t g = (uint8_t)std::min(255.0f, diff * (140.0f + ((mat >> 1) & 3) * 35.0f));
                        uint8_t b = (uint8_t)std::min(255.0f, diff * (160.0f + ((mat >> 2) & 1) * 70.0f));
                        rgba[pidx] = (0xFFu << 24) | ((uint32_t)b << 16) | ((uint32_t)g << 8) | r;
                        acc += rgba[pidx];
                    }
                }
            }
        }
    }
    printf("BVH_RT_DONE tris=%zu nodes=%zu acc=%llu\n", g_tris.size(), g_nodes.size(), (unsigned long long)acc);
    return 0;
}
