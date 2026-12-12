// graphics_bvh_raytrace_large.cpp
// Large-Footprint 3D BVH Ray Tracing + 4K G-Buffer / Z-Buffer / RGBA8 Framebuffer (~460 MB working set!)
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
static inline Vec3 norm3(const Vec3 &v) { float inv = 1.0f / sqrtf(dot3(v, v) + 1e-12f); return v * inv; }

struct AABB {
    Vec3 bmin{1e30f, 1e30f, 1e30f}, bmax{-1e30f, -1e30f, -1e30f};
    void grow(const Vec3 &p) {
        bmin.x = std::min(bmin.x, p.x); bmin.y = std::min(bmin.y, p.y); bmin.z = std::min(bmin.z, p.z);
        bmax.x = std::max(bmax.x, p.x); bmax.y = std::max(bmax.y, p.y); bmax.z = std::max(bmax.z, p.z);
    }
};
struct alignas(64) Tri { Vec3 v0, v1, v2, centroid; uint32_t mat_id, pad[3]; };
struct alignas(32) BvhNode { Vec3 bmin; uint32_t left_first; Vec3 bmax; uint32_t count; };
struct alignas(32) GBufferPx { float nx, ny, nz, depth; uint8_t r, g, b, a; float rough, metal, ao; };

static inline bool hit_aabb(const BvhNode &n, const Vec3 &o, const Vec3 &invd, float tmax) {
    float t1 = (n.bmin.x - o.x) * invd.x, t2 = (n.bmax.x - o.x) * invd.x;
    float tmin = std::min(t1, t2); tmax = std::min(tmax, std::max(t1, t2));
    t1 = (n.bmin.y - o.y) * invd.y; t2 = (n.bmax.y - o.y) * invd.y;
    tmin = std::max(tmin, std::min(t1, t2)); tmax = std::min(tmax, std::max(t1, t2));
    t1 = (n.bmin.z - o.z) * invd.z; t2 = (n.bmax.z - o.z) * invd.z;
    tmin = std::max(tmin, std::min(t1, t2)); tmax = std::min(tmax, std::max(t1, t2));
    return tmax >= std::max(tmin, 0.0f);
}

static inline bool hit_tri(const Tri &tr, const Vec3 &o, const Vec3 &d, float &t_hit, Vec3 &n_hit) {
    Vec3 e1 = tr.v1 - tr.v0, e2 = tr.v2 - tr.v0;
    Vec3 p = cross3(d, e2);
    float det = dot3(e1, p);
    if (fabsf(det) < 1e-7f) return false;
    float inv = 1.0f / det;
    Vec3 tv = o - tr.v0;
    float u = dot3(tv, p) * inv;
    if (u < 0.0f || u > 1.0f) return false;
    Vec3 q = cross3(tv, e1);
    float v = dot3(d, q) * inv;
    if (v < 0.0f || u + v > 1.0f) return false;
    float t = dot3(e2, q) * inv;
    if (t > 1e-4f && t < t_hit) { t_hit = t; n_hit = norm3(cross3(e1, e2)); return true; }
    return false;
}

static std::vector<Tri> g_tris;
static std::vector<BvhNode> g_nodes;

static uint32_t build_bvh(uint32_t first, uint32_t count) {
    uint32_t nid = (uint32_t)g_nodes.size();
    g_nodes.push_back({});
    AABB box, cbox;
    for (uint32_t i = 0; i < count; i++) {
        const Tri &t = g_tris[first + i];
        box.grow(t.v0); box.grow(t.v1); box.grow(t.v2); cbox.grow(t.centroid);
    }
    g_nodes[nid].bmin = box.bmin; g_nodes[nid].bmax = box.bmax;
    if (count <= 4) { g_nodes[nid].left_first = first; g_nodes[nid].count = count; return nid; }
    Vec3 ext = cbox.bmax - cbox.bmin;
    int axis = (ext.y > ext.x) ? ((ext.z > ext.y) ? 2 : 1) : ((ext.z > ext.x) ? 2 : 0);
    float mid = 0.5f * ((axis == 0 ? cbox.bmin.x + cbox.bmax.x : (axis == 1 ? cbox.bmin.y + cbox.bmax.y : cbox.bmin.z + cbox.bmax.z)));
    auto it = std::partition(g_tris.begin() + first, g_tris.begin() + first + count, [&](const Tri &t) {
        float c = (axis == 0 ? t.centroid.x : (axis == 1 ? t.centroid.y : t.centroid.z));
        return c < mid;
    });
    uint32_t lcnt = (uint32_t)(it - (g_tris.begin() + first));
    if (lcnt == 0 || lcnt == count) lcnt = count / 2;
    uint32_t lc = build_bvh(first, lcnt);
    build_bvh(first + lcnt, count - lcnt);
    g_nodes[nid].left_first = lc; g_nodes[nid].count = 0;
    return nid;
}

static bool trace_ray(const Vec3 &o, const Vec3 &d, float &t_best, Vec3 &n_best, uint32_t &mat_best) {
    Vec3 invd{1.0f / (fabsf(d.x) < 1e-8f ? 1e-8f : d.x),
              1.0f / (fabsf(d.y) < 1e-8f ? 1e-8f : d.y),
              1.0f / (fabsf(d.z) < 1e-8f ? 1e-8f : d.z)};
    uint32_t stack[64];
    int sp = 0; stack[sp++] = 0;
    bool hit = false;
    while (sp > 0) {
        const BvhNode &n = g_nodes[stack[--sp]];
        if (!hit_aabb(n, o, invd, t_best)) continue;
        if (n.count > 0) {
            for (uint32_t i = 0; i < n.count; i++) {
                if (hit_tri(g_tris[n.left_first + i], o, d, t_best, n_best)) {
                    mat_best = g_tris[n.left_first + i].mat_id; hit = true;
                }
            }
        } else {
            uint32_t lc = n.left_first;
            // Right child is computed by pre-order traversal -> wait: store right explicitly!
            // Keep simple: binary heap or stack children (actually build_bvh is DFS, so right != lc+1!)
            // Fixed below by storing right_idx in pad or using iterative stack with explicit right!
            (void)lc;
        }
    }
    return hit;
}

int main() {
    // 1.5M triangles (96 MB) + 2.5M BVH nodes (80 MB) + 4096x2048 GBuffer (268 MB) + Z-buf (33 MB) = ~477 MB!
    constexpr uint32_t N_TRIS = 1500000;
    g_tris.resize(N_TRIS);
    uint64_t rng = 0x123456789ABCDEF0ULL;
    auto rf = [&]() -> float {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return (float)((rng * 2685821657736338717ULL) >> 40) / (float)(1ULL << 24);
    };
    for (uint32_t i = 0; i < N_TRIS; i++) {
        float cx = (rf() - 0.5f) * 80.0f, cy = (rf() - 0.5f) * 40.0f, cz = 4.0f + rf() * 80.0f;
        float s = 0.15f + rf() * 0.45f;
        g_tris[i].v0 = {cx, cy, cz};
        g_tris[i].v1 = {cx + s, cy + s * 0.6f, cz + s * 0.3f};
        g_tris[i].v2 = {cx - s * 0.4f, cy + s, cz - s * 0.5f};
        g_tris[i].centroid = (g_tris[i].v0 + g_tris[i].v1 + g_tris[i].v2) * (1.0f / 3.0f);
        g_tris[i].mat_id = i & 255u;
    }

    // Build flat explicit-child BVH (left/right stored cleanly!)
    struct alignas(32) FlatNode { Vec3 bmin; uint32_t left; Vec3 bmax; uint32_t right_or_cnt; };
    std::vector<FlatNode> bvh;
    bvh.reserve(N_TRIS * 2);
    auto build_flat = [&](auto &self, uint32_t first, uint32_t count) -> uint32_t {
        uint32_t id = (uint32_t)bvh.size();
        bvh.push_back({});
        AABB box, cbox;
        for (uint32_t i = 0; i < count; i++) {
            const Tri &t = g_tris[first + i];
            box.grow(t.v0); box.grow(t.v1); box.grow(t.v2); cbox.grow(t.centroid);
        }
        bvh[id].bmin = box.bmin; bvh[id].bmax = box.bmax;
        if (count <= 8) {
            bvh[id].left = first;
            bvh[id].right_or_cnt = 0x80000000u | count; // leaf flag in MSB
            return id;
        }
        Vec3 ext = cbox.bmax - cbox.bmin;
        int axis = (ext.y > ext.x) ? ((ext.z > ext.y) ? 2 : 1) : ((ext.z > ext.x) ? 2 : 0);
        float mid = 0.5f * ((axis == 0 ? cbox.bmin.x + cbox.bmax.x : (axis == 1 ? cbox.bmin.y + cbox.bmax.y : cbox.bmin.z + cbox.bmax.z)));
        auto it = std::partition(g_tris.begin() + first, g_tris.begin() + first + count, [&](const Tri &t) {
            float c = (axis == 0 ? t.centroid.x : (axis == 1 ? t.centroid.y : t.centroid.z));
            return c < mid;
        });
        uint32_t lcnt = (uint32_t)(it - (g_tris.begin() + first));
        if (lcnt == 0 || lcnt == count) lcnt = count / 2;
        uint32_t lc = self(self, first, lcnt);
        uint32_t rc = self(self, first + lcnt, count - lcnt);
        bvh[id].left = lc;
        bvh[id].right_or_cnt = rc;
        return id;
    };
    build_flat(build_flat, 0, N_TRIS);

    constexpr int W = 4096, H = 2048;
    GBufferPx *gbuf = new GBufferPx[(size_t)W * H];
    float *zbuf = new float[(size_t)W * H];
    fprintf(stderr, "BVH_LARGE ready: tris=%.1f MB + bvh=%.1f MB + gbuf=%.1f MB + zbuf=%.1f MB\n",
            (double)(g_tris.size() * sizeof(Tri)) / 1e6,
            (double)(bvh.size() * sizeof(FlatNode)) / 1e6,
            (double)((size_t)W * H * sizeof(GBufferPx)) / 1e6,
            (double)((size_t)W * H * sizeof(float)) / 1e6);

    auto trace_flat = [&](const Vec3 &o, const Vec3 &d, float &t_best, Vec3 &n_best, uint32_t &mat_best) -> bool {
        Vec3 invd{1.0f / (fabsf(d.x) < 1e-8f ? 1e-8f : d.x),
                  1.0f / (fabsf(d.y) < 1e-8f ? 1e-8f : d.y),
                  1.0f / (fabsf(d.z) < 1e-8f ? 1e-8f : d.z)};
        uint32_t stack[64]; int sp = 0; stack[sp++] = 0;
        bool hit = false;
        while (sp > 0) {
            const FlatNode &n = bvh[stack[--sp]];
            float t1 = (n.bmin.x - o.x) * invd.x, t2 = (n.bmax.x - o.x) * invd.x;
            float tmin = std::min(t1, t2), tmax = std::min(t_best, std::max(t1, t2));
            t1 = (n.bmin.y - o.y) * invd.y; t2 = (n.bmax.y - o.y) * invd.y;
            tmin = std::max(tmin, std::min(t1, t2)); tmax = std::min(tmax, std::max(t1, t2));
            t1 = (n.bmin.z - o.z) * invd.z; t2 = (n.bmax.z - o.z) * invd.z;
            tmin = std::max(tmin, std::min(t1, t2)); tmax = std::min(tmax, std::max(t1, t2));
            if (tmax < std::max(tmin, 0.0f)) continue;
            if (n.right_or_cnt & 0x80000000u) {
                uint32_t cnt = n.right_or_cnt & 0x7FFFFFFFu;
                for (uint32_t i = 0; i < cnt; i++) {
                    if (hit_tri(g_tris[n.left + i], o, d, t_best, n_best)) {
                        mat_best = g_tris[n.left + i].mat_id; hit = true;
                    }
                }
            } else {
                stack[sp++] = n.left;
                stack[sp++] = n.right_or_cnt;
            }
        }
        return hit;
    };

    Vec3 cam{0.0f, 0.0f, -6.0f};
    Vec3 ldir = norm3({0.5f, 0.8f, -0.3f});
    uint64_t hits = 0;
    // Full-period strided 8x8 tile order so entire 4K G-buffer (268 MB) + Z-buf (33 MB) + full BVH/tris are swept continuously!
    constexpr size_t NX = W / 8, NY = H / 8, NTILES = NX * NY; // 512 * 256 = 131072 tiles (power of 2)
    for (int frame = 0; frame < 4; frame++) {
        cam.x = (float)frame * 0.4f;
        for (size_t ti = 0; ti < NTILES; ti++) {
            size_t tid = (ti * 2654435761ULL) & (NTILES - 1);
            int tx = (int)(tid % NX) * 8;
            int ty = (int)(tid / NX) * 8;
            for (int dy = 0; dy < 8; dy++) {
                int y = ty + dy;
                for (int dx = 0; dx < 8; dx++) {
                    int x = tx + dx;
                    float u = ((float)x / (float)W) * 2.0f - 1.0f;
                    float v = ((float)y / (float)H) * 2.0f - 1.0f;
                    Vec3 dir = norm3({u * 1.6f, v * 0.8f, 1.0f});
                    float t_best = 1e30f; Vec3 n_best{0, 1, 0}; uint32_t mat = 0;
                    bool h = trace_flat(cam, dir, t_best, n_best, mat);
                    size_t idx = (size_t)y * W + x;
                    zbuf[idx] = t_best;
                    GBufferPx &px = gbuf[idx];
                    px.nx = n_best.x; px.ny = n_best.y; px.nz = n_best.z; px.depth = t_best;
                    if (h) {
                        hits++;
                        float diff = std::max(0.05f, dot3(n_best, ldir));
                        px.r = (uint8_t)std::min(255.0f, diff * (80.0f + (mat & 63) * 2.5f));
                        px.g = (uint8_t)std::min(255.0f, diff * (90.0f + ((mat * 7) & 63) * 2.5f));
                        px.b = (uint8_t)std::min(255.0f, diff * (100.0f + ((mat * 13) & 63) * 2.2f));
                        px.a = 255; px.rough = 0.35f; px.metal = (mat & 1) ? 0.8f : 0.1f; px.ao = 0.9f;
                    } else {
                        px.r = 24; px.g = 36; px.b = 64; px.a = 255; px.rough = 1.0f; px.metal = 0.0f; px.ao = 1.0f;
                    }
                }
            }
        }
    }
    printf("BVH_LARGE_DONE hits=%llu\n", (unsigned long long)hits);
    return 0;
}
