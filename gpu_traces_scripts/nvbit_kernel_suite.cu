// 9 Representative Real CUDA Kernels for Accel-Sim NVBit SASS Trace Capture + Exact Virtual-Address Page Maps!
// Vectorized 128-bit/64-bit loads where realistic (GEMV, Attention, AdamW, VectorTopK) so NVBit traces
// capture genuine HBM-bandwidth-bound SASS memory traffic cleanly & compactly for Accel-Sim Tier A!
//
// Compile on legion-wsl (RTX 3080, SM 8.6):
//   nvcc -O3 -arch=sm_86 -std=c++17 nvbit_kernel_suite.cu -o nvbit_kernel_suite -lcufft

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cufft.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

struct BufRec {
    std::string name;
    std::string dtype;
    uint64_t vaddr;
    size_t nbytes;
    std::string filename;
};

static void dump_buf(const std::string &out_dir, const std::string &name, const std::string &dtype,
                     const void *d_ptr, size_t nbytes, std::vector<BufRec> &recs) {
    std::string fn = "buf_" + name + ".bin";
    std::vector<uint8_t> h(nbytes);
    CUDA_CHECK(cudaMemcpy(h.data(), d_ptr, nbytes, cudaMemcpyDeviceToHost));
    std::ofstream f(out_dir + "/" + fn, std::ios::binary);
    f.write(reinterpret_cast<const char*>(h.data()), h.size());
    recs.push_back({name, dtype, (uint64_t)(uintptr_t)d_ptr, nbytes, fn});
}

static void write_buf_index(const std::string &out_dir, const std::string &kname, const std::vector<BufRec> &recs) {
    std::ofstream f(out_dir + "/buffers_index.json");
    f << "{\n  \"kernel\": \"" << kname << "\",\n  \"buffers\": [\n";
    for (size_t i = 0; i < recs.size(); ++i) {
        const auto &r = recs[i];
        f << "    {\"name\": \"" << r.name << "\", \"dtype\": \"" << r.dtype
          << "\", \"vaddr_dec\": " << r.vaddr
          << ", \"vaddr_hex\": \"0x" << std::hex << r.vaddr << std::dec
          << "\", \"size_bytes\": " << r.nbytes
          << ", \"file\": \"" << r.filename << "\"}" << (i + 1 < recs.size() ? "," : "") << "\n";
    }
    f << "  ]\n}\n";
}

static float rand_gauss(uint64_t &st) {
    auto u = [&]() {
        st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
        return (float)(((st * 0x2545F4914F6CDD1DULL) >> 40) + 1) / 16777217.0f;
    };
    float u1 = u(), u2 = u();
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}

// ============================================================================
// 1. gemv_bf16: Vectorized LDG.E.128 LLM Decode BF16 GEMV (M=1024, K=4096 = 8 MB W)
// ============================================================================
__global__ void gemv_bf16_kernel(int M, int K_vec8, const uint4 *W, const uint4 *x, __nv_bfloat16 *y) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= M) return;
    int lane = threadIdx.x;
    const uint4 *wrow = W + (size_t)row * K_vec8;
    float acc = 0.0f;
    for (int k = lane; k < K_vec8; k += 32) {
        uint4 wv = wrow[k];
        uint4 xv = x[k];
        const __nv_bfloat162 *wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162 *xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wb[j]);
            float2 xf = __bfloat1622float2(xb[j]);
            acc += wf.x * xf.x + wf.y * xf.y;
        }
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    if (lane == 0) y[row] = __float2bfloat16(acc);
}

static void run_gemv_bf16(const std::string &out_dir) {
    const int M = 1024, K = 4096; // 8 MB BF16 weights, 128-bit vectorized loads!
    std::vector<__nv_bfloat16> hW((size_t)M * K), hx(K);
    uint64_t st = 101;
    for (size_t i = 0; i < hW.size(); ++i) hW[i] = __float2bfloat16(0.022f * rand_gauss(st));
    for (int i = 0; i < K; ++i) hx[i] = __float2bfloat16(0.35f * rand_gauss(st));

    __nv_bfloat16 *dW, *dx, *dy;
    CUDA_CHECK(cudaMalloc(&dW, hW.size() * 2));
    CUDA_CHECK(cudaMalloc(&dx, K * 2));
    CUDA_CHECK(cudaMalloc(&dy, M * 2));
    CUDA_CHECK(cudaMemcpy(dW, hW.data(), hW.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), K * 2, cudaMemcpyHostToDevice));

    gemv_bf16_kernel<<<dim3((M + 3) / 4), dim3(32, 4)>>>(M, K / 8, (const uint4*)dW, (const uint4*)dx, dy);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<BufRec> recs;
    dump_buf(out_dir, "weights_bf16", "bf16", dW, hW.size() * 2, recs);
    dump_buf(out_dir, "act_x_bf16", "bf16", dx, K * 2, recs);
    dump_buf(out_dir, "out_y_bf16", "bf16", dy, M * 2, recs);
    write_buf_index(out_dir, "gemv_bf16", recs);
    cudaFree(dW); cudaFree(dx); cudaFree(dy);
}

// ============================================================================
// 2. sdpa_decode_bf16: Vectorized BF16 FlashAttention Decode (H=16, Seq=512, D=128)
// ============================================================================
__global__ void sdpa_decode_bf16_kernel(
    int H, int SEQ, int D_vec4,
    const uint2 *Q, const uint2 *K, const uint2 *V, uint2 *O
) {
    int h = blockIdx.x;
    int lane = threadIdx.x; // 32 threads = 1 warp, each handles 4 BF16 elements -> D=128!
    if (h >= H) return;
    uint2 qv = Q[h * D_vec4 + lane];
    const __nv_bfloat162 *qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float2 q0 = __bfloat1622float2(qb[0]), q1 = __bfloat1622float2(qb[1]);
    float inv_s = rsqrtf(128.0f);
    q0.x *= inv_s; q0.y *= inv_s; q1.x *= inv_s; q1.y *= inv_s;

    const uint2 *Kh = K + (size_t)h * SEQ * D_vec4;
    const uint2 *Vh = V + (size_t)h * SEQ * D_vec4;

    float max_s = -1e30f, sum_e = 0.0f;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int t = 0; t < SEQ; ++t) {
        uint2 kv = Kh[(size_t)t * D_vec4 + lane];
        uint2 vv = Vh[(size_t)t * D_vec4 + lane];
        const __nv_bfloat162 *kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
        const __nv_bfloat162 *vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
        float2 k0 = __bfloat1622float2(kb[0]), k1 = __bfloat1622float2(kb[1]);
        float2 v0 = __bfloat1622float2(vb[0]), v1 = __bfloat1622float2(vb[1]);
        float dot = q0.x*k0.x + q0.y*k0.y + q1.x*k1.x + q1.y*k1.y;
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
        float sc = __shfl_sync(0xffffffff, dot, 0);
        float nm = fmaxf(max_s, sc);
        float al = expf(max_s - nm), p = expf(sc - nm);
        a0 = a0 * al + p * v0.x; a1 = a1 * al + p * v0.y;
        a2 = a2 * al + p * v1.x; a3 = a3 * al + p * v1.y;
        sum_e = sum_e * al + p;
        max_s = nm;
    }
    float inv = 1.0f / (sum_e + 1e-6f);
    uint2 ov;
    __nv_bfloat162 *ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    ob[0] = __floats2bfloat162_rn(a0 * inv, a1 * inv);
    ob[1] = __floats2bfloat162_rn(a2 * inv, a3 * inv);
    O[h * D_vec4 + lane] = ov;
}

static void run_sdpa_decode(const std::string &out_dir) {
    const int H = 32, SEQ = 512, D = 128; // K+V = 8 MB BF16 KV cache!
    size_t kv_n = (size_t)H * SEQ * D;
    std::vector<__nv_bfloat16> hQ(H * D), hK(kv_n), hV(kv_n);
    uint64_t st = 202;
    for (size_t i = 0; i < hQ.size(); ++i) hQ[i] = __float2bfloat16(0.4f * rand_gauss(st));
    for (size_t i = 0; i < kv_n; ++i) {
        hK[i] = __float2bfloat16(0.35f * rand_gauss(st));
        hV[i] = __float2bfloat16(0.18f * rand_gauss(st));
    }
    __nv_bfloat16 *dQ, *dK, *dV, *dO;
    CUDA_CHECK(cudaMalloc(&dQ, hQ.size() * 2));
    CUDA_CHECK(cudaMalloc(&dK, kv_n * 2));
    CUDA_CHECK(cudaMalloc(&dV, kv_n * 2));
    CUDA_CHECK(cudaMalloc(&dO, hQ.size() * 2));
    CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dK, hK.data(), kv_n * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dV, hV.data(), kv_n * 2, cudaMemcpyHostToDevice));

    sdpa_decode_bf16_kernel<<<H, 32>>>(H, SEQ, D / 4, (const uint2*)dQ, (const uint2*)dK, (const uint2*)dV, (uint2*)dO);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<BufRec> recs;
    dump_buf(out_dir, "k_cache_bf16", "bf16", dK, kv_n * 2, recs);
    dump_buf(out_dir, "v_cache_bf16", "bf16", dV, kv_n * 2, recs);
    dump_buf(out_dir, "q_bf16", "bf16", dQ, hQ.size() * 2, recs);
    dump_buf(out_dir, "o_bf16", "bf16", dO, hQ.size() * 2, recs);
    write_buf_index(out_dir, "sdpa_decode_bf16", recs);
    cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO);
}

// ============================================================================
// 3. adamw_step_fp32: Vectorized float4 Mixed-Precision AdamW (512K params = 7 MB)
// ============================================================================
__global__ void adamw_step_kernel(
    int N4, float4 *w, float4 *m, float4 *v, const uint2 *grad,
    float lr, float b1, float b2, float wd, float eps
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N4) return;
    float4 wi = w[i], mi = m[i], vi = v[i];
    uint2 gv = grad[i];
    const __nv_bfloat162 *gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
    float2 g0 = __bfloat1622float2(gb[0]), g1 = __bfloat1622float2(gb[1]);
    auto upd = [&](float &ww, float &mm, float &vv, float gg) {
        mm = b1 * mm + (1.0f - b1) * gg;
        vv = b2 * vv + (1.0f - b2) * gg * gg;
        ww = ww * (1.0f - lr * wd) - lr * mm / (sqrtf(vv) + eps);
    };
    upd(wi.x, mi.x, vi.x, g0.x); upd(wi.y, mi.y, vi.y, g0.y);
    upd(wi.z, mi.z, vi.z, g1.x); upd(wi.w, mi.w, vi.w, g1.y);
    w[i] = wi; m[i] = mi; v[i] = vi;
}

static void run_adamw_step(const std::string &out_dir) {
    const int N = 524288; // 2MB W + 2MB m + 2MB v + 1MB grad = 7 MB!
    std::vector<float> hw(N), hm(N), hv(N);
    std::vector<__nv_bfloat16> hg(N);
    uint64_t st = 303;
    for (int i = 0; i < N; ++i) {
        hw[i] = 0.02f * rand_gauss(st);
        float g = 0.004f * rand_gauss(st);
        hg[i] = __float2bfloat16(g);
        hm[i] = 0.85f * g;
        hv[i] = g * g + 1e-7f;
    }
    float *dw, *dm, *dv; __nv_bfloat16 *dg;
    CUDA_CHECK(cudaMalloc(&dw, N * 4));
    CUDA_CHECK(cudaMalloc(&dm, N * 4));
    CUDA_CHECK(cudaMalloc(&dv, N * 4));
    CUDA_CHECK(cudaMalloc(&dg, N * 2));
    CUDA_CHECK(cudaMemcpy(dw, hw.data(), N * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dm, hm.data(), N * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv, hv.data(), N * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dg, hg.data(), N * 2, cudaMemcpyHostToDevice));

    int N4 = N / 4;
    adamw_step_kernel<<<(N4 + 255) / 256, 256>>>(N4, (float4*)dw, (float4*)dm, (float4*)dv, (const uint2*)dg, 3e-4f, 0.9f, 0.95f, 0.1f, 1e-8f);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<BufRec> recs;
    dump_buf(out_dir, "master_w_fp32", "fp32", dw, N * 4, recs);
    dump_buf(out_dir, "adam_m_fp32", "fp32", dm, N * 4, recs);
    dump_buf(out_dir, "adam_v_fp32", "fp32", dv, N * 4, recs);
    dump_buf(out_dir, "grad_bf16", "bf16", dg, N * 2, recs);
    write_buf_index(out_dir, "adamw_step_fp32", recs);
    cudaFree(dw); cudaFree(dm); cudaFree(dv); cudaFree(dg);
}

// ============================================================================
// 4. spmv_csr_fp32: 3D 27-Point FEM CSR SpMV (N=27000, nnz~700K = 6 MB)
// ============================================================================
__global__ void spmv_csr_k(int N, const int *rp, const int *ci, const float *vals, const float *x, float *y) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= N) return;
    int s = rp[r], e = rp[r + 1];
    float sum = 0.0f;
    for (int j = s; j < e; ++j) sum += vals[j] * x[ci[j]];
    y[r] = sum;
}

static void run_spmv_csr(const std::string &out_dir) {
    const int NX = 30, NY = 30, NZ = 30;
    const int N = NX * NY * NZ;
    std::vector<int> rp(N + 1, 0), ci;
    std::vector<float> vals, hx(N);
    ci.reserve(N * 27); vals.reserve(N * 27);
    auto idx3 = [&](int x, int y, int z) { return (z * NY + y) * NX + x; };
    for (int z = 0; z < NZ; ++z)
      for (int y = 0; y < NY; ++y)
        for (int x = 0; x < NX; ++x) {
            int r = idx3(x, y, z);
            rp[r] = (int)ci.size();
            hx[r] = sinf(0.11f * x + 0.07f * y) * cosf(0.09f * z);
            float mat = 1.0f + 0.3f * sinf(0.12f * x) * cosf(0.1f * y);
            for (int dz = -1; dz <= 1; ++dz) if (z+dz >= 0 && z+dz < NZ)
              for (int dy = -1; dy <= 1; ++dy) if (y+dy >= 0 && y+dy < NY)
                for (int dx = -1; dx <= 1; ++dx) if (x+dx >= 0 && x+dx < NX) {
                    int c = idx3(x+dx, y+dy, z+dz);
                    int d2 = dx*dx + dy*dy + dz*dz;
                    ci.push_back(c);
                    vals.push_back(d2 == 0 ? 18.0f * mat : -mat / (float)d2);
                }
        }
    rp[N] = (int)ci.size();
    size_t nnz = ci.size();

    int *drp, *dci; float *dv, *dx, *dy;
    CUDA_CHECK(cudaMalloc(&drp, (N + 1) * 4));
    CUDA_CHECK(cudaMalloc(&dci, nnz * 4));
    CUDA_CHECK(cudaMalloc(&dv, nnz * 4));
    CUDA_CHECK(cudaMalloc(&dx, N * 4));
    CUDA_CHECK(cudaMalloc(&dy, N * 4));
    CUDA_CHECK(cudaMemcpy(drp, rp.data(), (N + 1) * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dci, ci.data(), nnz * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv, vals.data(), nnz * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), N * 4, cudaMemcpyHostToDevice));

    spmv_csr_k<<<(N + 255) / 256, 256>>>(N, drp, dci, dv, dx, dy);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<BufRec> recs;
    dump_buf(out_dir, "csr_vals_fp32", "fp32", dv, nnz * 4, recs);
    dump_buf(out_dir, "csr_colidx_i32", "int32", dci, nnz * 4, recs);
    dump_buf(out_dir, "csr_rowptr_i32", "int32", drp, (N + 1) * 4, recs);
    dump_buf(out_dir, "vec_x_fp32", "fp32", dx, N * 4, recs);
    dump_buf(out_dir, "vec_y_fp32", "fp32", dy, N * 4, recs);
    write_buf_index(out_dir, "spmv_csr_fp32", recs);
    cudaFree(drp); cudaFree(dci); cudaFree(dv); cudaFree(dx); cudaFree(dy);
}

// ============================================================================
// 5. graph_bfs_pr: R-MAT CSR Graph PageRank Pull Kernel (V=32768, E~550K)
// ============================================================================
__global__ void pagerank_pull_k(int V, const int *rp, const int *ci, const float *rank, const int *deg, float *nrank) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= V) return;
    float s = 0.0f;
    int a = rp[u], b = rp[u + 1];
    for (int j = a; j < b; ++j) {
        int v = ci[j];
        int d = deg[v];
        if (d > 0) s += rank[v] / (float)d;
    }
    nrank[u] = 0.15f / (float)V + 0.85f * s;
}

static void run_graph_bfs_pr(const std::string &out_dir) {
    const int SCALE = 15, V = 1 << SCALE, E_RAW = V * 10;
    std::vector<std::vector<int>> adj(V);
    uint64_t rng = 0x123456789ABCDEFULL;
    auto nf = [&]() {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return (float)((rng * 0x2545F4914F6CDD1DULL) >> 40) / 16777216.0f;
    };
    for (int e = 0; e < E_RAW; ++e) {
        int u = 0, v = 0;
        for (int b = SCALE - 1; b >= 0; --b) {
            float r = nf();
            if (r < 0.57f) {} else if (r < 0.76f) v |= (1 << b);
            else if (r < 0.95f) u |= (1 << b); else { u |= (1 << b); v |= (1 << b); }
        }
        if (u != v) { adj[u].push_back(v); adj[v].push_back(u); }
    }
    std::vector<int> rp(V + 1, 0), deg(V, 0), ci;
    for (int u = 0; u < V; ++u) {
        auto &a = adj[u];
        std::sort(a.begin(), a.end());
        a.erase(std::unique(a.begin(), a.end()), a.end());
        rp[u] = (int)ci.size(); deg[u] = (int)a.size();
        ci.insert(ci.end(), a.begin(), a.end());
    }
    rp[V] = (int)ci.size();
    size_t E = ci.size();
    std::vector<float> hr(V);
    for (int i = 0; i < V; ++i) hr[i] = (1.0f + 0.1f * (deg[i] & 15)) / (float)V;

    int *drp, *dci, *ddeg; float *dr, *dnr;
    CUDA_CHECK(cudaMalloc(&drp, (V + 1) * 4));
    CUDA_CHECK(cudaMalloc(&dci, E * 4));
    CUDA_CHECK(cudaMalloc(&ddeg, V * 4));
    CUDA_CHECK(cudaMalloc(&dr, V * 4));
    CUDA_CHECK(cudaMalloc(&dnr, V * 4));
    CUDA_CHECK(cudaMemcpy(drp, rp.data(), (V + 1) * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dci, ci.data(), E * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ddeg, deg.data(), V * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dr, hr.data(), V * 4, cudaMemcpyHostToDevice));

    pagerank_pull_k<<<(V + 255) / 256, 256>>>(V, drp, dci, dr, ddeg, dnr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<BufRec> recs;
    dump_buf(out_dir, "graph_colidx_i32", "int32", dci, E * 4, recs);
    dump_buf(out_dir, "graph_rowptr_i32", "int32", drp, (V + 1) * 4, recs);
    dump_buf(out_dir, "graph_rank_fp32", "fp32", dnr, V * 4, recs);
    dump_buf(out_dir, "graph_deg_i32", "int32", ddeg, V * 4, recs);
    write_buf_index(out_dir, "graph_bfs_pr", recs);
    cudaFree(drp); cudaFree(dci); cudaFree(ddeg); cudaFree(dr); cudaFree(dnr);
}

// ============================================================================
// 6. stencil3d_fp32: 3D 7-Point Acoustic Wave Stencil (64x64x64 = 4 MB)
// ============================================================================
__global__ void stencil3d_k(int nx, int ny, int nz, const float *u0, const float *u1, const float *c2, float *u2) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x < 1 || x >= nx - 1 || y < 1 || y >= ny - 1 || z < 1 || z >= nz - 1) return;
    int id = (z * ny + y) * nx + x, sy = nx, sz = nx * ny;
    float lap = u1[id - 1] + u1[id + 1] + u1[id - sy] + u1[id + sy] + u1[id - sz] + u1[id + sz] - 6.0f * u1[id];
    u2[id] = 2.0f * u1[id] - u0[id] + c2[id] * lap;
}

static void run_stencil3d(const std::string &out_dir) {
    const int NX = 64, NY = 64, NZ = 64;
    const size_t N = (size_t)NX * NY * NZ;
    std::vector<float> hu0(N), hu1(N), hc2(N);
    for (int z = 0; z < NZ; ++z)
      for (int y = 0; y < NY; ++y)
        for (int x = 0; x < NX; ++x) {
            size_t id = ((size_t)z * NY + y) * NX + x;
            float dx = x - 32.0f, dy = y - 32.0f, dz = z - 32.0f;
            float g = expf(-0.02f * (dx*dx + dy*dy + dz*dz)) + 0.03f * sinf(0.17f * x + 0.13f * y) * cosf(0.11f * z);
            hu0[id] = g; hu1[id] = 0.98f * g;
            hc2[id] = (z < 24 ? 0.14f : 0.24f) * (1.0f + 0.05f * sinf(0.09f * x));
        }
    float *du0, *du1, *dc2, *du2;
    CUDA_CHECK(cudaMalloc(&du0, N * 4));
    CUDA_CHECK(cudaMalloc(&du1, N * 4));
    CUDA_CHECK(cudaMalloc(&dc2, N * 4));
    CUDA_CHECK(cudaMalloc(&du2, N * 4));
    CUDA_CHECK(cudaMemcpy(du0, hu0.data(), N * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(du1, hu1.data(), N * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dc2, hc2.data(), N * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(du2, 0, N * 4));

    dim3 blk(8, 8, 4), grd((NX+7)/8, (NY+7)/8, (NZ+3)/4);
    stencil3d_k<<<grd, blk>>>(NX, NY, NZ, du0, du1, dc2, du2);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<BufRec> recs;
    dump_buf(out_dir, "u_curr_fp32", "fp32", du1, N * 4, recs);
    dump_buf(out_dir, "u_next_fp32", "fp32", du2, N * 4, recs);
    dump_buf(out_dir, "c2_fp32", "fp32", dc2, N * 4, recs);
    write_buf_index(out_dir, "stencil3d_fp32", recs);
    cudaFree(du0); cudaFree(du1); cudaFree(dc2); cudaFree(du2);
}

// ============================================================================
// 7. cufft_2d_fp32: Real cuFFT 2D Complex FP32 Transform (512x512 = 4 MB!)
// ============================================================================
static void run_cufft_2d(const std::string &out_dir) {
    const int NX = 512, NY = 512;
    const size_t N = (size_t)NX * NY;
    std::vector<cufftComplex> hin(N);
    for (int y = 0; y < NY; ++y)
      for (int x = 0; x < NX; ++x) {
          size_t id = (size_t)y * NX + x;
          float kx = x < NX/2 ? (float)x : (float)(x - NX);
          float ky = y < NY/2 ? (float)y : (float)(y - NY);
          float amp = powf(kx*kx + ky*ky + 1.0f, -0.833f);
          float ph = (float)((id * 2654435761u) & 0xFFFF) * (6.2831853f / 65536.0f);
          hin[id].x = amp * cosf(ph);
          hin[id].y = amp * sinf(ph);
      }
    cufftComplex *din, *dout;
    CUDA_CHECK(cudaMalloc(&din, N * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMalloc(&dout, N * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMemcpy(din, hin.data(), N * sizeof(cufftComplex), cudaMemcpyHostToDevice));

    cufftHandle plan;
    cufftPlan2d(&plan, NY, NX, CUFFT_C2C);
    cufftExecC2C(plan, din, dout, CUFFT_INVERSE);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<BufRec> recs;
    dump_buf(out_dir, "fft_in_c64", "complex64", din, N * sizeof(cufftComplex), recs);
    dump_buf(out_dir, "fft_out_c64", "complex64", dout, N * sizeof(cufftComplex), recs);
    write_buf_index(out_dir, "cufft_2d_fp32", recs);
    cufftDestroy(plan); cudaFree(din); cudaFree(dout);
}

// ============================================================================
// 8. bvh_raytrace: Real GPU BVH Traversal + G-Buffer Write (128x128 rays, 8K tris)
// ============================================================================
struct alignas(16) Tri { float4 v0, v1, v2, n0; };
struct alignas(32) Node { float3 bmin; int left; float3 bmax; int right; };
struct alignas(16) GBuf { __half r, g, b, rough, nx, ny, nz, met; float z; __half mvx, mvy; uint16_t mid; };

__device__ inline float hit_box(const float3 &o, const float3 &invd, const float3 &b0, const float3 &b1, float tmax) {
    float t0x = (b0.x - o.x)*invd.x, t1x = (b1.x - o.x)*invd.x;
    float t0y = (b0.y - o.y)*invd.y, t1y = (b1.y - o.y)*invd.y;
    float t0z = (b0.z - o.z)*invd.z, t1z = (b1.z - o.z)*invd.z;
    float tn = fmaxf(fmaxf(fminf(t0x, t1x), fminf(t0y, t1y)), fmaxf(fminf(t0z, t1z), 0.001f));
    float tf = fminf(fminf(fmaxf(t0x, t1x), fmaxf(t0y, t1y)), fminf(fmaxf(t0z, t1z), tmax));
    return tf >= tn ? tn : 1e30f;
}

__global__ void bvh_rt_k(int W, int H, const Node *nodes, const Tri *tris, GBuf *gbuf) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= W || py >= H) return;
    float3 o = make_float3(0.0f, 8.0f, -18.0f);
    float u = ((px + 0.5f)/W - 0.5f) * 1.4f, v = (0.5f - (py + 0.5f)/H) * 1.4f;
    float3 d = make_float3(u, v - 0.3f, 1.0f);
    float il = rsqrtf(d.x*d.x + d.y*d.y + d.z*d.z);
    d.x *= il; d.y *= il; d.z *= il;
    float3 invd = make_float3(1.0f/(fabsf(d.x)<1e-6f?1e-6f:d.x), 1.0f/(fabsf(d.y)<1e-6f?1e-6f:d.y), 1.0f/(fabsf(d.z)<1e-6f?1e-6f:d.z));
    int stk[32], sp = 0; stk[sp++] = 0;
    float bt = 1e20f; int btri = -1;
    while (sp > 0) {
        const Node &nd = nodes[stk[--sp]];
        if (hit_box(o, invd, nd.bmin, nd.bmax, bt) >= bt) continue;
        if (nd.left < 0) {
            int st = -nd.left - 1;
            for (int k = 0; k < nd.right; ++k) {
                const Tri &tr = tris[st + k];
                float3 v0 = make_float3(tr.v0.x, tr.v0.y, tr.v0.z);
                float3 e1 = make_float3(tr.v1.x-v0.x, tr.v1.y-v0.y, tr.v1.z-v0.z);
                float3 e2 = make_float3(tr.v2.x-v0.x, tr.v2.y-v0.y, tr.v2.z-v0.z);
                float3 p = make_float3(d.y*e2.z-d.z*e2.y, d.z*e2.x-d.x*e2.z, d.x*e2.y-d.y*e2.x);
                float det = e1.x*p.x + e1.y*p.y + e1.z*p.z;
                if (fabsf(det) < 1e-7f) continue;
                float inv = 1.0f/det;
                float3 tv = make_float3(o.x-v0.x, o.y-v0.y, o.z-v0.z);
                float uu = (tv.x*p.x + tv.y*p.y + tv.z*p.z)*inv;
                if (uu < 0.0f || uu > 1.0f) continue;
                float3 q = make_float3(tv.y*e1.z-tv.z*e1.y, tv.z*e1.x-tv.x*e1.z, tv.x*e1.y-tv.y*e1.x);
                float vv = (d.x*q.x + d.y*q.y + d.z*q.z)*inv;
                if (vv < 0.0f || uu+vv > 1.0f) continue;
                float tt = (e2.x*q.x + e2.y*q.y + e2.z*q.z)*inv;
                if (tt > 0.001f && tt < bt) { bt = tt; btri = st + k; }
            }
        } else if (sp < 30) { stk[sp++] = nd.left; stk[sp++] = nd.right; }
    }
    GBuf gp;
    if (btri >= 0) {
        const Tri &tr = tris[btri];
        gp.r = __float2half(0.45f); gp.g = __float2half(0.62f); gp.b = __float2half(0.38f); gp.rough = __float2half(0.6f);
        gp.nx = __float2half(tr.n0.x); gp.ny = __float2half(tr.n0.y); gp.nz = __float2half(tr.n0.z); gp.met = __float2half(0.2f);
        gp.z = bt; gp.mvx = __float2half(0.01f); gp.mvy = __float2half(-0.005f); gp.mid = (uint16_t)(btri % 32);
    } else {
        gp.r = __float2half(0.3f); gp.g = __float2half(0.5f); gp.b = __float2half(0.9f); gp.rough = __float2half(1.0f);
        gp.nx = __float2half(-d.x); gp.ny = __float2half(-d.y); gp.nz = __float2half(-d.z); gp.met = __float2half(0.0f);
        gp.z = 1000.0f; gp.mvx = __float2half(0.0f); gp.mvy = __float2half(0.0f); gp.mid = 0;
    }
    gbuf[py * W + px] = gp;
}

static int bvh_rec(std::vector<Tri> &ts, std::vector<Node> &ns, int s, int e) {
    int ni = (int)ns.size(); ns.push_back({});
    float3 b0 = make_float3(1e30f, 1e30f, 1e30f), b1 = make_float3(-1e30f, -1e30f, -1e30f);
    for (int i = s; i < e; ++i) {
        float4 vs[3] = {ts[i].v0, ts[i].v1, ts[i].v2};
        for (int k = 0; k < 3; ++k) {
            b0.x = std::min(b0.x, vs[k].x); b0.y = std::min(b0.y, vs[k].y); b0.z = std::min(b0.z, vs[k].z);
            b1.x = std::max(b1.x, vs[k].x); b1.y = std::max(b1.y, vs[k].y); b1.z = std::max(b1.z, vs[k].z);
        }
    }
    ns[ni].bmin = b0; ns[ni].bmax = b1;
    if (e - s <= 4) { ns[ni].left = -s - 1; ns[ni].right = e - s; return ni; }
    float dx = b1.x-b0.x, dy = b1.y-b0.y, dz = b1.z-b0.z;
    int ax = (dx>=dy && dx>=dz) ? 0 : (dy>=dz ? 1 : 2);
    int m = (s + e) / 2;
    std::nth_element(ts.begin()+s, ts.begin()+m, ts.begin()+e, [ax](const Tri &a, const Tri &b) {
        return ax==0 ? (a.v0.x<b.v0.x) : (ax==1 ? (a.v0.y<b.v0.y) : (a.v0.z<b.v0.z));
    });
    int l = bvh_rec(ts, ns, s, m), r = bvh_rec(ts, ns, m, e);
    ns[ni].left = l; ns[ni].right = r;
    return ni;
}

static void run_bvh_raytrace(const std::string &out_dir) {
    const int G = 64; // 8,192 triangles -> clean BVH depth ~12
    std::vector<Tri> tris; tris.reserve(G * G * 2);
    auto pt = [&](int ix, int iz) {
        float x = (ix - G*0.5f)*0.5f, z = (iz - G*0.5f)*0.5f;
        return make_float3(x, 1.5f*sinf(0.2f*x)*cosf(0.2f*z) + 0.4f*sinf(0.6f*x+0.5f*z), z);
    };
    auto add = [&](float3 a, float3 b, float3 c) {
        float3 e1 = make_float3(b.x-a.x,b.y-a.y,b.z-a.z), e2 = make_float3(c.x-a.x,c.y-a.y,c.z-a.z);
        float3 n = make_float3(e1.y*e2.z-e1.z*e2.y, e1.z*e2.x-e1.x*e2.z, e1.x*e2.y-e1.y*e2.x);
        float l = sqrtf(n.x*n.x+n.y*n.y+n.z*n.z)+1e-7f;
        tris.push_back({make_float4(a.x,a.y,a.z,1), make_float4(b.x,b.y,b.z,1), make_float4(c.x,c.y,c.z,1), make_float4(n.x/l,n.y/l,n.z/l,0)});
    };
    for (int z = 0; z < G; ++z) for (int x = 0; x < G; ++x) {
        float3 p00=pt(x,z), p10=pt(x+1,z), p01=pt(x,z+1), p11=pt(x+1,z+1);
        add(p00, p10, p11); add(p00, p11, p01);
    }
    std::vector<Node> nodes; nodes.reserve(tris.size());
    bvh_rec(tris, nodes, 0, (int)tris.size());

    const int W = 128, H = 128;
    Node *dn; Tri *dt; GBuf *dg;
    CUDA_CHECK(cudaMalloc(&dn, nodes.size() * sizeof(Node)));
    CUDA_CHECK(cudaMalloc(&dt, tris.size() * sizeof(Tri)));
    CUDA_CHECK(cudaMalloc(&dg, (size_t)W * H * sizeof(GBuf)));
    CUDA_CHECK(cudaMemcpy(dn, nodes.data(), nodes.size() * sizeof(Node), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dt, tris.data(), tris.size() * sizeof(Tri), cudaMemcpyHostToDevice));

    bvh_rt_k<<<dim3(W/16, H/16), dim3(16, 16)>>>(W, H, dn, dt, dg);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<BufRec> recs;
    dump_buf(out_dir, "bvh_nodes", "struct32", dn, nodes.size() * sizeof(Node), recs);
    dump_buf(out_dir, "bvh_tris", "struct64", dt, tris.size() * sizeof(Tri), recs);
    dump_buf(out_dir, "gbuffer_px", "struct32", dg, (size_t)W * H * sizeof(GBuf), recs);
    write_buf_index(out_dir, "bvh_raytrace", recs);
    cudaFree(dn); cudaFree(dt); cudaFree(dg);
}

// ============================================================================
// 9. vector_topk_dot: Vectorized LDG.E.128 GPU Vector Similarity (DB=8192x256 FP16, Q=8)
// ============================================================================
__global__ void vec_dot_topk_k(int DB, int Q, int D8, const uint4 *db, const uint4 *q, float *scores) {
    int d_id = blockIdx.x * blockDim.x + threadIdx.x;
    int q_id = blockIdx.y;
    if (d_id >= DB || q_id >= Q) return;
    const uint4 *dv = db + (size_t)d_id * D8;
    const uint4 *qv = q + (size_t)q_id * D8;
    float s = 0.0f;
    for (int k = 0; k < D8; ++k) {
        uint4 a = dv[k], b = qv[k];
        const __half2 *ah = reinterpret_cast<const __half2*>(&a);
        const __half2 *bh = reinterpret_cast<const __half2*>(&b);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 af = __half22float2(ah[j]), bf = __half22float2(bh[j]);
            s += af.x * bf.x + af.y * bf.y;
        }
    }
    scores[(size_t)q_id * DB + d_id] = s;
}

static void run_vector_topk(const std::string &out_dir) {
    const int DB = 8192, Q = 8, D = 256; // 4 MB FP16 DB + 256 KB scores
    std::vector<__half> hdb((size_t)DB * D), hq((size_t)Q * D);
    uint64_t st = 909;
    for (size_t i = 0; i < hdb.size(); ++i) hdb[i] = __float2half(0.0625f * rand_gauss(st));
    for (size_t i = 0; i < hq.size(); ++i)  hq[i]  = __float2half(0.0625f * rand_gauss(st));

    __half *ddb, *dq; float *dsc;
    CUDA_CHECK(cudaMalloc(&ddb, hdb.size() * 2));
    CUDA_CHECK(cudaMalloc(&dq, hq.size() * 2));
    CUDA_CHECK(cudaMalloc(&dsc, (size_t)Q * DB * 4));
    CUDA_CHECK(cudaMemcpy(ddb, hdb.data(), hdb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));

    vec_dot_topk_k<<<dim3((DB + 255) / 256, Q), 256>>>(DB, Q, D / 8, (const uint4*)ddb, (const uint4*)dq, dsc);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<BufRec> recs;
    dump_buf(out_dir, "vec_db_fp16", "fp16", ddb, hdb.size() * 2, recs);
    dump_buf(out_dir, "vec_q_fp16", "fp16", dq, hq.size() * 2, recs);
    dump_buf(out_dir, "vec_scores_fp32", "fp32", dsc, (size_t)Q * DB * 4, recs);
    write_buf_index(out_dir, "vector_topk_dot", recs);
    cudaFree(ddb); cudaFree(dq); cudaFree(dsc);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <kernel_name> <out_dir>\n", argv[0]);
        return 1;
    }
    std::string k = argv[1], out_dir = argv[2];
    if (k == "gemv_bf16") run_gemv_bf16(out_dir);
    else if (k == "sdpa_decode_bf16") run_sdpa_decode(out_dir);
    else if (k == "adamw_step_fp32") run_adamw_step(out_dir);
    else if (k == "spmv_csr_fp32") run_spmv_csr(out_dir);
    else if (k == "graph_bfs_pr") run_graph_bfs_pr(out_dir);
    else if (k == "stencil3d_fp32") run_stencil3d(out_dir);
    else if (k == "cufft_2d_fp32") run_cufft_2d(out_dir);
    else if (k == "bvh_raytrace") run_bvh_raytrace(out_dir);
    else if (k == "vector_topk_dot") run_vector_topk(out_dir);
    else { fprintf(stderr, "Unknown kernel: %s\n", k.c_str()); return 1; }
    printf("DONE kernel %s -> %s\n", k.c_str(), out_dir.c_str());
    return 0;
}
