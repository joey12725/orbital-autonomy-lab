// Optional dense scan of the exact Rust-generated inputs. Keep f64 arithmetic.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void classify(const double2 *rows, const double2 *slots,
                         double threshold, int n, unsigned char *out) {
    const int i = blockIdx.x;
    const double2 row = rows[i];
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const double2 sc = slots[j];
        out[i*n+j] = row.x*sc.x + row.y*sc.y >= threshold;
    }
}

__global__ void intervals(const double2 *rows, double limit, int nr, int n, uint2 *out) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= nr) return;
    const double2 row = rows[i];
    const double sq = row.x*row.x + row.y*row.y;
    if (sq < limit*limit) {
        out[i] = make_uint2(0,0);
        return;
    }
    const double scale = n / (2*CUDART_PI);
    const double center = atan2(row.y, row.x);
    const double half_width = acos(fmin(1., limit / sqrt(sq)));
    const int first = __double2int_ru((center-half_width)*scale);
    const int last = __double2int_rd((center+half_width)*scale);
    out[i] = make_uint2(first < 0 ? first+n : first, last-first+1);
}

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); \
    return int(e); } } while(0)

extern "C" int gpu_probe(const double *rows, const double *slots, double limit,
                         int nr, int n, unsigned char *mask, unsigned *ranges,
                         int reps, double *times) {
    using Clock = std::chrono::steady_clock;
    double2 *r, *s;
    unsigned char *m;
    uint2 *pairs;
    const size_t rb = nr*sizeof(double2), sb = n*sizeof(double2), mb = size_t(nr)*n;
    CHECK(cudaMalloc(&r, rb));
    CHECK(cudaMalloc(&s, sb));
    CHECK(cudaMalloc(&m, mb));
    CHECK(cudaMalloc(&pairs, nr*sizeof(uint2)));
    CHECK(cudaMemcpy(r, rows, rb, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(s, slots, sb, cudaMemcpyHostToDevice));
    for (int test = 0; test < 4; ++test) {
        const bool host = test%2 == 1, compact = test >= 2;
        std::vector<double> samples;
        for (int rep = -1; rep < reps; ++rep) {
            auto start = Clock::now();
            if (host) {
                CHECK(cudaMemcpy(r, rows, rb, cudaMemcpyHostToDevice));
                if (!compact) CHECK(cudaMemcpy(s, slots, sb, cudaMemcpyHostToDevice));
            }
            if (compact) intervals<<<(nr+255)/256,256>>>(r, limit, nr, n, pairs);
            else classify<<<nr,256>>>(r, s, limit, n, m);
            CHECK(cudaGetLastError());
            if (host) {
                if (compact) CHECK(cudaMemcpy(ranges, pairs, nr*sizeof(uint2), cudaMemcpyDeviceToHost));
                else CHECK(cudaMemcpy(mask, m, mb, cudaMemcpyDeviceToHost));
            } else {
                CHECK(cudaDeviceSynchronize());
            }
            double ms = std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            if (rep >= 0) samples.push_back(ms);
        }
        std::sort(samples.begin(), samples.end());
        times[test] = samples[reps/2];
    }
    CHECK(cudaFree(r));
    CHECK(cudaFree(s));
    CHECK(cudaFree(m));
    CHECK(cudaFree(pairs));
    return 0;
}
