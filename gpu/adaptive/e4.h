#pragma once

#include "deform_cuda.h"

namespace e4 {

enum Mode { dense_cpu, adaptive_cpu, dense_cuda, adaptive_cuda, adaptive_cuda_cert };
enum Status : signed char { negative = -1, positive = 1, active = 2, unknown = 3 };

struct Config {
    int cells, model, threads, local;
    double radius, z, window[4];  // u_lo, v_lo, u_hi, v_hi
    double q, alpha, lipschitz, basis_norm;
    double cell_q[64];           // E0 exact dyadic bounds, x/y/z lexicographic order
    e1_u64 failed_id;            // UINT64_MAX disables the injected failure
};

struct Certificate {
    double lower, upper, error;
    double x, y, z;
    e1_u8 ok;
};
struct CertificateView {
    double *lower, *upper, *error;
    e1_u8* ok;
};

struct Level {
    e1_u64 tiles, queries, positive, negative, active, unknown;
    e1_u64 blocks, h2d_bytes, d2h_bytes;
    double solve_cpu, h2d, kernel, d2h, qualify_gpu, qualify_cpu, request_wall, scheduling;
};

struct Result {
    e1_u64 queries, leaves, unknown_leaves, failures, levels, sm_count;
    int root_status;
    double prepare, raster, wall;
};

struct CertInput {
    double z, window[4], margin, lipschitz;
    unsigned cells, model;
};

cudaError_t qualify_on_device(CertInput input, const double* device_holes,
                              E1Output candidate, const e1_u64* ids, e1_u64 count,
                              CertificateView output, bool local, cudaStream_t stream);
}  // namespace e4

extern "C" {
// Context owns reusable point buffers, a CUDA stream, and events. One call at a time.
void* e4_create(int cells, char* error, int capacity);
void e4_destroy(void* context);
// raster contains (cells+1)^2 doubles, masks (optional) contains cells^2 bytes.
// >= cells' dyadic depth + 1 Level records must be provided.
int e4_run(void* context, const e4::Config* config, int mode, double* raster, signed char* masks,
           e4::Level* levels, e4::Result* result, char* error, int capacity);
// Replay the E0 enclosure on saved source coordinates (xyz is interleaved).
void e4_replay(const e4::Config* config, e1_u64 count, const e1_u64* ids,
               const double* xyz, const e1_u8* ok, double* lower, double* upper, double* error);
}
