#pragma once

#include "e1.h"
#include <cuda_runtime_api.h>

namespace deform {

struct Queries {
    e1_u64 count{};
    e1_u32 n{};                      // 0: XYZ. Otherwise: plane grid with n cells per axis.
    e1_u64 first{};                  // First implicit dense ID, ignored for XYZ and explicit IDs.
    E1Plane plane{};
    E1Window window{};
    const e1_u64* ids{};             // Device pointer, optional for grids.
    const double *x{}, *y{}, *z{};   // Device pointers for XYZ.
    const e1_u8* force_failure{};    // Optional device pointer.
};

struct Compact {
    double* value;
    e1_u8* status;
    e1_i8* guarded_sign;
};

struct KernelStats {
    int registers, local_bytes, static_shared_bytes, resident_blocks;
};

enum class Solver { indexed, scalar_pivot, strong_specialized };

// Validate the E1 host model/options and geometry metadata before replacing
// model.holes with its device address. Device array sizes are caller-owned.
bool valid_request(const E1Model& host_model, const E1Options&, const Queries&);

// Enqueue into stream. The model's holes pointer and all view pointers refer
// to device storage. A successful launch is asynchronous.
cudaError_t launch(const E1Model&, const E1Options&, const Queries&, E1Output,
                   cudaStream_t, int block = 128, Solver = Solver::strong_specialized);
cudaError_t launch(const E1Model&, const E1Options&, const Queries&, Compact,
                   cudaStream_t, int block = 128, Solver = Solver::strong_specialized);
KernelStats kernel_stats(Solver, bool compact, int block);

// CPU range adapters call the frozen E1 calculation. The compact path writes
// matching lanes for fair CPU/GPU memory traffic and parallel timing.
void cpu_range(const E1Model&, const E1Options&, const Queries&, E1Output, e1_u64, e1_u64);
void cpu_range(const E1Model&, const E1Options&, const Queries&, Compact, e1_u64, e1_u64);

}  // namespace deform
