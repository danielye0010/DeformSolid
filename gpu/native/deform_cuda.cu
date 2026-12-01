#include "deform_cuda.h"

#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace deform {
namespace {

#define E1_HD __host__ __device__ inline

struct Row {
    double value, field_lower, field_upper, source_x, source_y, source_z;
    double inverse_error_inf, residual_x, residual_y, residual_z, residual_inf;
    double guarded_inverse_error, guarded_field_error;
    e1_u8 qualification, numeric_status, failure_reason;
    e1_i8 guarded_sign;
    e1_u32 iterations, fixedpoint_fallbacks;
};

#include "e1_core.inc"

E1_HD void store(Compact out, e1_u64 i, const Row& row) {
    out.value[i] = row.value;
    out.status[i] = row.numeric_status;
    out.guarded_sign[i] = row.guarded_sign;
}

E1_HD void store(E1Output out, e1_u64 i, const Row& row) {
    out.value[i] = row.value;
    out.field_lower[i] = row.field_lower;
    out.field_upper[i] = row.field_upper;
    out.source_x[i] = row.source_x;
    out.source_y[i] = row.source_y;
    out.source_z[i] = row.source_z;
    out.inverse_error_inf[i] = row.inverse_error_inf;
    out.residual_x[i] = row.residual_x;
    out.residual_y[i] = row.residual_y;
    out.residual_z[i] = row.residual_z;
    out.residual_inf[i] = row.residual_inf;
    out.guarded_inverse_error[i] = row.guarded_inverse_error;
    out.guarded_field_error[i] = row.guarded_field_error;
    out.qualification[i] = row.qualification;
    out.numeric_status[i] = row.numeric_status;
    out.failure_reason[i] = row.failure_reason;
    out.guarded_sign[i] = row.guarded_sign;
    out.iterations[i] = row.iterations;
    out.fixedpoint_fallbacks[i] = row.fixedpoint_fallbacks;
}

template<int Mode, class Output>
E1_HD void query(const E1Model& model, const E1Options& options,
                 const Queries& request, Output out, e1_u64 i, double reciprocal_n = 0) {
    V target;
    Row row;
    if (request.n) {
        const e1_u32 width = request.n + 1;
        const auto id = request.ids ? request.ids[i] : request.first + i;
        if ((!request.ids && id < request.first) || id >= e1_u64(width) * width) {
            reset(row);
            store(out, i, row);
            return;
        }
        // Use 32-bit integer division where possible. Retain E1's full grid range.
        const e1_u32 v_id = id <= 0xffffffffULL ? e1_u32(id) / width : id / width;
        const e1_u32 u_id = e1_u32(id - e1_u64(v_id) * width);
        const auto& w = request.window;
        const auto& p = request.plane;
        // n is a power of two. Scaling by its reciprocal is exact for these IDs.
        const double u_unit = Mode == 2 ? double(u_id) * reciprocal_n : double(u_id) / request.n;
        const double v_unit = Mode == 2 ? double(v_id) * reciprocal_n : double(v_id) / request.n;
        const double u = w.lo[0] + (w.hi[0] - w.lo[0]) * u_unit;
        const double v = w.lo[1] + (w.hi[1] - w.lo[1]) * v_unit;
        for (int k = 0; k < 3; ++k) target[k] = (p.origin[k] + u * p.u[k]) + v * p.v[k];
    } else {
        target = {{request.x[i], request.y[i], request.z[i]}};
    }
    evaluate<Mode>(model, options, target, request.force_failure && request.force_failure[i], row);
    store(out, i, row);
}

template<int Mode, class Output>
__global__ void evaluate_kernel(const __grid_constant__ E1Model model,
                                const __grid_constant__ E1Options options,
                                const __grid_constant__ Queries request, Output out, double reciprocal_n) {
    const e1_u64 i = e1_u64(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < request.count) query<Mode>(model, options, request, out, i, reciprocal_n);
}

template<class Output>
cudaError_t enqueue(const E1Model& model, const E1Options& options, const Queries& request,
                    Output out, cudaStream_t stream, int block, Solver solver) {
    if (request.count == 0) return cudaSuccess;
    if (block <= 0 || block > 1024 || request.count > 0x7fffffffULL * block) {
        return cudaErrorInvalidConfiguration;
    }
    bool output_ok;
    if constexpr (std::is_same_v<Output, E1Output>) output_ok = valid_output(out);
    else output_ok = out.value && out.status && out.guarded_sign;
    if (!output_ok || (!request.n && (!request.x || !request.y || !request.z)) ||
        (request.n && ((request.n & (request.n - 1)) || request.n > 1048576)) ||
        (model.hole_count && !model.holes)) return cudaErrorInvalidValue;
    const unsigned grid = (request.count + block - 1) / block;
    if (solver == Solver::strong_specialized && model.model_id == E1_STRONG) {
        const double reciprocal_n = request.n ? 1.0 / request.n : 0;
        evaluate_kernel<2><<<grid, block, 0, stream>>>(model, options, request, out, reciprocal_n);
    } else if (solver != Solver::indexed) {
        evaluate_kernel<1><<<grid, block, 0, stream>>>(model, options, request, out, 0);
    } else {
        evaluate_kernel<0><<<grid, block, 0, stream>>>(model, options, request, out, 0);
    }
    return cudaGetLastError();
}

template<int Mode, class Output>
KernelStats stats(int block) {
    const auto kernel = evaluate_kernel<Mode, Output>;
    cudaFuncAttributes attr{};
    int blocks{};
    if (cudaFuncGetAttributes(&attr, kernel) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, block, 0) != cudaSuccess) {
        throw std::runtime_error("CUDA kernel resource query failed");
    }
    return {attr.numRegs, int(attr.localSizeBytes), int(attr.sharedSizeBytes), blocks};
}

}  // namespace

bool valid_request(const E1Model& model, const E1Options& options, const Queries& request) {
    if (!request.count) return true;
    if (!valid_model(model) || !options_ok(options)) return false;
    if (!request.n) return request.x && request.y && request.z;
    const auto n = request.n;
    if ((n & (n - 1)) || n > 1048576) return false;
    const auto& p = request.plane;
    const auto& w = request.window;
    double uu = 0, vv = 0, uv = 0;
    for (int j = 0; j < 3; ++j) {
        if (!finite(p.origin[j]) || !finite(p.u[j]) || !finite(p.v[j])) return false;
        uu += p.u[j] * p.u[j];
        vv += p.v[j] * p.v[j];
        uv += p.u[j] * p.v[j];
    }
    if (absd(uu - 1) > 1e-10 || absd(vv - 1) > 1e-10 || absd(uv) > 1e-10) return false;
    for (int k = 0; k < 2; ++k) {
        if (!finite(w.lo[k]) || !finite(w.hi[k]) || w.lo[k] >= w.hi[k]) return false;
    }
    return true;
}

cudaError_t launch(const E1Model& m, const E1Options& o, const Queries& q, E1Output out,
                   cudaStream_t stream, int block, Solver solver) {
    return enqueue(m, o, q, out, stream, block, solver);
}

cudaError_t launch(const E1Model& m, const E1Options& o, const Queries& q, Compact out,
                   cudaStream_t stream, int block, Solver solver) {
    return enqueue(m, o, q, out, stream, block, solver);
}

KernelStats kernel_stats(Solver solver, bool compact, int block) {
    if (solver == Solver::strong_specialized) return compact ? stats<2, Compact>(block) : stats<2, E1Output>(block);
    if (solver == Solver::scalar_pivot) return compact ? stats<1, Compact>(block) : stats<1, E1Output>(block);
    return compact ? stats<0, Compact>(block) : stats<0, E1Output>(block);
}

void cpu_range(const E1Model& m, const E1Options& o, const Queries& q,
               E1Output out, e1_u64 begin, e1_u64 end) {
    for (auto i = begin; i < end; ++i) query<false>(m, o, q, out, i);
}

void cpu_range(const E1Model& m, const E1Options& o, const Queries& q,
               Compact out, e1_u64 begin, e1_u64 end) {
    for (auto i = begin; i < end; ++i) query<false>(m, o, q, out, i);
}

}  // namespace deform
