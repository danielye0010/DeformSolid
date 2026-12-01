#include "interval.h"

namespace e4 {
namespace {
__global__ void qualify_kernel(CertInput input, const double* holes, E1Output candidate,
                               const e1_u64* ids, e1_u64 count, CertificateView output, bool local) {
    const e1_u64 i = e1_u64(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i >= count) return;
    const auto point = certify(input, holes, ids[i], candidate.source_x[i], candidate.source_y[i],
                               candidate.source_z[i], candidate.numeric_status[i]);
    output.lower[i] = point.lower;
    output.upper[i] = point.upper;
    output.ok[i] = point.ok;
    if (local) output.error[i] = point.error;
}
}  // namespace

cudaError_t qualify_on_device(CertInput input, const double* device_holes,
                              E1Output candidate, const e1_u64* ids, e1_u64 count,
                              CertificateView output, bool local, cudaStream_t stream) {
    qualify_kernel<<<(count+127)/128,128,0,stream>>>(input,device_holes,candidate,ids,count,output,local);
    return cudaGetLastError();
}
}  // namespace e4
