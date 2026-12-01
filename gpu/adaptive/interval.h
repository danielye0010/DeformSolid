#pragma once

#include "e4.h"
#include <cmath>

#ifdef __CUDACC__
#define E4_HD __host__ __device__ inline
#else
#define E4_HD inline
#endif

namespace e4 {

// Port of E0 intervals.py for finite section coordinates. Every primitive
// expands round-to-nearest arithmetic by one representable number.
E4_HD double down(double x) { return ::nextafter(x, -double(INFINITY)); }
E4_HD double up(double x) { return ::nextafter(x, double(INFINITY)); }
E4_HD double min(double a, double b) { return a < b ? a : b; }
E4_HD double max(double a, double b) { return a > b ? a : b; }
E4_HD double clip(double x) { return min(1., max(0., x)); }

struct I {
    double lo, hi;
    E4_HD I(double point = 0) : lo(point), hi(point) {}
    E4_HD I(double a, double b) : lo(a), hi(b) {}
    E4_HD I operator+(I b) const { return {down(lo+b.lo), up(hi+b.hi)}; }
    E4_HD I operator-(I b) const { return *this + I(-b.hi, -b.lo); }
    E4_HD I operator*(I b) const {
        const double a0 = lo*b.lo, a1 = lo*b.hi, a2 = hi*b.lo, a3 = hi*b.hi;
        return {down(min(min(a0,a1),min(a2,a3))), up(max(max(a0,a1),max(a2,a3)))};
    }
    E4_HD I operator/(double b) const { return *this * I(down(1/b), up(1/b)); }
    E4_HD I square() const {
        return {lo <= 0 && hi >= 0 ? 0. : down(min(lo*lo,hi*hi)), up(max(lo*lo,hi*hi))};
    }
    E4_HD I sqrt() const { return {max(0., down(::sqrt(max(0., lo)))), up(::sqrt(hi))}; }
};

E4_HD I tent(I x) {
    const double values[] = {0., .75, 1., .25};
    const double slopes[] = {3., 1., -3., -1.};
    const double lo = clip(x.lo), hi = clip(x.hi);
    I out(INFINITY, -INFINITY);
    for (int k = 0; k < 4; ++k) {
        const double a = max(lo, k/4.), b = min(hi, (k+1)/4.);
        if (a > b) continue;
        const I value = I(values[k]) + (I(a,b)-k/4.)*slopes[k];
        out.lo = min(out.lo, value.lo);
        out.hi = max(out.hi, value.hi);
    }
    return out;
}

E4_HD void forward(const I* x, unsigned map, I* out) {
    if (map == E1_IDENTITY) {
        for (int k = 0; k < 3; ++k) out[k] = x[k];
    } else if (map == E1_AFFINE) {
        const double a[] = {1./16,1./8,1./32,1./32,-1./32,1./16,-1./64,1./32,1./32};
        const double b[] = {1./32,-1./64,1./64};
        for (int j = 0; j < 3; ++j) {
            out[j] = x[j]+b[j];
            for (int k = 0; k < 3; ++k) out[j] = out[j]+I(clip(x[k].lo),clip(x[k].hi))*a[3*j+k];
        }
    } else {
        const I a = tent(x[0]), b = tent(x[1]), c = tent(x[2]);
        const double amp = map == E1_MILD ? 1. : 2.;
        out[0] = x[0] + (b*c/16.+a*b/64.)*amp;
        out[1] = x[1] + (I(3.)*a*c/64.-b*c/64.)*amp;
        out[2] = x[2] + (a*b/32.+a*b*c/64.)*amp;
    }
}

E4_HD I field(const I* x, const double* holes) {
    I f(-INFINITY);
    for (int k = 0; k < 3; ++k) {
        auto a = I(1./16)-x[k], b = x[k]-15./16;
        f.lo = max(f.lo, max(a.lo,b.lo));
        f.hi = max(f.hi, max(a.hi,b.hi));
    }
    for (int k = 0; k < 12; k += 3) {
        auto a = I(holes[k+2])-((x[0]-holes[k]).square()+(x[1]-holes[k+1]).square()).sqrt();
        f.lo = max(f.lo,a.lo);
        f.hi = max(f.hi,a.hi);
    }
    return f;
}

E4_HD bool finite(double x) { return x == x && ::fabs(x) <= 1.7976931348623157e308; }

E4_HD Certificate certify(CertInput c, const double* holes, e1_u64 id,
                         double x, double y, double z, e1_u8 status) {
    Certificate result{-INFINITY, INFINITY, INFINITY, x, y, z, 0};
    if (status != E1_OK || !finite(x) || !finite(y) || !finite(z)) return result;
    const auto width = c.cells + 1;
    const auto row = unsigned(id)/width;
    const auto col = unsigned(id)-row*width;
    const I u = I(c.window[0])+I(col)*((I(c.window[2])-c.window[0])/c.cells);
    const I v = I(c.window[1])+I(row)*((I(c.window[3])-c.window[1])/c.cells);
    // The E0 experiment uses the XY plane and its stored binary64 height.
    const I target[] = {I(0.)+u*1.+v*0., I(0.)+u*0.+v*1., I(c.z)+u*0.+v*0.};
    const I source[] = {I(x), I(y), I(z)};
    I mapped[3];
    forward(source, c.model, mapped);
    double residual = 0;
    for (int k = 0; k < 3; ++k) {
        const auto e = mapped[k]-target[k];
        residual = max(residual, max(::fabs(e.lo), ::fabs(e.hi)));
    }
    const double error = (I(residual)/c.margin).hi;
    const auto value = field(source, holes);
    const auto allowance = I(error)*c.lipschitz;
    const auto lo = (value-allowance).lo, hi = (value+allowance).hi;
    if (finite(lo) && finite(hi) && finite(error)) result = {lo, hi, error, x, y, z, 1};
    return result;
}

}  // namespace e4
