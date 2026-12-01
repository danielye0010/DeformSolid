// Same partial pivoting, elimination order and arithmetic as E1 solve3.
// Named rows avoid the runtime-indexed 3x4 array on device.
struct AugmentedRow { double x, y, z, rhs; };

E1_HD void swap_rows(AugmentedRow& a, AugmentedRow& b) {
    AugmentedRow temporary = a;
    a = b;
    b = temporary;
}

template<bool Pivot>
E1_HD bool scalar_solve3(const double* matrix, V rhs, V& out) {
    AugmentedRow top{matrix[0], matrix[1], matrix[2], rhs[0]};
    AugmentedRow middle{matrix[3], matrix[4], matrix[5], rhs[1]};
    AugmentedRow bottom{matrix[6], matrix[7], matrix[8], rhs[2]};
    if constexpr (Pivot) {
        const bool middle_wins = absd(middle.x) > absd(top.x);
        if (absd(bottom.x) > absd(middle_wins ? middle.x : top.x)) {
            swap_rows(top, bottom);
        } else if (middle_wins) {
            swap_rows(top, middle);
        }
    }
    if (!finite(top.x) || top.x == 0) return false;
    double multiplier = middle.x / top.x;
    middle.y -= multiplier * top.y;
    middle.z -= multiplier * top.z;
    middle.rhs -= multiplier * top.rhs;
    multiplier = bottom.x / top.x;
    bottom.y -= multiplier * top.y;
    bottom.z -= multiplier * top.z;
    bottom.rhs -= multiplier * top.rhs;
    if constexpr (Pivot) {
        if (absd(bottom.y) > absd(middle.y)) swap_rows(middle, bottom);
    }
    if (!finite(middle.y) || middle.y == 0) return false;
    multiplier = bottom.y / middle.y;
    bottom.z -= multiplier * middle.z;
    bottom.rhs -= multiplier * middle.rhs;
    if (!finite(bottom.z) || bottom.z == 0) return false;
    out[2] = bottom.rhs / bottom.z;
    out[1] = (middle.rhs - middle.z * out[2]) / middle.y;
    out[0] = ((top.rhs - top.y * out[1]) - top.z * out[2]) / top.x;
    return finite3(out);
}
