// include/lamina/kernels/launch.hpp - launch limits the kernels' host code shares.
#pragma once

namespace lamina::kernels {

inline constexpr int kMaxGridYZ = 65535;   ///< a grid's y and z extent at most (CUDA's limit)
inline constexpr int kMaxDevices = 64;     ///< the per-device tables' size: the device ordinals they take
static_assert((kMaxDevices & (kMaxDevices - 1)) == 0, "a table's index may be masked");

}   // namespace lamina::kernels
