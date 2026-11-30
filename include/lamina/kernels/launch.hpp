// include/lamina/kernels/launch.hpp - launch limits the kernels' host code shares.
#pragma once

namespace lamina::kernels {

inline constexpr int kMaxGridYZ = 65535;   ///< a grid's y and z extent at most (CUDA's limit)

}   // namespace lamina::kernels
