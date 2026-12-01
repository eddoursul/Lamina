// gemm_plan.hpp's and gemm.cu's FP32 instances: LAMINA_SG(GM, GN, TM, TN, ST, r86, e86, r120, e120) - GM x GN threads
// of TM x TN sums (a block: GM TM rows of X against GN TN rows of W), K in slabs of 32 through ST buffers.  r: its rate
// as a share of the card's; e: of that with four warps an SM.  Fitted to sweeps of the paths' FP32 shapes on an RTX
// 3090 (86) and an RTX 5070 Ti (120), each instance's blocks an SM the occupancy calculator's, for the products'
// summed time (a line weighed by its shape's time).
LAMINA_SG(16, 16, 8, 8, 2, 1.10, 1.00, 1.12, 1.00),   // 128 x 128
LAMINA_SG(16, 16, 8, 4, 2, 0.93, 1.00, 1.10, 1.00),   // 128 x 64
LAMINA_SG(16, 16, 4, 8, 2, 1.05, 1.00, 1.03, 1.00),   // 64 x 128
LAMINA_SG(16, 16, 4, 4, 2, 0.91, 1.00, 0.93, 1.00),   // 64 x 64
LAMINA_SG(8, 16, 4, 4, 3, 0.72, 1.00, 0.73, 0.80),    // 32 x 64, four warps: few rows
LAMINA_SG(16, 16, 2, 2, 3, 0.52, 1.00, 0.59, 1.00),   // 32 x 32
