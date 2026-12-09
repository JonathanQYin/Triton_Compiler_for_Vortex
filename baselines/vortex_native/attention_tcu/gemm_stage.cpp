// Keep the pinned GEMM implementation shared with the standalone native baseline.
#define kernel_main gemm_stage
#include <tests/regression/sgemm_tcu_wg_dxa_mcast/kernel.cpp>
