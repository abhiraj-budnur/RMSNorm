# RMSNorm: CUDA RMSNorm and fused residual-add RMSNorm on RTX 5060 Ti

FP32 RMSNorm over 128 rows of about 16K elements, validated against a CPU reference. Includes a fused residual-add + RMSNorm kernel compared with an unfused two-kernel version.

**Status:** measured on one GPU. No Nsight Compute counters yet.

## Kernels

| File | Description |
|---|---|
| `RmsNorm.cu` | Standalone RMSNorm, 128 threads per block, row length 16,384. [TODO: one line on the reduction approach] |
| `residualRMSNorm.cu` | Residual add + RMSNorm in one fused kernel (512 threads per block, row length 16,383), compared with an unfused version. [TODO: define "unfused", e.g. two kernels with an intermediate tensor] |

## Setup

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti (Blackwell, sm_120, 36 SMs), Vast.ai |
| Driver | 595.99.02 (CUDA 13.2 reported). `nvcc` version: [TODO] |
| Shape | 128 rows, FP32, epsilon 1e-5 |
| Input | Random values, seed 12345 |
| Build | `nvcc -O3 -lineinfo -arch=sm_120 -Xcompiler -fopenmp RmsNorm.cu -o RmsNorm` |

## Results

### Standalone RMSNorm (128 x 16,384)

| Input init | Kernel time | Traffic rate* | Max abs error | Max rel error | Validation |
|---|---|---|---|---|---|
| CPU | 15.2 us | 1,112 GB/s | 1.9e-6 | 2.5e-7 | PASS |
| GPU (Philox) | 15.3 us | 1,098 GB/s | 1.9e-6 | 2.5e-7 | PASS |

### Fused residual RMSNorm (128 x 16,383)

| Input init | Fused | Unfused | Fused speedup | Max abs error | Validation |
|---|---|---|---|---|---|
| CPU | 23.8 us | 36.7 us | 1.54x | 1.9e-6 | PASS |
| GPU (Philox) | 23.7 us | 36.7 us | 1.55x | 1.9e-6 | PASS |

The fused speedup is stable across runs and harness versions. \*Traffic rate counts input, weight and output bytes divided by kernel time. 
## Read this before quoting the bandwidth

Each tensor is about 8 MB and the fused kernel touches roughly 25 MB, which is at or below the L2 size. The 5060 Ti's DRAM bandwidth is about 448 GB/s (verify with NVIDIA's spec sheet), and the figures above exceed it, so they reflect cache-resident data and are **not** DRAM bandwidth. The fused speedup is also measured in this cache-resident regime. With larger tensors that stream from DRAM, the benefit of removing a memory pass can differ, so the 1.54x number should not be generalized to other sizes.

## Notes

- Row length 16,383 in the residual kernel is deliberate. [TODO: confirm, e.g. to exercise tail handling with vectorized loads.]
- Relative error stays near 3e-7, consistent with FP32 rounding across a 16K-element reduction.

## Harness versions

| Tag | Input init | Notes |
|---|---|---|
| v1 | CPU | 347.08 ms  |
| v2 | GPU (Philox) | 3.782400e-02 ms (0.037824 ms) |

## Author

Abhiraj Budnur, [@abhiraj-budnur](https://github.com/abhiraj-budnur)
