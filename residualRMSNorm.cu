#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <thread>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <algorithm>
#include <stdexcept>
#include <vector>
#include <cstdlib>
#include <cstdint>
#include <limits>

constexpr int N = 16383;
constexpr int THREADS = 512;
constexpr int WARPS = THREADS / 32;
constexpr int RNG_THREADS = 256;
constexpr float EPSILON = 1.0e-5f;

#define CUDA_CHECK(call)                                                   \
   do                                                                      \
   {                                                                       \
      cudaError_t err = (call);                                            \
      if (err != cudaSuccess)                                              \
      {                                                                    \
         std::cerr << "CUDA Error: " << cudaGetErrorString(err)            \
                   << " at " << __FILE__ << ":" << __LINE__ << "\n";       \
         std::exit(EXIT_FAILURE);                                          \
      }                                                                    \
   } while (0)

// ============================================================
// GPU RANDOM INITIALIZATION - PHILOX
// ============================================================

__global__ void philox_normal_init(
    float *__restrict__ output,
    size_t count,
    unsigned long long seed)
{
   const size_t tid =
       static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

   const size_t stride =
       static_cast<size_t>(blockDim.x) * gridDim.x;

   curandStatePhilox4_32_10_t state;

   curand_init(
       seed,
       static_cast<unsigned long long>(tid),
       0,
       &state);

   // Each thread generates four Gaussian values per iteration.
   // The sequence is deterministic for a given seed and layout.

   size_t idx = tid * 4;
   const size_t step = stride * 4;

   while (idx < count)
   {
      const float4 values = curand_normal4(&state);

      if (idx < count)
         output[idx] = values.x;

      if (idx + 1 < count)
         output[idx + 1] = values.y;

      if (idx + 2 < count)
         output[idx + 2] = values.z;

      if (idx + 3 < count)
         output[idx + 3] = values.w;

      idx += step;
   }
}

void launch_gpu_initialization(
    float *d_input,
    float *d_residual,
    float *d_weight,
    size_t count,
    unsigned long long seed,
    int max_grid)
{
   constexpr size_t ELEMENTS_PER_BLOCK = RNG_THREADS * 4;

   auto get_blocks = [&](size_t n)
   {
      return static_cast<int>(
          std::min(
              (n + ELEMENTS_PER_BLOCK - 1) / ELEMENTS_PER_BLOCK,
              static_cast<size_t>(max_grid)));
   };

   const unsigned long long input_seed =
       seed + 0x9E3779B97F4A7C15ULL;

   const unsigned long long residual_seed =
       seed + 0xD1B54A32D192ED03ULL;

   const unsigned long long weight_seed =
       seed + 0x94D049BB133111EBULL;

   philox_normal_init<<<get_blocks(count), RNG_THREADS>>>(
       d_input, count, input_seed);

   CUDA_CHECK(cudaGetLastError());

   philox_normal_init<<<get_blocks(count), RNG_THREADS>>>(
       d_residual, count, residual_seed);

   CUDA_CHECK(cudaGetLastError());

   philox_normal_init<<<get_blocks(N), RNG_THREADS>>>(
       d_weight, N, weight_seed);

   CUDA_CHECK(cudaGetLastError());
}

// ============================================================
// WARP REDUCTION
// ============================================================

__device__ __forceinline__
float warp_reduce_sum(float value)
{
   for (int offset = 16; offset > 0; offset >>= 1)
   {
      value += __shfl_down_sync(0xffffffffu, value, offset);
   }

   return value;
}

__device__ __forceinline__
float block_reduce_sum(float value, float *scratch)
{
   const int lane = threadIdx.x & 31;
   const int warp = threadIdx.x >> 5;

   value = warp_reduce_sum(value);

   if (lane == 0)
   {
      scratch[warp] = value;
   }

   __syncthreads();

   if (warp == 0)
   {
      value = (lane < WARPS) ? scratch[lane] : 0.0f;

      value = warp_reduce_sum(value);

      if (lane == 0)
      {
         scratch[0] = value;
      }
   }

   __syncthreads();

   return scratch[0];
}

// ============================================================
// FUSED RESIDUAL + RMSNORM
// ============================================================

template <int BLOCK_THREADS>
__global__ void residual_rmsnorm_kernel(
    const float *__restrict__ input,
    const float *__restrict__ residual,
    const float *__restrict__ weight,
    float *__restrict__ output,
    int rows,
    float eps)
{
   constexpr int ITEMS =
       (N + BLOCK_THREADS - 1) / BLOCK_THREADS;

   const int row = blockIdx.x;
   const int tid = threadIdx.x;

   if (row >= rows)
      return;

   const size_t base =
       static_cast<size_t>(row) * N;

   const float *x = input + base;
   const float *r = residual + base;
   float *y = output + base;

   __shared__ float scratch[BLOCK_THREADS / 32];

   float values[ITEMS];
   float local_sum_sq = 0.0f;

#pragma unroll
   for (int i = 0; i < ITEMS; ++i)
   {
      const int idx = tid + i * BLOCK_THREADS;

      if (idx < N)
      {
         const float u = x[idx] + r[idx];

         values[i] = u;

         local_sum_sq = fmaf(
             u, u, local_sum_sq);
      }
   }

   const float sum_sq =
       block_reduce_sum(local_sum_sq, scratch);

   const float mean_sq =
       sum_sq / static_cast<float>(N);

   const float inv_rms =
       rsqrtf(mean_sq + eps);

#pragma unroll
   for (int i = 0; i < ITEMS; ++i)
   {
      const int idx = tid + i * BLOCK_THREADS;

      if (idx < N)
      {
         y[idx] =
             (values[i] * inv_rms) * weight[idx];
      }
   }
}

// ============================================================
// RESIDUAL ADD
// ============================================================

__global__ void residual_add_kernel(
    const float *input,
    const float *residual,
    float *intermediate,
    size_t count)
{
   const size_t idx =
       static_cast<size_t>(blockIdx.x) *
           blockDim.x +
       threadIdx.x;

   if (idx < count)
   {
      intermediate[idx] =
          input[idx] + residual[idx];
   }
}

// ============================================================
// RMSNORM
// ============================================================

template <int BLOCK_THREADS>
__global__ void rmsnorm_kernel(
    const float *__restrict__ input,
    const float *__restrict__ weight,
    float *__restrict__ output,
    int rows,
    float eps)
{
   constexpr int ITEMS =
       (N + BLOCK_THREADS - 1) / BLOCK_THREADS;

   const int row = blockIdx.x;
   const int tid = threadIdx.x;

   if (row >= rows)
      return;

   const size_t base =
       static_cast<size_t>(row) * N;

   const float *x = input + base;
   float *y = output + base;

   __shared__ float scratch[BLOCK_THREADS / 32];

   float values[ITEMS];
   float local_sum_sq = 0.0f;

#pragma unroll
   for (int i = 0; i < ITEMS; ++i)
   {
      const int idx = tid + i * BLOCK_THREADS;

      if (idx < N)
      {
         const float v = x[idx];

         values[i] = v;

         local_sum_sq = fmaf(
             v, v, local_sum_sq);
      }
   }

   const float sum_sq =
       block_reduce_sum(local_sum_sq, scratch);

   const float inv_rms =
       rsqrtf(
           sum_sq / static_cast<float>(N) + eps);

#pragma unroll
   for (int i = 0; i < ITEMS; ++i)
   {
      const int idx = tid + i * BLOCK_THREADS;

      if (idx < N)
      {
         y[idx] =
             (values[i] * inv_rms) * weight[idx];
      }
   }
}

// ============================================================
// KERNEL LAUNCHERS
// ============================================================

void launch_fused(
    const float *input,
    const float *residual,
    const float *weight,
    float *output,
    int rows,
    float eps)
{
   residual_rmsnorm_kernel<THREADS>
       <<<rows, THREADS>>>(
           input,
           residual,
           weight,
           output,
           rows,
           eps);

   CUDA_CHECK(cudaGetLastError());
}

void launch_unfused(
    const float *input,
    const float *residual,
    const float *weight,
    float *intermediate,
    float *output,
    int rows,
    float eps)
{
   const size_t count =
       static_cast<size_t>(rows) * N;

   constexpr int ADD_THREADS = 256;

   const int add_blocks =
       static_cast<int>(
           (count + ADD_THREADS - 1) / ADD_THREADS);

   residual_add_kernel<<<add_blocks, ADD_THREADS>>>(
       input,
       residual,
       intermediate,
       count);

   CUDA_CHECK(cudaGetLastError());

   rmsnorm_kernel<THREADS>
       <<<rows, THREADS>>>(
           intermediate,
           weight,
           output,
           rows,
           eps);

   CUDA_CHECK(cudaGetLastError());
}

// ============================================================
// CPU REFERENCE
// ============================================================

void cpu_reference(
    const std::vector<float> &input,
    const std::vector<float> &residual,
    const std::vector<float> &weight,
    std::vector<float> &output,
    int rows,
    float eps)
{
   unsigned int num_threads =
       std::thread::hardware_concurrency();

   if (num_threads == 0)
      num_threads = 1;

   num_threads = std::min(
       num_threads,
       static_cast<unsigned int>(rows));

   std::cout << "CPU Threads: "
             << num_threads << '\n';

   std::vector<std::thread> workers;
   workers.reserve(num_threads);

   auto worker = [&](int start_row, int end_row)
   {
      for (int row = start_row; row < end_row; ++row)
      {
         const size_t base =
             static_cast<size_t>(row) * N;

         double sum_sq = 0.0;

         for (int j = 0; j < N; ++j)
         {
            const double u =
                static_cast<double>(input[base + j]) +
                static_cast<double>(residual[base + j]);

            sum_sq += u * u;
         }

         const double mean_sq =
             sum_sq / static_cast<double>(N);

         const double inv_rms =
             1.0 / std::sqrt(
                 mean_sq + static_cast<double>(eps));

         for (int j = 0; j < N; ++j)
         {
            const double u =
                static_cast<double>(input[base + j]) +
                static_cast<double>(residual[base + j]);

            output[base + j] =
                static_cast<float>(
                    u * inv_rms *
                    static_cast<double>(weight[j]));
         }
      }
   };

   const int base_rows =
       rows / static_cast<int>(num_threads);

   const int remainder =
       rows % static_cast<int>(num_threads);

   int start_row = 0;

   for (unsigned int t = 0; t < num_threads; ++t)
   {
      const int thread_rows =
          base_rows +
          (t < static_cast<unsigned int>(remainder) ? 1 : 0);

      const int end_row =
          start_row + thread_rows;

      workers.emplace_back(
          worker,
          start_row,
          end_row);

      start_row = end_row;
   }

   for (auto &thread : workers)
   {
      thread.join();
   }
}

// ============================================================
// VALIDATION
// ============================================================

struct ErrorStats
{
   float max_abs = 0.0f;
   float max_rel = 0.0f;
   bool all_finite = true;
   bool passed = true;
};

ErrorStats validate(
    const std::vector<float> &actual,
    const std::vector<float> &reference)
{
   constexpr float ATOL = 1.0e-5f;
   constexpr float RTOL = 1.0e-4f;

   ErrorStats stats;

   for (size_t i = 0; i < actual.size(); ++i)
   {
      const float a = actual[i];
      const float b = reference[i];

      if (!std::isfinite(a))
      {
         stats.all_finite = false;
         stats.passed = false;
         continue;
      }

      const float abs_err =
          std::fabs(a - b);

      const float rel_err =
          abs_err /
          std::max(std::fabs(b), 1.0e-6f);

      stats.max_abs =
          std::max(stats.max_abs, abs_err);

      stats.max_rel =
          std::max(stats.max_rel, rel_err);

      if (abs_err > ATOL + RTOL * std::fabs(b))
      {
         stats.passed = false;
      }
   }

   return stats;
}

// ============================================================
// GPU BENCHMARK
// ============================================================

template <typename Fn>
float benchmark_gpu_ms(
    Fn fn,
    int warmup = 20,
    int iterations = 100)
{
   for (int i = 0; i < warmup; ++i)
   {
      fn();
   }

   CUDA_CHECK(cudaDeviceSynchronize());

   cudaEvent_t start, stop;

   CUDA_CHECK(cudaEventCreate(&start));
   CUDA_CHECK(cudaEventCreate(&stop));

   CUDA_CHECK(cudaEventRecord(start));

   for (int i = 0; i < iterations; ++i)
   {
      fn();
   }

   CUDA_CHECK(cudaEventRecord(stop));
   CUDA_CHECK(cudaEventSynchronize(stop));

   float elapsed_ms = 0.0f;

   CUDA_CHECK(cudaEventElapsedTime(
       &elapsed_ms, start, stop));

   CUDA_CHECK(cudaEventDestroy(start));
   CUDA_CHECK(cudaEventDestroy(stop));

   return elapsed_ms / iterations;
}

// ============================================================
// MAIN
// ============================================================

int main(int argc, char **argv)
{
   try
   {
      int rows = 128;
      unsigned int seed = 12345;
      float eps = EPSILON;

      if (argc >= 2)
         rows = std::stoi(argv[1]);

      if (argc >= 3)
         seed = static_cast<unsigned int>(
             std::stoul(argv[2]));

      if (argc >= 4)
         eps = std::stof(argv[3]);

      if (rows <= 0)
         throw std::invalid_argument(
             "rows must be positive");

      if (!(eps > 0.0f) || !std::isfinite(eps))
         throw std::invalid_argument(
             "epsilon must be finite and positive");

      CUDA_CHECK(cudaSetDevice(0));

      cudaDeviceProp prop{};

      CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

      if (THREADS > prop.maxThreadsPerBlock)
         throw std::runtime_error(
             "THREADS exceeds device block limit");

      const size_t count =
          static_cast<size_t>(rows) * N;

      if (count > SIZE_MAX / sizeof(float))
         throw std::runtime_error(
             "allocation size overflow");

      const size_t data_bytes =
          count * sizeof(float);

      const size_t weight_bytes =
          N * sizeof(float);

      // Host arrays are retained for correctness checking.
      // They are not used to initialize the GPU arrays.

      std::vector<float> h_input(count);
      std::vector<float> h_residual(count);
      std::vector<float> h_weight(N);

      std::vector<float> h_fused(count);
      std::vector<float> h_unfused(count);
      std::vector<float> h_reference(count);

      // =====================================================
      // GPU MEMORY ALLOCATION
      // =====================================================

      float *d_input = nullptr;
      float *d_residual = nullptr;
      float *d_weight = nullptr;
      float *d_intermediate = nullptr;
      float *d_fused = nullptr;
      float *d_unfused = nullptr;

      CUDA_CHECK(cudaMalloc(
          &d_input, data_bytes));

      CUDA_CHECK(cudaMalloc(
          &d_residual, data_bytes));

      CUDA_CHECK(cudaMalloc(
          &d_weight, weight_bytes));

      CUDA_CHECK(cudaMalloc(
          &d_intermediate, data_bytes));

      CUDA_CHECK(cudaMalloc(
          &d_fused, data_bytes));

      CUDA_CHECK(cudaMalloc(
          &d_unfused, data_bytes));

      // =====================================================
      // GPU-SIDE RANDOM INITIALIZATION
      // =====================================================

      std::cout << "\nGPU initialization: Philox\n";

      launch_gpu_initialization(
          d_input,
          d_residual,
          d_weight,
          count,
          seed,
          prop.maxGridSize[0]);

      CUDA_CHECK(cudaDeviceSynchronize());

      // Initialization-only benchmark.
      // This measures the three GPU initialization kernels.

      const float init_ms = benchmark_gpu_ms(
          [&]()
          {
             launch_gpu_initialization(
                 d_input,
                 d_residual,
                 d_weight,
                 count,
                 seed,
                 prop.maxGridSize[0]);
          },
          5,
          30);

      // =====================================================
      // COPY INPUTS TO CPU FOR REFERENCE VALIDATION
      // =====================================================

      CUDA_CHECK(cudaMemcpy(
          h_input.data(),
          d_input,
          data_bytes,
          cudaMemcpyDeviceToHost));

      CUDA_CHECK(cudaMemcpy(
          h_residual.data(),
          d_residual,
          data_bytes,
          cudaMemcpyDeviceToHost));

      CUDA_CHECK(cudaMemcpy(
          h_weight.data(),
          d_weight,
          weight_bytes,
          cudaMemcpyDeviceToHost));

      // =====================================================
      // RUN FUSED IMPLEMENTATION
      // =====================================================

      launch_fused(
          d_input,
          d_residual,
          d_weight,
          d_fused,
          rows,
          eps);

      // =====================================================
      // RUN UNFUSED IMPLEMENTATION
      // =====================================================

      launch_unfused(
          d_input,
          d_residual,
          d_weight,
          d_intermediate,
          d_unfused,
          rows,
          eps);

      CUDA_CHECK(cudaDeviceSynchronize());

      // =====================================================
      // COPY RESULTS FOR VALIDATION
      // =====================================================

      CUDA_CHECK(cudaMemcpy(
          h_fused.data(),
          d_fused,
          data_bytes,
          cudaMemcpyDeviceToHost));

      CUDA_CHECK(cudaMemcpy(
          h_unfused.data(),
          d_unfused,
          data_bytes,
          cudaMemcpyDeviceToHost));

      // =====================================================
      // CPU REFERENCE
      // =====================================================

      cpu_reference(
          h_input,
          h_residual,
          h_weight,
          h_reference,
          rows,
          eps);

      const ErrorStats fused_stats =
          validate(h_fused, h_reference);

      const ErrorStats unfused_stats =
          validate(h_unfused, h_reference);

      // =====================================================
      // GPU PERFORMANCE BENCHMARK
      // =====================================================

      const float fused_ms = benchmark_gpu_ms(
          [&]()
          {
             launch_fused(
                 d_input,
                 d_residual,
                 d_weight,
                 d_fused,
                 rows,
                 eps);
          });

      const float unfused_ms = benchmark_gpu_ms(
          [&]()
          {
             launch_unfused(
                 d_input,
                 d_residual,
                 d_weight,
                 d_intermediate,
                 d_unfused,
                 rows,
                 eps);
          });

      // Three logical arrays are read/written in the fused
      // implementation: input, residual and output.
      //
      // This is an estimated logical bandwidth, not a
      // measurement of physical DRAM traffic.

      const double logical_bytes =
          3.0 * static_cast<double>(data_bytes);

      const double bandwidth_gbs =
          logical_bytes / (fused_ms * 1.0e6);

      const double elements_per_second =
          static_cast<double>(count) /
          (fused_ms * 1.0e-3);

      // =====================================================
      // RESULTS
      // =====================================================

      std::cout << "\n-----------------------------\n";

      std::cout << "CUDA RESIDUAL RMSNORM\n";

      std::cout << "-----------------------------\n";

      std::cout << "GPU: "
                << prop.name << "\n";

      std::cout << "Architecture: "
                << prop.major << "."
                << prop.minor << "\n";

      std::cout << "SM Count: "
                << prop.multiProcessorCount << "\n";

      std::cout << "Rows: "
                << rows << "\n";

      std::cout << "Row length: "
                << N << "\n";

      std::cout << "Data Type: FP32\n";

      std::cout << "Threads/Block: "
                << THREADS << "\n";

      std::cout << "Epsilon: "
                << eps << "\n";

      std::cout << "Random Seed: "
                << seed << "\n";

      std::cout << std::scientific
                << std::setprecision(6);

      // =====================================================
      // INITIALIZATION RESULTS
      // =====================================================

      std::cout << "\nINITIALIZATION\n";

      std::cout << "Philox initialization: "
                << init_ms << " ms\n";

      // =====================================================
      // CORRECTNESS RESULTS
      // =====================================================

      std::cout << "\nCORRECTNESS\n";

      std::cout << "Fused max absolute error: "
                << fused_stats.max_abs << "\n";

      std::cout << "Fused max relative error: "
                << fused_stats.max_rel << "\n";

      std::cout << "Fused finite outputs: "
                << (fused_stats.all_finite
                        ? "PASS"
                        : "FAIL")
                << "\n";

      std::cout << "Fused results: "
                << (fused_stats.passed
                        ? "PASS"
                        : "FAIL")
                << "\n";

      std::cout << "Unfused max absolute error: "
                << unfused_stats.max_abs << "\n";

      std::cout << "Unfused results: "
                << (unfused_stats.passed
                        ? "PASS"
                        : "FAIL")
                << "\n";

      // =====================================================
      // PERFORMANCE RESULTS
      // =====================================================

      std::cout << "\nPERFORMANCE\n";

      std::cout << "Fused latency: "
                << fused_ms << " ms\n";

      std::cout << "Unfused latency: "
                << unfused_ms << " ms\n";

      std::cout << "Estimated bandwidth: "
                << bandwidth_gbs << " GB/s\n";

      std::cout << "Elements/second: "
                << elements_per_second << "\n";

      if (fused_ms > 0.0f)
      {
         std::cout << "Fused speedup: "
                   << unfused_ms / fused_ms
                   << "x\n";
      }

      // =====================================================
      // MEMORY CLEANUP
      // =====================================================

      CUDA_CHECK(cudaFree(d_input));
      CUDA_CHECK(cudaFree(d_residual));
      CUDA_CHECK(cudaFree(d_weight));
      CUDA_CHECK(cudaFree(d_intermediate));
      CUDA_CHECK(cudaFree(d_fused));
      CUDA_CHECK(cudaFree(d_unfused));

      return (
          fused_stats.passed &&
          unfused_stats.passed)
                 ? EXIT_SUCCESS
                 : EXIT_FAILURE;
   }
   catch (const std::exception &e)
   {
      std::cerr << "Error: "
                << e.what() << "\n";

      return EXIT_FAILURE;
   }
}