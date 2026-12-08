#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <math_constants.h>

#include <thread>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <limits>
#include <cstdint>

constexpr int N = 16384;
constexpr int THREADS = 128;
constexpr int WARPS = THREADS / 32;
constexpr int RNG_THREADS = 256;

constexpr unsigned FULL_MASK = 0xffffffffu;
constexpr float EPSILON = 1.0e-5f;

#define CUDA_CHECK(call)                                    \
   do                                                       \
   {                                                        \
      cudaError_t err = (call);                             \
      if (err != cudaSuccess)                               \
      {                                                     \
         std::cerr << "CUDA Error: "                        \
                   << cudaGetErrorString(err)               \
                   << " at " << __FILE__ << ":" << __LINE__ \
                   << std::endl;                            \
         std::exit(EXIT_FAILURE);                           \
      }                                                     \
   } while (0)

// ============================================================
// GPU RANDOM INITIALIZATION - PHILOX
// ============================================================

__global__ void philox_init_kernel(
    float *__restrict__ output,
    size_t count,
    unsigned long long seed)
{
   const size_t tid =
       static_cast<size_t>(blockIdx.x) * blockDim.x +
       threadIdx.x;

   const size_t total_threads =
       static_cast<size_t>(gridDim.x) * blockDim.x;

   curandStatePhilox4_32_10_t state;

   // Independent Philox subsequence for each GPU thread.
   curand_init(
       seed,
       static_cast<unsigned long long>(tid),
       0,
       &state);

   // Each invocation generates four FP32 Gaussian values.
   size_t idx = tid * 4;
   const size_t stride = total_threads * 4;

   while (idx < count)
   {
      const float4 random_values =
          curand_normal4(&state);

      if (idx < count)
         output[idx] = random_values.x;

      if (idx + 1 < count)
         output[idx + 1] = random_values.y;

      if (idx + 2 < count)
         output[idx + 2] = random_values.z;

      if (idx + 3 < count)
         output[idx + 3] = random_values.w;

      idx += stride;
   }
}

// ============================================================
// GPU INITIALIZATION LAUNCHER
// ============================================================

void launch_philox_init(
    float *d_input,
    float *d_weight,
    size_t count,
    unsigned long long seed,
    int max_grid,
    cudaStream_t stream = nullptr)
{
   constexpr size_t ELEMENTS_PER_BLOCK =
       RNG_THREADS * 4ULL;

   auto calculate_blocks = [&](size_t elements)
   {
      const size_t required =
          (elements + ELEMENTS_PER_BLOCK - 1) /
          ELEMENTS_PER_BLOCK;

      return static_cast<int>(
          std::min(
              required,
              static_cast<size_t>(max_grid)));
   };

   // Different seeds produce independent input and weight streams.
   const unsigned long long input_seed =
       seed ^ 0x9E3779B97F4A7C15ULL;

   const unsigned long long weight_seed =
       seed ^ 0xD1B54A32D192ED03ULL;

   const int input_blocks =
       calculate_blocks(count);

   const int weight_blocks =
       calculate_blocks(N);

   philox_init_kernel<<<
       input_blocks,
       RNG_THREADS,
       0,
       stream>>>(
           d_input,
           count,
           input_seed);

   CUDA_CHECK(cudaGetLastError());

   philox_init_kernel<<<
       weight_blocks,
       RNG_THREADS,
       0,
       stream>>>(
           d_weight,
           N,
           weight_seed);

   CUDA_CHECK(cudaGetLastError());
}

// ============================================================
// WARP REDUCTION
// ============================================================

__device__ __forceinline__
float warp_reduce_sum(float value)
{
#pragma unroll
   for (int offset = 16; offset > 0; offset >>= 1)
   {
      value += __shfl_down_sync(
          FULL_MASK,
          value,
          offset);
   }

   return value;
}

// ============================================================
// BLOCK REDUCTION
// ============================================================

template <int BLOCK_THREADS>
__device__ __forceinline__
float block_reduce_sum(
    float value,
    float *scratch)
{
   constexpr int NUM_WARPS =
       BLOCK_THREADS / 32;

   const int lane =
       threadIdx.x & 31;

   const int warp =
       threadIdx.x >> 5;

   value = warp_reduce_sum(value);

   if (lane == 0)
   {
      scratch[warp] = value;
   }

   __syncthreads();

   if (warp == 0)
   {
      value =
          (lane < NUM_WARPS)
              ? scratch[lane]
              : 0.0f;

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
// RMSNORM KERNEL
// ============================================================

template <int BLOCK_THREADS>
__global__ void rmsnorm_kernel(
    const float *__restrict__ input,
    const float *__restrict__ weight,
    float *__restrict__ output,
    int rows,
    float eps)
{
   static_assert(
       BLOCK_THREADS % 32 == 0,
       "BLOCK_THREADS must be a multiple of 32");

   static_assert(
       N % BLOCK_THREADS == 0,
       "N must be divisible by BLOCK_THREADS");

   constexpr int ITEMS =
       N / BLOCK_THREADS;

   const int row = blockIdx.x;
   const int tid = threadIdx.x;

   if (row >= rows)
      return;

   const size_t base =
       static_cast<size_t>(row) * N;

   const float *x = input + base;
   float *y = output + base;

   __shared__ float scratch[
       BLOCK_THREADS / 32];

   float values[ITEMS];

   float local_sum_sq = 0.0f;

   // Load and accumulate.
#pragma unroll
   for (int i = 0; i < ITEMS; ++i)
   {
      const int idx =
          tid + i * BLOCK_THREADS;

      const float v = x[idx];

      values[i] = v;

      local_sum_sq = fmaf(
          v,
          v,
          local_sum_sq);
   }

   // Block-wide reduction.
   const float sum_sq =
       block_reduce_sum<BLOCK_THREADS>(
           local_sum_sq,
           scratch);

   const float mean_sq =
       sum_sq / static_cast<float>(N);

   const float inv_rms =
       rsqrtf(mean_sq + eps);

   // Normalize and apply weights.
#pragma unroll
   for (int i = 0; i < ITEMS; ++i)
   {
      const int idx =
          tid + i * BLOCK_THREADS;

      y[idx] =
          (values[i] * inv_rms) * weight[idx];
   }
}

// ============================================================
// RMSNORM LAUNCHER
// ============================================================

void launch_rmsnorm(
    const float *input,
    const float *weight,
    float *output,
    int rows,
    float eps = EPSILON,
    cudaStream_t stream = nullptr)
{
   rmsnorm_kernel<THREADS>
       <<<rows, THREADS, 0, stream>>>(
           input,
           weight,
           output,
           rows,
           eps);

   CUDA_CHECK(cudaGetLastError());
}

// ============================================================
// CPU REFERENCE
// ============================================================

void cpu_rmsnorm(
    const std::vector<float> &input,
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
      for (int row = start_row;
           row < end_row;
           ++row)
      {
         const size_t base =
             static_cast<size_t>(row) * N;

         double sum_sq = 0.0;

         for (int j = 0; j < N; ++j)
         {
            const double v =
                input[base + j];

            sum_sq += v * v;
         }

         const double mean_sq =
             sum_sq / static_cast<double>(N);

         const double inv_rms =
             1.0 / std::sqrt(mean_sq + eps);

         for (int j = 0; j < N; ++j)
         {
            output[base + j] =
                static_cast<float>(
                    static_cast<double>(
                        input[base + j]) *
                    inv_rms *
                    weight[j]);
         }
      }
   };

   const int base_rows =
       rows / static_cast<int>(num_threads);

   const int remainder =
       rows % static_cast<int>(num_threads);

   int start_row = 0;

   for (unsigned int t = 0;
        t < num_threads;
        ++t)
   {
      const int thread_rows =
          base_rows +
          (t < static_cast<unsigned int>(remainder)
               ? 1
               : 0);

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
// ERROR STATISTICS
// ============================================================

struct ErrorStats
{
   float max_abs_error = 0.0f;
   float max_rel_error = 0.0f;
   bool finite = true;
};

// ============================================================
// VALIDATION
// ============================================================

ErrorStats validate_output(
    const std::vector<float> &actual,
    const std::vector<float> &reference)
{
   ErrorStats stats;

   for (size_t i = 0; i < actual.size(); ++i)
   {
      const float a = actual[i];
      const float b = reference[i];

      if (!std::isfinite(a))
      {
         stats.finite = false;
         continue;
      }

      const float abs_error =
          std::fabs(a - b);

      const float rel_error =
          abs_error /
          std::max(std::fabs(b), 1.0e-6f);

      stats.max_abs_error =
          std::max(
              stats.max_abs_error,
              abs_error);

      stats.max_rel_error =
          std::max(
              stats.max_rel_error,
              rel_error);
   }

   return stats;
}

// ============================================================
// GPU INITIALIZATION BENCHMARK
// ============================================================

float benchmark_init_ms(
    float *d_input,
    float *d_weight,
    size_t count,
    unsigned long long seed,
    int max_grid,
    int warmup = 5,
    int iterations = 30)
{
   for (int i = 0; i < warmup; ++i)
   {
      launch_philox_init(
          d_input,
          d_weight,
          count,
          seed,
          max_grid);
   }

   CUDA_CHECK(cudaDeviceSynchronize());

   cudaEvent_t start, stop;

   CUDA_CHECK(cudaEventCreate(&start));
   CUDA_CHECK(cudaEventCreate(&stop));

   CUDA_CHECK(cudaEventRecord(start));

   for (int i = 0; i < iterations; ++i)
   {
      launch_philox_init(
          d_input,
          d_weight,
          count,
          seed,
          max_grid);
   }

   CUDA_CHECK(cudaGetLastError());

   CUDA_CHECK(cudaEventRecord(stop));
   CUDA_CHECK(cudaEventSynchronize(stop));

   float elapsed_ms = 0.0f;

   CUDA_CHECK(cudaEventElapsedTime(
       &elapsed_ms,
       start,
       stop));

   CUDA_CHECK(cudaEventDestroy(start));
   CUDA_CHECK(cudaEventDestroy(stop));

   return elapsed_ms / iterations;
}

// ============================================================
// GPU RMSNORM BENCHMARK
// ============================================================

float benchmark_gpu_ms(
    const float *d_input,
    const float *d_weight,
    float *d_output,
    int rows,
    float eps,
    int warmup = 20,
    int iterations = 100)
{
   for (int i = 0; i < warmup; ++i)
   {
      launch_rmsnorm(
          d_input,
          d_weight,
          d_output,
          rows,
          eps);
   }

   CUDA_CHECK(cudaDeviceSynchronize());

   cudaEvent_t start, stop;

   CUDA_CHECK(cudaEventCreate(&start));
   CUDA_CHECK(cudaEventCreate(&stop));

   CUDA_CHECK(cudaEventRecord(start));

   for (int i = 0; i < iterations; ++i)
   {
      launch_rmsnorm(
          d_input,
          d_weight,
          d_output,
          rows,
          eps);
   }

      CUDA_CHECK(cudaGetLastError());

   CUDA_CHECK(cudaEventRecord(stop));

   CUDA_CHECK(cudaEventSynchronize(stop));

   float elapsed_ms = 0.0f;

   CUDA_CHECK(cudaEventElapsedTime(
       &elapsed_ms,
       start,
       stop));

   CUDA_CHECK(cudaEventDestroy(start));
   CUDA_CHECK(cudaEventDestroy(stop));

   return elapsed_ms / iterations;
}

// ============================================================
// MAIN
// ============================================================

int main(int argc, char **argv)
{
   float *d_input = nullptr;
   float *d_weight = nullptr;
   float *d_output = nullptr;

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

      CUDA_CHECK(cudaGetDeviceProperties(
          &prop, 0));

      if (THREADS > prop.maxThreadsPerBlock)
         throw std::runtime_error(
             "THREADS exceeds device block limit");

      const size_t count =
          static_cast<size_t>(rows) * N;

      if (count > SIZE_MAX / sizeof(float))
         throw std::runtime_error(
             "Allocation size overflow");

      const size_t input_bytes =
          count * sizeof(float);

      const size_t weight_bytes =
          static_cast<size_t>(N) * sizeof(float);

      // Host buffers for CPU reference and validation.
      std::vector<float> h_input(count);
      std::vector<float> h_weight(N);
      std::vector<float> h_output(count);
      std::vector<float> h_reference(count);

      // =====================================================
      // GPU MEMORY ALLOCATION
      // =====================================================

      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(&d_input),
          input_bytes));

      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(&d_weight),
          weight_bytes));

      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(&d_output),
          input_bytes));

      // =====================================================
      // GPU RANDOM INITIALIZATION
      // =====================================================

      std::cout << "Initializing matrices on GPU using Philox...\n";

      launch_gpu_initialization(
          d_input,
          d_weight,
          count,
          seed,
          prop.maxGridSize[0]);

      CUDA_CHECK(cudaDeviceSynchronize());

      const float initialization_ms =
          benchmark_initialization(
              d_input,
              d_weight,
              count,
              seed,
              prop.maxGridSize[0]);

      // =====================================================
      // COPY INPUTS TO CPU FOR VALIDATION
      // =====================================================

      CUDA_CHECK(cudaMemcpy(
          h_input.data(),
          d_input,
          input_bytes,
          cudaMemcpyDeviceToHost));

      CUDA_CHECK(cudaMemcpy(
          h_weight.data(),
          d_weight,
          weight_bytes,
          cudaMemcpyDeviceToHost));

      // =====================================================
      // GPU RMSNORM
      // =====================================================

      launch_rmsnorm(
          d_input,
          d_weight,
          d_output,
          rows,
          eps);

      CUDA_CHECK(cudaDeviceSynchronize());

      // =====================================================
      // COPY OUTPUT TO CPU
      // =====================================================

      CUDA_CHECK(cudaMemcpy(
          h_output.data(),
          d_output,
          input_bytes,
          cudaMemcpyDeviceToHost));

      // =====================================================
      // CPU REFERENCE
      // =====================================================

      cpu_rmsnorm(
          h_input,
          h_weight,
          h_reference,
          rows,
          eps);

      // =====================================================
      // VALIDATION
      // =====================================================

      const ErrorStats stats =
          validate_output(
              h_output,
              h_reference);

      constexpr float ATOL = 1.0e-5f;
      constexpr float RTOL = 1.0e-4f;

      bool close = true;

      for (size_t i = 0; i < count; ++i)
      {
         const float a = h_output[i];
         const float b = h_reference[i];

         if (!std::isfinite(a) ||
             std::fabs(a - b) >
                 ATOL + RTOL * std::fabs(b))
         {
            close = false;
            break;
         }
      }

      const bool correct =
          stats.finite && close;

      // =====================================================
      // GPU BENCHMARK
      // =====================================================

      float latency_ms = 0.0f;

      if (correct)
      {
         latency_ms = benchmark_gpu_ms(
             d_input,
             d_weight,
             d_output,
             rows,
             eps);
      }

      // =====================================================
      // PERFORMANCE CALCULATIONS
      // =====================================================

      double bandwidth_gbs = 0.0;
      double elements_per_second = 0.0;

      if (latency_ms > 0.0f)
      {
         const double logical_bytes =
             static_cast<double>(input_bytes) * 2.0 +
             static_cast<double>(weight_bytes);

         bandwidth_gbs =
             logical_bytes /
             (static_cast<double>(latency_ms) * 1.0e6);

         elements_per_second =
             static_cast<double>(count) /
             (static_cast<double>(latency_ms) * 1.0e-3);
      }

      // =====================================================
      // RESULTS
      // =====================================================

      std::cout << "\n================================\n";
      std::cout << "CUDA RMSNORM - PHILOX VERSION\n";
      std::cout << "================================\n";

      std::cout << "GPU: "
                << prop.name << '\n';

      std::cout << "Architecture: "
                << prop.major << "."
                << prop.minor << '\n';

      std::cout << "SM Count: "
                << prop.multiProcessorCount << '\n';

      std::cout << "Rows: "
                << rows << '\n';

      std::cout << "Row Length: "
                << N << '\n';

      std::cout << "Data Type: FP32\n";

      std::cout << "Threads / Block: "
                << THREADS << '\n';

      std::cout << "Epsilon: "
                << eps << '\n';

      std::cout << "Random Seed: "
                << seed << '\n';

      std::cout << std::scientific
                << std::setprecision(6);

      // =====================================================
      // INITIALIZATION RESULTS
      // =====================================================

      std::cout << "\nINITIALIZATION\n";

      std::cout << "GPU Philox initialization: "
                << initialization_ms << " ms\n";

      // =====================================================
      // CORRECTNESS RESULTS
      // =====================================================

      std::cout << "\nCORRECTNESS\n";

      std::cout << "All finite: "
                << (stats.finite ? "PASS" : "FAIL")
                << '\n';

      std::cout << "Maximum absolute error: "
                << stats.max_abs_error << '\n';

      std::cout << "Maximum relative error: "
                << stats.max_rel_error << '\n';

      std::cout << "Validation: "
                << (correct ? "PASS" : "FAIL")
                << '\n';

      // =====================================================
      // PERFORMANCE RESULTS
      // =====================================================

      std::cout << "\nPERFORMANCE\n";

      if (correct)
      {
         std::cout << "RMSNorm latency: "
                   << latency_ms << " ms\n";

         std::cout << "Logical bandwidth: "
                   << bandwidth_gbs << " GB/s\n";

         std::cout << "Elements per second: "
                   << elements_per_second << '\n';
      }
      else
      {
         std::cout << "Benchmark skipped: validation failed.\n";
      }

      // =====================================================
      // CLEANUP
      // =====================================================

      CUDA_CHECK(cudaFree(d_input));
      d_input = nullptr;

      CUDA_CHECK(cudaFree(d_weight));
      d_weight = nullptr;

      CUDA_CHECK(cudaFree(d_output));
      d_output = nullptr;

      return correct ? EXIT_SUCCESS : EXIT_FAILURE;
   }
   catch (const std::exception &e)
   {
      std::cerr << "Error: "
                << e.what() << '\n';

      if (d_input != nullptr)
         cudaFree(d_input);

      if (d_weight != nullptr)
         cudaFree(d_weight);

      if (d_output != nullptr)
         cudaFree(d_output);

      return EXIT_FAILURE;
   }
}