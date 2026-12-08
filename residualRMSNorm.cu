#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cuda_fp16.h>
#include <type_traits>
#include <string>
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

#define CUDA_CHECK(call)                                             \
   do                                                                \
   {                                                                 \
      cudaError_t err = (call);                                      \
      if (err != cudaSuccess)                                        \
      {                                                              \
         std::cerr << "CUDA Error: " << cudaGetErrorString(err)      \
                   << " at " << __FILE__ << ":" << __LINE__ << "\n"; \
         std::exit(EXIT_FAILURE);                                    \
      }                                                              \
   } while (0)

constexpr float INT8_SCALE = 1.0f / 32.0f;
constexpr float INT8_INV_SCALE = 32.0f;

template <typename T>
struct TypeConverter;

// FP32
template <>
struct TypeConverter<float>
{
   __device__ __host__ static float to_float(float x)
   {
      return x;
   }

   __device__ __host__ static float from_float(float x)
   {
      return x;
   }
};

// FP16
template <>
struct TypeConverter<__half>
{
   __device__ __host__ static float to_float(__half x)
   {
#ifdef __CUDA_ARCH__
      return __half2float(x);
#else
      return static_cast<float>(x);
#endif
   }

   __device__ __host__ static __half from_float(float x)
   {
#ifdef __CUDA_ARCH__
      return __float2half_rn(x);
#else
      return __half(x);
#endif
   }
};

// INT8
template <>
struct TypeConverter<int8_t>
{
   __device__ __host__ static float to_float(int8_t x)
   {
      return static_cast<float>(x) * INT8_SCALE;
   }

   __device__ __host__ static int8_t from_float(float x)
   {
      const float q = nearbyintf(x * INT8_INV_SCALE);

      return static_cast<int8_t>(
          fminf(127.0f, fmaxf(-128.0f, q)));
   }
};

template <typename T>
__device__ __forceinline__ float load_as_float(const T *ptr, int idx)
{
   return TypeConverter<T>::to_float(ptr[idx]);
}

template <typename T>
__device__ __forceinline__ void store_from_float(T *ptr, int idx, float value)
{
   ptr[idx] = TypeConverter<T>::from_float(value);
}
template <typename T>
__global__ void philox_normal_init(
    T *__restrict__ output,
    size_t count,
    unsigned long long seed)
{
   const size_t tid =
       static_cast<size_t>(blockIdx.x) * blockDim.x +
       threadIdx.x;

   const size_t stride =
       static_cast<size_t>(blockDim.x) * gridDim.x;

   curandStatePhilox4_32_10_t state;

   curand_init(
       seed,
       static_cast<unsigned long long>(tid),
       0,
       &state);

   size_t idx = tid * 4;
   const size_t step = stride * 4;

   while (idx < count)
   {
      const float4 values = curand_normal4(&state);

      if (idx < count)
         store_from_float(output, idx, values.x);

      if (idx + 1 < count)
         store_from_float(output, idx + 1, values.y);

      if (idx + 2 < count)
         store_from_float(output, idx + 2, values.z);

      if (idx + 3 < count)
         store_from_float(output, idx + 3, values.w);

      idx += step;
   }
}

template <typename T>
void launch_gpu_initialization(
    T *d_input,
    T *d_residual,
    T *d_weight,
    size_t count,
    unsigned long long seed,
    int max_grid)
{
   constexpr size_t ELEMENTS_PER_BLOCK =
       RNG_THREADS * 4;

   auto get_blocks = [&](size_t n)
   {
      return static_cast<int>(
          std::min(
              (n + ELEMENTS_PER_BLOCK - 1) /
                  ELEMENTS_PER_BLOCK,
              static_cast<size_t>(max_grid)));
   };

   philox_normal_init<T>
       <<<get_blocks(count), RNG_THREADS>>>(
           d_input,
           count,
           seed + 0x9E3779B97F4A7C15ULL);

   CUDA_CHECK(cudaGetLastError());

   philox_normal_init<T>
       <<<get_blocks(count), RNG_THREADS>>>(
           d_residual,
           count,
           seed + 0xD1B54A32D192ED03ULL);

   CUDA_CHECK(cudaGetLastError());

   philox_normal_init<T>
       <<<get_blocks(N), RNG_THREADS>>>(
           d_weight,
           N,
           seed + 0x94D049BB133111EBULL);

   CUDA_CHECK(cudaGetLastError());
}

// WARP REDUCTION

__device__ __forceinline__ float warp_reduce_sum(float value)
{
   for (int offset = 16; offset > 0; offset >>= 1)
   {
      value += __shfl_down_sync(0xffffffffu, value, offset);
   }

   return value;
}

__device__ __forceinline__ float block_reduce_sum(float value, float *scratch)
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

// FUSED RESIDUAL + RMSNORM

template <typename T, int BLOCK_THREADS>
__global__ void residual_rmsnorm_kernel(
    const T *__restrict__ input,
    const T *__restrict__ residual,
    const T *__restrict__ weight,
    T *__restrict__ output,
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

   const T *x = input + base;
   const T *r = residual + base;
   T *y = output + base;

   __shared__ float scratch[BLOCK_THREADS / 32];

   float values[ITEMS];
   float local_sum_sq = 0.0f;

#pragma unroll
   for (int i = 0; i < ITEMS; ++i)
   {
      const int idx = tid + i * BLOCK_THREADS;

      if (idx < N)
      {
         const float xv =
             load_as_float(x, idx);

         const float rv =
             load_as_float(r, idx);

         const float u = xv + rv;

         values[i] = u;

         local_sum_sq =
             fmaf(u, u, local_sum_sq);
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
         const float w =
             load_as_float(weight, idx);

         const float result =
             (values[i] * inv_rms) * w;

         store_from_float(y, idx, result);
      }
   }
}

// RESIDUAL ADD

template <typename T>
__global__ void residual_add_kernel(
    const T *input,
    const T *residual,
    T *intermediate,
    size_t count)
{
   const size_t idx =
       static_cast<size_t>(blockIdx.x) *
           blockDim.x +
       threadIdx.x;

   if (idx < count)
   {
      const float x =
          load_as_float(input, idx);

      const float r =
          load_as_float(residual, idx);

      store_from_float(
          intermediate,
          idx,
          x + r);
   }
}

// RMSNORM

template <typename T, int BLOCK_THREADS>
__global__ void rmsnorm_kernel(
    const T *__restrict__ input,
    const T *__restrict__ weight,
    T *__restrict__ output,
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

   const T *x = input + base;
   T *y = output + base;

   __shared__ float scratch[BLOCK_THREADS / 32];

   float values[ITEMS];
   float local_sum_sq = 0.0f;

#pragma unroll
   for (int i = 0; i < ITEMS; ++i)
   {
      const int idx = tid + i * BLOCK_THREADS;

      if (idx < N)
      {
         const float v =
             load_as_float(x, idx);

         values[i] = v;

         local_sum_sq =
             fmaf(v, v, local_sum_sq);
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
         const float w =
             load_as_float(weight, idx);

         const float result =
             (values[i] * inv_rms) * w;

         store_from_float(y, idx, result);
      }
   }
}

// KERNEL LAUNCHERS

template <typename T>
void launch_fused(
    const T *input,
    const T *residual,
    const T *weight,
    T *output,
    int rows,
    float eps)
{
   residual_rmsnorm_kernel<T, THREADS>
       <<<rows, THREADS>>>(
           input,
           residual,
           weight,
           output,
           rows,
           eps);

   CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void launch_unfused(
    const T *input,
    const T *residual,
    const T *weight,
    T *intermediate,
    T *output,
    int rows,
    float eps)
{
   const size_t count =
       static_cast<size_t>(rows) * N;

   constexpr int ADD_THREADS = 256;

   const int add_blocks =
       static_cast<int>(
           (count + ADD_THREADS - 1) / ADD_THREADS);

   residual_add_kernel<T>
       <<<add_blocks, ADD_THREADS>>>(
           input,
           residual,
           intermediate,
           count);

   CUDA_CHECK(cudaGetLastError());

   rmsnorm_kernel<T, THREADS>
       <<<rows, THREADS>>>(
           intermediate,
           weight,
           output,
           rows,
           eps);

   CUDA_CHECK(cudaGetLastError());
}
template <typename T>
__global__ void convert_to_float_kernel(
    const T *input,
    float *output,
    size_t count)
{
   const size_t idx =
       static_cast<size_t>(blockIdx.x) *
           blockDim.x +
       threadIdx.x;

   if (idx < count)
   {
      output[idx] = load_as_float(input, idx);
   }
}

template <typename T>
__global__ void convert_from_float_kernel(
    const float *input,
    T *output,
    size_t count)
{
   const size_t idx =
       static_cast<size_t>(blockIdx.x) *
           blockDim.x +
       threadIdx.x;

   if (idx < count)
   {
      store_from_float(output, idx, input[idx]);
   }
}
template <typename T>
void run_typed(
    int rows,
    unsigned int seed,
    float eps,
    const cudaDeviceProp &prop)
{
   const size_t count =
       static_cast<size_t>(rows) * N;

   const size_t data_bytes =
       count * sizeof(T);

   const size_t weight_bytes =
       N * sizeof(T);

   // CPU reference buffers (always FP32).

   std::vector<float> h_input(count);
   std::vector<float> h_residual(count);
   std::vector<float> h_weight(N);

   std::vector<float> h_fused(count);
   std::vector<float> h_unfused(count);
   std::vector<float> h_reference(count);

   // GPU buffers (selected storage type).

   T *d_input = nullptr;
   T *d_residual = nullptr;
   T *d_weight = nullptr;
   T *d_intermediate = nullptr;
   T *d_fused = nullptr;
   T *d_unfused = nullptr;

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

   // GPU initialization.

   launch_gpu_initialization<T>(
       d_input,
       d_residual,
       d_weight,
       count,
       seed,
       prop.maxGridSize[0]);

   CUDA_CHECK(cudaDeviceSynchronize());

   // Convert GPU inputs into FP32 for CPU reference.

   constexpr int CONVERT_THREADS = 256;

   const int data_blocks =
       static_cast<int>(
           (count + CONVERT_THREADS - 1) /
           CONVERT_THREADS);

   const int weight_blocks =
       (N + CONVERT_THREADS - 1) /
       CONVERT_THREADS;

   convert_to_float_kernel<T>
       <<<data_blocks, CONVERT_THREADS>>>(
           d_input, nullptr, count);
   float *d_float_input = nullptr;
   float *d_float_residual = nullptr;
   float *d_float_weight = nullptr;
   float *d_float_fused = nullptr;
   float *d_float_unfused = nullptr;

   CUDA_CHECK(cudaMalloc(
       &d_float_input, count * sizeof(float)));

   CUDA_CHECK(cudaMalloc(
       &d_float_residual, count * sizeof(float)));

   CUDA_CHECK(cudaMalloc(
       &d_float_weight, N * sizeof(float)));

   CUDA_CHECK(cudaMalloc(
       &d_float_fused, count * sizeof(float)));

   CUDA_CHECK(cudaMalloc(
       &d_float_unfused, count * sizeof(float)));

   convert_to_float_kernel<T>
       <<<data_blocks, CONVERT_THREADS>>>(
           d_input, d_float_input, count);

   convert_to_float_kernel<T>
       <<<data_blocks, CONVERT_THREADS>>>(
           d_residual, d_float_residual, count);

   convert_to_float_kernel<T>
       <<<weight_blocks, CONVERT_THREADS>>>(
           d_weight, d_float_weight, N);

   CUDA_CHECK(cudaDeviceSynchronize());

   CUDA_CHECK(cudaMemcpy(
       h_input.data(),
       d_float_input,
       count * sizeof(float),
       cudaMemcpyDeviceToHost));

   CUDA_CHECK(cudaMemcpy(
       h_residual.data(),
       d_float_residual,
       count * sizeof(float),
       cudaMemcpyDeviceToHost));

   CUDA_CHECK(cudaMemcpy(
       h_weight.data(),
       d_float_weight,
       N * sizeof(float),
       cudaMemcpyDeviceToHost));

   // Fused implementation.

   launch_fused<T>(
       d_input,
       d_residual,
       d_weight,
       d_fused,
       rows,
       eps);

   // Unfused implementation.

   launch_unfused<T>(
       d_input,
       d_residual,
       d_weight,
       d_intermediate,
       d_unfused,
       rows,
       eps);

   CUDA_CHECK(cudaDeviceSynchronize());

   // Convert GPU outputs into FP32.

   convert_to_float_kernel<T>
       <<<data_blocks, CONVERT_THREADS>>>(
           d_fused, d_float_fused, count);

   convert_to_float_kernel<T>
       <<<data_blocks, CONVERT_THREADS>>>(
           d_unfused, d_float_unfused, count);

   CUDA_CHECK(cudaDeviceSynchronize());

   CUDA_CHECK(cudaMemcpy(
       h_fused.data(),
       d_float_fused,
       count * sizeof(float),
       cudaMemcpyDeviceToHost));

   CUDA_CHECK(cudaMemcpy(
       h_unfused.data(),
       d_float_unfused,
       count * sizeof(float),
       cudaMemcpyDeviceToHost));

   // CPU reference.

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

   // GPU benchmarks.

   const float fused_ms = benchmark_gpu_ms(
       [&]()
       {
          launch_fused<T>(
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
          launch_unfused<T>(
              d_input,
              d_residual,
              d_weight,
              d_intermediate,
              d_unfused,
              rows,
              eps);
       });

   // Report results.

   std::cout << "\nData type: "
             << (std::is_same_v<T, float> ? "FP32" : std::is_same_v<T, __half> ? "FP16"
                                                                               : "INT8")
             << '\n';

   std::cout << "Fused latency: "
             << fused_ms << " ms\n";

   std::cout << "Unfused latency: "
             << unfused_ms << " ms\n";

   std::cout << "Fused max absolute error: "
             << fused_stats.max_abs << '\n';

   std::cout << "Unfused max absolute error: "
             << unfused_stats.max_abs << '\n';

   std::cout << "Fused validation: "
             << (fused_stats.passed ? "PASS" : "FAIL")
             << '\n';

   std::cout << "Unfused validation: "
             << (unfused_stats.passed ? "PASS" : "FAIL")
             << '\n';

   // Cleanup.

   CUDA_CHECK(cudaFree(d_input));
   CUDA_CHECK(cudaFree(d_residual));
   CUDA_CHECK(cudaFree(d_weight));
   CUDA_CHECK(cudaFree(d_intermediate));
   CUDA_CHECK(cudaFree(d_fused));
   CUDA_CHECK(cudaFree(d_unfused));

   CUDA_CHECK(cudaFree(d_float_input));
   CUDA_CHECK(cudaFree(d_float_residual));
   CUDA_CHECK(cudaFree(d_float_weight));
   CUDA_CHECK(cudaFree(d_float_fused));
   CUDA_CHECK(cudaFree(d_float_unfused));

   if (!fused_stats.passed || !unfused_stats.passed)
      throw std::runtime_error("Validation failed");
}
// CPU REFERENCE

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

// VALIDATION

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

// GPU BENCHMARK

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

// MAIN

int main(int argc, char **argv)
{
   try
   {
      // COMMAND LINE ARGUMENTS

      int rows = 128;
      unsigned int seed = 12345;
      float eps = EPSILON;
      std::string dtype = "fp32";

      if (argc >= 2)
         rows = std::stoi(argv[1]);

      if (argc >= 3)
         seed = static_cast<unsigned int>(
             std::stoul(argv[2]));

      if (argc >= 4)
         eps = std::stof(argv[3]);

      if (argc >= 5)
         dtype = argv[4];

      // ARGUMENT VALIDATION

      if (rows <= 0)
         throw std::invalid_argument(
             "rows must be positive");

      if (!(eps > 0.0f) || !std::isfinite(eps))
         throw std::invalid_argument(
             "epsilon must be finite and positive");

      if (dtype != "fp32" &&
          dtype != "fp16" &&
          dtype != "int8")
      {
         throw std::invalid_argument(
             "Supported types: fp32, fp16, int8");
      }

      // CUDA DEVICE INITIALIZATION

      CUDA_CHECK(cudaSetDevice(0));

      cudaDeviceProp prop{};

      CUDA_CHECK(cudaGetDeviceProperties(
          &prop, 0));

      if (THREADS > prop.maxThreadsPerBlock)
      {
         throw std::runtime_error(
             "THREADS exceeds device block limit");
      }

      // ALLOCATION SIZE VALIDATION

      const size_t count =
          static_cast<size_t>(rows) * N;

      if (count > SIZE_MAX / sizeof(float))
      {
         throw std::runtime_error(
             "allocation size overflow");
      }

      // GPU INFORMATION

      std::cout << "\n================================\n";
      std::cout << "CUDA RESIDUAL RMSNORM\n";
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

      std::cout << "Row length: "
                << N << '\n';

      std::cout << "Data Type: "
                << dtype << '\n';

      std::cout << "Threads/Block: "
                << THREADS << '\n';

      std::cout << "Epsilon: "
                << eps << '\n';

      std::cout << "Random Seed: "
                << seed << '\n';

      // DATA TYPE DISPATCH

      std::cout << "\nStarting execution...\n";

      if (dtype == "fp32")
      {
         std::cout << "\nRunning FP32 implementation\n";

         run_typed<float>(
             rows,
             seed,
             eps,
             prop);
      }
      else if (dtype == "fp16")
      {
         std::cout << "\nRunning FP16 implementation\n";

         run_typed<__half>(
             rows,
             seed,
             eps,
             prop);
      }
      else if (dtype == "int8")
      {
         std::cout << "\nRunning INT8 implementation\n";

         run_typed<int8_t>(
             rows,
             seed,
             eps,
             prop);
      }

      std::cout << "\nExecution completed successfully.\n";

      return EXIT_SUCCESS;
   }
   catch (const std::exception &e)
   {
      std::cerr << "\nError: "
                << e.what() << '\n';

      return EXIT_FAILURE;
   }
}
