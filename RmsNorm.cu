#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <math_constants.h>
#include <cuda_fp16.h>
#include <type_traits>
#include <string>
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


constexpr float INT8_SCALE = 1.0f / 32.0f;
constexpr float INT8_INV_SCALE = 32.0f;

template <typename T>
struct TypeConverter;

// FP32
template <>
struct TypeConverter<float>
{
   __device__ __forceinline__ static float to_float(float x)
   {
      return x;
   }

   __device__ __forceinline__ static float from_float(float x)
   {
      return x;
   }
};

// FP16
template <>
struct TypeConverter<__half>
{
   __device__ __forceinline__ static float to_float(__half x)
   {
      return __half2float(x);
   }

   __device__ __forceinline__ static __half from_float(float x)
   {
      return __float2half_rn(x);
   }
};

// INT8
template <>
struct TypeConverter<int8_t>
{
   __device__ __forceinline__ static float to_float(int8_t x)
   {
      return static_cast<float>(x) * INT8_SCALE;
   }

   __device__ __forceinline__ static int8_t from_float(float x)
   {
      const float q =
          nearbyintf(x * INT8_INV_SCALE);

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
__global__ void philox_init_kernel(
    T *__restrict__ output,
    size_t count,
    unsigned long long seed)
{
   const size_t tid =
       static_cast<size_t>(blockIdx.x) * blockDim.x +
       threadIdx.x;

   const size_t total_threads =
       static_cast<size_t>(gridDim.x) * blockDim.x;

   curandStatePhilox4_32_10_t state;

   curand_init(
       seed,
       static_cast<unsigned long long>(tid),
       0,
       &state);

   size_t idx = tid * 4;
   const size_t stride = total_threads * 4;

   while (idx < count)
   {
      const float4 random_values =
          curand_normal4(&state);

      if (idx < count)
         store_from_float(output, idx, random_values.x);

      if (idx + 1 < count)
         store_from_float(output, idx + 1, random_values.y);

      if (idx + 2 < count)
         store_from_float(output, idx + 2, random_values.z);

      if (idx + 3 < count)
         store_from_float(output, idx + 3, random_values.w);

      idx += stride;
   }
}

// GPU INITIALIZATION LAUNCHER

template <typename T>
void launch_philox_init(
    T *d_input,
    T *d_weight,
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

   const unsigned long long input_seed =
       seed ^ 0x9E3779B97F4A7C15ULL;

   const unsigned long long weight_seed =
       seed ^ 0xD1B54A32D192ED03ULL;

   philox_init_kernel<T>
       <<<calculate_blocks(count),
          RNG_THREADS, 0, stream>>>(
           d_input,
           count,
           input_seed);

   CUDA_CHECK(cudaGetLastError());

   philox_init_kernel<T>
       <<<calculate_blocks(N),
          RNG_THREADS, 0, stream>>>(
           d_weight,
           N,
           weight_seed);

   CUDA_CHECK(cudaGetLastError());
}

// WARP REDUCTION

__device__ __forceinline__ float warp_reduce_sum(float value)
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

// BLOCK REDUCTION

template <int BLOCK_THREADS>
__device__ __forceinline__ float block_reduce_sum(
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

// RMSNORM KERNEL

template <typename T, int BLOCK_THREADS>
__global__ void rmsnorm_kernel(
    const T *__restrict__ input,
    const T *__restrict__ weight,
    T *__restrict__ output,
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

   const T *x = input + base;
   T *y = output + base;

   __shared__ float scratch[BLOCK_THREADS / 32];

   float values[ITEMS];

   float local_sum_sq = 0.0f;

   // LOAD INPUT AND ACCUMULATE IN FP32

#pragma unroll
   for (int i = 0; i < ITEMS; ++i)
   {
      const int idx =
          tid + i * BLOCK_THREADS;

      const float v =
          load_as_float(x, idx);

      values[i] = v;

      local_sum_sq =
          fmaf(v, v, local_sum_sq);
   }

   // BLOCK REDUCTION

   const float sum_sq =
       block_reduce_sum<BLOCK_THREADS>(
           local_sum_sq,
           scratch);

   const float mean_sq =
       sum_sq / static_cast<float>(N);

   const float inv_rms =
       rsqrtf(mean_sq + eps);

   // NORMALIZATION AND WEIGHT APPLICATION

#pragma unroll
   for (int i = 0; i < ITEMS; ++i)
   {
      const int idx =
          tid + i * BLOCK_THREADS;

      const float w =
          load_as_float(weight, idx);

      const float result =
          (values[i] * inv_rms) * w;

      store_from_float(
          y,
          idx,
          result);
   }
}

// RMSNORM LAUNCHER

template <typename T>
void launch_rmsnorm(
    const T *input,
    const T *weight,
    T *output,
    int rows,
    float eps = EPSILON,
    cudaStream_t stream = nullptr)
{
   rmsnorm_kernel<T, THREADS>
       <<<rows, THREADS, 0, stream>>>(
           input,
           weight,
           output,
           rows,
           eps);

   CUDA_CHECK(cudaGetLastError());
}
// CONVERT GPU DATA TO FP32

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
      output[idx] =
          load_as_float(input, static_cast<int>(idx));
   }
}
// CPU REFERENCE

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

// ERROR STATISTICS

struct ErrorStats
{
   float max_abs_error = 0.0f;
   float max_rel_error = 0.0f;
   bool finite = true;
};

// VALIDATION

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

// GPU INITIALIZATION BENCHMARK

template <typename T>
float benchmark_init_ms(
    T *d_input,
    T *d_weight,
    size_t count,
    unsigned long long seed,
    int max_grid,
    int warmup = 5,
    int iterations = 30)
{
   for (int i = 0; i < warmup; ++i)
   {
      launch_philox_init<T>(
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
      launch_philox_init<T>(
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

// GPU RMSNORM BENCHMARK

template <typename T>
float benchmark_gpu_ms(
    const T *d_input,
    const T *d_weight,
    T *d_output,
    int rows,
    float eps,
    int warmup = 20,
    int iterations = 100)
{
   for (int i = 0; i < warmup; ++i)
   {
      launch_rmsnorm<T>(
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
      launch_rmsnorm<T>(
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

template <typename T>
bool run_typed(
    int rows,
    unsigned int seed,
    float eps,
    const cudaDeviceProp &prop)
{
   const size_t count =
       static_cast<size_t>(rows) * N;

   const size_t input_bytes =
       count * sizeof(T);

   const size_t weight_bytes =
       static_cast<size_t>(N) * sizeof(T);

   // HOST BUFFERS - FP32 REFERENCE

   std::vector<float> h_input(count);
   std::vector<float> h_weight(N);
   std::vector<float> h_output(count);
   std::vector<float> h_reference(count);

   // GPU BUFFERS - SELECTED DATA TYPE

   T *d_input = nullptr;
   T *d_weight = nullptr;
   T *d_output = nullptr;

   float *d_float_input = nullptr;
   float *d_float_weight = nullptr;
   float *d_float_output = nullptr;

   try
   {
      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(&d_input),
          input_bytes));

      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(&d_weight),
          weight_bytes));

      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(&d_output),
          input_bytes));

      // Temporary FP32 conversion buffers.

      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(&d_float_input),
          count * sizeof(float)));

      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(&d_float_weight),
          N * sizeof(float)));

      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(&d_float_output),
          count * sizeof(float)));

      // GPU PHILOX INITIALIZATION

      std::cout << "\nGPU initialization: Philox\n";

      launch_philox_init<T>(
          d_input,
          d_weight,
          count,
          seed,
          prop.maxGridSize[0]);

      CUDA_CHECK(cudaDeviceSynchronize());

      const float initialization_ms =
          benchmark_init_ms<T>(
              d_input,
              d_weight,
              count,
              seed,
              prop.maxGridSize[0]);

      // CONVERT INPUTS TO FP32

      constexpr int CONVERT_THREADS = 256;

      const int input_blocks =
          static_cast<int>(
              (count + CONVERT_THREADS - 1) /
              CONVERT_THREADS);

      const int weight_blocks =
          (N + CONVERT_THREADS - 1) /
          CONVERT_THREADS;

      convert_to_float_kernel<T>
          <<<input_blocks, CONVERT_THREADS>>>(
              d_input,
              d_float_input,
              count);

      convert_to_float_kernel<T>
          <<<weight_blocks, CONVERT_THREADS>>>(
              d_weight,
              d_float_weight,
              N);

      CUDA_CHECK(cudaGetLastError());

      CUDA_CHECK(cudaDeviceSynchronize());

      CUDA_CHECK(cudaMemcpy(
          h_input.data(),
          d_float_input,
          count * sizeof(float),
          cudaMemcpyDeviceToHost));

      CUDA_CHECK(cudaMemcpy(
          h_weight.data(),
          d_float_weight,
          N * sizeof(float),
          cudaMemcpyDeviceToHost));

      // GPU RMSNORM

      launch_rmsnorm<T>(
          d_input,
          d_weight,
          d_output,
          rows,
          eps);

      CUDA_CHECK(cudaDeviceSynchronize());

      // CONVERT OUTPUT TO FP32

      convert_to_float_kernel<T>
          <<<input_blocks, CONVERT_THREADS>>>(
              d_output,
              d_float_output,
              count);

      CUDA_CHECK(cudaGetLastError());

      CUDA_CHECK(cudaDeviceSynchronize());

      CUDA_CHECK(cudaMemcpy(
          h_output.data(),
          d_float_output,
          count * sizeof(float),
          cudaMemcpyDeviceToHost));

      // CPU REFERENCE

      cpu_rmsnorm(
          h_input,
          h_weight,
          h_reference,
          rows,
          eps);

      // VALIDATION

      const ErrorStats stats =
          validate_output(
              h_output,
              h_reference);

      float atol = 1.0e-5f;
      float rtol = 1.0e-4f;

      if constexpr (std::is_same_v<T, __half>)
      {
         atol = 2.0e-3f;
         rtol = 2.0e-3f;
      }
      else if constexpr (std::is_same_v<T, int8_t>)
      {
         atol = 5.0e-2f;
         rtol = 5.0e-2f;
      }

      bool close = true;

      for (size_t i = 0; i < count; ++i)
      {
         const float a = h_output[i];
         const float b = h_reference[i];

         if (!std::isfinite(a) ||
             std::fabs(a - b) >
                 atol + rtol * std::fabs(b))
         {
            close = false;
            break;
         }
      }

      const bool correct =
          stats.finite && close;

      // GPU BENCHMARK

      float latency_ms = 0.0f;

      if (correct)
      {
         latency_ms =
             benchmark_gpu_ms<T>(
                 d_input,
                 d_weight,
                 d_output,
                 rows,
                 eps);
      }

      // PERFORMANCE CALCULATIONS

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

      // RESULTS

      const char *type_name =
          std::is_same_v<T, float> ? "FP32" : std::is_same_v<T, __half> ? "FP16"
                                                                        : "INT8";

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

      std::cout << "Data Type: "
                << type_name << '\n';

      std::cout << "Element Size: "
                << sizeof(T) << " bytes\n";

      std::cout << "GPU Input Memory: "
                << input_bytes / (1024.0 * 1024.0)
                << " MB\n";

      std::cout << "Threads / Block: "
                << THREADS << '\n';

      std::cout << "Epsilon: "
                << eps << '\n';

      std::cout << "Random Seed: "
                << seed << '\n';

      std::cout << std::scientific
                << std::setprecision(6);

      // INITIALIZATION RESULTS

      std::cout << "\nINITIALIZATION\n";

      std::cout << "GPU Philox initialization: "
                << initialization_ms << " ms\n";

      // CORRECTNESS RESULTS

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

      // PERFORMANCE RESULTS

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
         std::cout
             << "Benchmark skipped: validation failed.\n";
      }

      // CLEANUP

      CUDA_CHECK(cudaFree(d_input));
      d_input = nullptr;

      CUDA_CHECK(cudaFree(d_weight));
      d_weight = nullptr;

      CUDA_CHECK(cudaFree(d_output));
      d_output = nullptr;

      CUDA_CHECK(cudaFree(d_float_input));
      d_float_input = nullptr;

      CUDA_CHECK(cudaFree(d_float_weight));
      d_float_weight = nullptr;

      CUDA_CHECK(cudaFree(d_float_output));
      d_float_output = nullptr;

      return correct;
   }
   catch (...)
   {
      if (d_input)
         cudaFree(d_input);
      if (d_weight)
         cudaFree(d_weight);
      if (d_output)
         cudaFree(d_output);

      if (d_float_input)
         cudaFree(d_float_input);
      if (d_float_weight)
         cudaFree(d_float_weight);
      if (d_float_output)
         cudaFree(d_float_output);

      throw;
   }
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
             "Allocation size overflow");
      }

      // GPU INFORMATION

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

      std::cout << "Data Type: "
                << dtype << '\n';

      std::cout << "Threads / Block: "
                << THREADS << '\n';

      std::cout << "Epsilon: "
                << eps << '\n';

      std::cout << "Random Seed: "
                << seed << '\n';

      // DATA TYPE DISPATCH

      bool correct = false;

      if (dtype == "fp32")
      {
         std::cout << "\nRunning FP32 RMSNorm\n";

         correct = run_typed<float>(
             rows, seed, eps, prop);
      }
      else if (dtype == "fp16")
      {
         std::cout << "\nRunning FP16 RMSNorm\n";

         correct = run_typed<__half>(
             rows, seed, eps, prop);
      }
      else if (dtype == "int8")
      {
         std::cout << "\nRunning INT8 RMSNorm\n";

         correct = run_typed<int8_t>(
             rows, seed, eps, prop);
      }

      std::cout << "\n================================\n";

      std::cout << "Final Result: "
                << (correct ? "PASS" : "FAIL")
                << '\n';

      std::cout << "================================\n";

      return correct
                 ? EXIT_SUCCESS
                 : EXIT_FAILURE;
   }
   catch (const std::exception &e)
   {
      std::cerr << "\nError: "
                << e.what() << '\n';

      return EXIT_FAILURE;
   }
}
