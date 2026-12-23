// Single-device, single-caller workspace. Call only after the producer has
// finished.
#include <algorithm>
#include <cstring>
#include <cuda_runtime.h>
#include <memory>
#include <new>

#ifndef ACTIVE_CLASSES
#define ACTIVE_CLASSES 80
#endif
static_assert(ACTIVE_CLASSES >= 1 && ACTIVE_CLASSES <= 80);
namespace {
constexpr int N = 33600, K = ACTIVE_CLASSES, bytes = 84 * N * sizeof(float);
struct Row {
  float index, label, score, box[4];
};
static_assert(sizeof(Row) == 28, "unexpected padding");

constexpr int max_batch = 8;

template <bool two_pass, bool four_way = false, bool batched = false>
__global__ void scan(const float *__restrict__ raw, Row *rows, int *count,
                     int active = K, int stride = 0, float threshold = 0.15f) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N)
    return;
  if constexpr (batched) {
    raw += blockIdx.y * stride;
    rows += blockIdx.y * N;
    count += blockIdx.y;
  }
  float high = raw[4 * N + i];
  int label = 0;
  if (two_pass) {
    // Break the dependency chain. Only qualifying locations need a label.
    float m[4] = {high, high, high, high};
#pragma unroll
    for (int c = 1; c < K; c++)
      m[c % 4] = fmaxf(m[c % 4], raw[(4 + c) * N + i]);
    high = fmaxf(fmaxf(m[0], m[1]), fmaxf(m[2], m[3]));
    if (high < 0.15f)
      return;
    while (label < K - 1 && raw[(4 + label) * N + i] != high)
      ++label;
  } else if (four_way) {
    // Four independent maxima. Merge equal scores by original class index.
    float m[4] = {high, high, high, high};
    int ids[4] = {0, 0, 0, 0};
#pragma unroll
    for (int c = 1; c < K; c++) {
      float v = raw[(4 + c) * N + i];
      if (v > m[c % 4]) {
        m[c % 4] = v;
        ids[c % 4] = c;
      }
    }
#pragma unroll
    for (int k = 0; k < 4; k++) {
      if (m[k] > high || (m[k] == high && ids[k] < label)) {
        high = m[k];
        label = ids[k];
      }
    }
    if (high < 0.15f)
      return;
  } else {
    for (int c = 1; c < active; c++) {
      float score = raw[(4 + c) * N + i];
      if (score > high) {
        high = score;
        label = c;
      }
    }
    if (high < (batched ? threshold : 0.15f))
      return;
  }
  rows[atomicAdd(count, 1)] = {
      float(i),
      float(label),
      high,
      {raw[i], raw[N + i], raw[2 * N + i], raw[3 * N + i]}};
}

void order_rows(Row *rows, int count) {
  std::sort(rows, rows + count, [](const Row &left, const Row &right) {
    return left.index < right.index;
  });
}

struct CpuScan {
  float *host = nullptr, best[N];
  int labels[N];
  std::unique_ptr<float[]> copy;
  ~CpuScan() {
    if (host)
      cudaFreeHost(host);
  }
  int run(const float *x, bool contiguous, Row *ordinary) {
    if (contiguous) {
      std::copy_n(x + 4 * N, N, best);
      std::fill_n(labels, N, 0);
      for (int c = 1; c < K; c++) {
        auto row = x + (4 + c) * N;
        for (int i = 0; i < N; i++) {
          bool take = row[i] > best[i];
          labels[i] = take ? c : labels[i];
          best[i] = take ? row[i] : best[i];
        }
      }
    }
    int n = 0;
    for (int i = 0; i < N; i++) {
      float score = contiguous ? best[i] : x[4 * N + i];
      int label = contiguous ? labels[i] : 0;
      if (!contiguous) {
        for (int c = 1; c < K; c++) {
          float v = x[(4 + c) * N + i];
          if (v > score) {
            score = v;
            label = c;
          }
        }
      }
      if (score >= 0.15f)
        ordinary[n++] = {float(i),
                         float(label),
                         score,
                         {x[i], x[N + i], x[2 * N + i], x[3 * N + i]}};
    }
    return n;
  }
};

struct Workspace {
  std::unique_ptr<CpuScan> cpu;
  std::unique_ptr<Row[]> ordinary;
  Row *device = nullptr, *pinned = nullptr, *mapped = nullptr;
  int *size = nullptr;
  Row *batch_host = nullptr, *batch_mapped = nullptr;
  int *batch_counts = nullptr;
  ~Workspace() {
    if (batch_host)
      cudaFreeHost(batch_host);
    if (batch_counts)
      cudaFree(batch_counts);
    if (pinned)
      cudaFreeHost(pinned);
    if (device)
      cudaFree(device);
    if (size)
      cudaFree(size);
  }
};

struct Temporary {
  Row *rows = nullptr;
  int *size = nullptr;
  ~Temporary() {
    if (rows)
      cudaFree(rows);
    if (size)
      cudaFree(size);
  }
};
} // namespace

#define CHECK(call)                                                            \
  do {                                                                         \
    cudaError_t err = (call);                                                  \
    if (err != cudaSuccess)                                                    \
      return int(err);                                                         \
  } while (0)
extern "C" int active_classes() { return K; }
extern "C" int create_filter(void **out) {
  auto w = new (std::nothrow) Workspace;
  if (!w)
    return int(cudaErrorMemoryAllocation);
  *out = w;
  return 0;
}
extern "C" void destroy_filter(void *ptr) {
  delete static_cast<Workspace *>(ptr);
}

// Returns a borrowed [count,7] CPU array valid until the next call or
// destruction.
static int run(void *ptr, const float *raw, int mode, int *count, Row **out,
               int active) {
  auto w = static_cast<Workspace *>(ptr);
  // The four coordinate rows and first K score rows form one contiguous
  // prefix. Reuse the same pinned allocation and CPU scan as full readback.
  const bool selected = mode == 11;
  if (selected)
    mode = 2;
  if (!w || !raw || !count || !out || mode < 0 || mode > 10)
    return int(cudaErrorInvalidValue);
  // Keep allocations stable once a mode is used. Mapped-only callers never
  // need the full host tensor, CPU scratch space or device candidate buffer.
  if (mode < 5 && !w->ordinary) {
    w->ordinary.reset(new (std::nothrow) Row[N]);
    if (!w->ordinary)
      return int(cudaErrorMemoryAllocation);
  }
  if (mode < 3) {
    if (!w->cpu) {
      w->cpu.reset(new (std::nothrow) CpuScan);
      if (!w->cpu)
        return int(cudaErrorMemoryAllocation);
    }
    auto &cpu = *w->cpu;
    if (!cpu.host)
      CHECK(cudaMallocHost(&cpu.host, bytes));
    constexpr size_t prefix = (4 + K) * N * sizeof(float);
    CHECK(cudaMemcpy(cpu.host, raw, selected ? prefix : bytes,
                     cudaMemcpyDeviceToHost));
    if (mode == 0) {
      if (!cpu.copy)
        cpu.copy.reset(new (std::nothrow) float[84 * N]);
      if (!cpu.copy)
        return int(cudaErrorMemoryAllocation);
      std::memcpy(cpu.copy.get(), cpu.host, bytes);
    }
    *out = w->ordinary.get();
    *count = cpu.run(mode == 0 ? cpu.copy.get() : cpu.host, mode == 2, *out);
    return 0;
  }
  Temporary temp;
  const bool mapped = (mode == 6 || mode == 8 || mode >= 9);
  if (mode >= 5 && !w->pinned)
    CHECK(cudaHostAlloc(&w->pinned, N * sizeof(Row), cudaHostAllocMapped));
  if (mapped && !w->mapped)
    CHECK(cudaHostGetDevicePointer(&w->mapped, w->pinned, 0));
  if (mode != 3 && !mapped && !w->device)
    CHECK(cudaMalloc(&w->device, N * sizeof(Row)));
  if (mode != 3 && !w->size)
    CHECK(cudaMalloc(&w->size, sizeof(int)));
  auto dest = mapped ? w->mapped : w->device;
  auto size = w->size;
  if (mode == 3) {
    CHECK(cudaMalloc(&temp.rows, N * sizeof(Row)));
    CHECK(cudaMalloc(&temp.size, sizeof(int)));
    dest = temp.rows;
    size = temp.size;
  }
  CHECK(cudaMemset(size, 0, sizeof(int)));
  if (mode == 10)
    scan<false, true><<<(N + 127) / 128, 128>>>(raw, dest, size);
  else if (mode == 9)
    scan<false, true><<<(N + 255) / 256, 256>>>(raw, dest, size);
  else if (mode >= 7)
    scan<true><<<(N + 255) / 256, 256>>>(raw, dest, size);
  else
    scan<false><<<(N + 255) / 256, 256>>>(raw, dest, size, active);
  CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(count, size, sizeof(int), cudaMemcpyDeviceToHost));
  if (*count < 0 || *count > N)
    return int(cudaErrorInvalidValue);
  auto rows = mode >= 5 ? w->pinned : w->ordinary.get();
  if (!mapped && *count)
    CHECK(cudaMemcpy(rows, dest, *count * sizeof(Row), cudaMemcpyDeviceToHost));
  order_rows(rows, *count);
  *out = rows;
  return 0;
}

extern "C" int run_filter(void *ptr, const float *raw, int mode, int *count,
                          Row **out) {
  return run(ptr, raw, mode, count, out, K);
}
extern "C" int run_open(void *ptr, const float *raw, int active, int *count,
                        Row **out) {
  if (active < 1 || active > 80)
    return int(cudaErrorInvalidValue);
  return run(ptr, raw, 6, count, out, active);
}

extern "C" int run_batch(void *ptr, const float *raw, int batch, int capacity,
                         int active, float threshold, int *counts, Row **out) {
  auto workspace = static_cast<Workspace *>(ptr);
  if (!workspace || !raw || !counts || !out || batch < 1 || batch > max_batch ||
      active < 1 || active > capacity || capacity > 80 ||
      !(threshold >= 0 && threshold <= 1))
    return int(cudaErrorInvalidValue);
  if (!workspace->batch_host)
    CHECK(cudaHostAlloc(&workspace->batch_host, max_batch * N * sizeof(Row),
                        cudaHostAllocMapped));
  if (!workspace->batch_mapped)
    CHECK(cudaHostGetDevicePointer(&workspace->batch_mapped,
                                   workspace->batch_host, 0));
  if (!workspace->batch_counts)
    CHECK(cudaMalloc(&workspace->batch_counts, max_batch * sizeof(int)));
  CHECK(cudaMemset(workspace->batch_counts, 0, batch * sizeof(int)));
  dim3 grid((N + 255) / 256, batch);
  scan<false, false, true><<<grid, 256>>>(raw, workspace->batch_mapped,
                                          workspace->batch_counts, active,
                                          (4 + capacity) * N, threshold);
  CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(counts, workspace->batch_counts, batch * sizeof(int),
                   cudaMemcpyDeviceToHost));
  for (int image = 0; image < batch; ++image) {
    if (counts[image] < 0 || counts[image] > N)
      return int(cudaErrorInvalidValue);
    order_rows(workspace->batch_host + image * N, counts[image]);
  }
  *out = workspace->batch_host;
  return 0;
}
