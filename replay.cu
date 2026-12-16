#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
void check(cudaError_t status) {
  if (status != cudaSuccess)
    throw runtime_error(cudaGetErrorString(status));
}
#ifndef ACTIVE_CLASSES
#define ACTIVE_CLASSES 80
#endif
static_assert(ACTIVE_CLASSES >= 1 && ACTIVE_CLASSES <= 80);
constexpr int N = 33600, K = ACTIVE_CLASSES, elements = 84 * N,
              bytes = elements * sizeof(float);
constexpr float cutoff = 0.15f;
struct Detection {
  int anchor, label;
  float score, box[4];
};
static_assert(sizeof(Detection) == 28, "unexpected padding");

__global__ void select_candidates(const float *data, Detection *result,
                                  int *size) {
  int a = blockIdx.x * blockDim.x + threadIdx.x;
  if (a >= N)
    return;
  int id = 0;
  float best = data[4 * N + a];
  for (int k = 1; k < K; ++k) {
    float value = data[(4 + k) * N + a];
    if (value > best) {
      id = k;
      best = value;
    }
  }
  if (best >= cutoff) {
    Detection d = {
        a, id, best, {data[a], data[N + a], data[2 * N + a], data[3 * N + a]}};
    result[atomicAdd(size, 1)] = d;
  }
}

struct Replay {
  float *input, *host;
  int *size;
  Detection *device;
  vector<Detection> cpu = vector<Detection>(N), gpu = vector<Detection>(N);
  vector<float> best = vector<float>(N);
  vector<int> label = vector<int>(N);
  Replay() {
    check(cudaMalloc(&input, bytes));
    check(cudaMallocHost(&host, bytes));
    check(cudaMalloc(&size, sizeof(int)));
    check(cudaMalloc(&device, N * sizeof(Detection)));
  }
  ~Replay() {
    cudaFree(input);
    cudaFreeHost(host);
    cudaFree(size);
    cudaFree(device);
  }
  double copy_us;
  int scan_cpu() {
    auto t = chrono::steady_clock::now();
    check(cudaMemcpy(host, input, bytes, cudaMemcpyDeviceToHost));
    copy_us = chrono::duration<double, micro>(chrono::steady_clock::now() - t)
                  .count();
    copy_n(host + 4 * N, N, best.begin());
    fill(label.begin(), label.end(), 0);
    for (int k = 1; k < K; k++) {
      auto row = host + (4 + k) * N;
      for (int i = 0; i < N; i++) {
        bool update = row[i] > best[i];
        label[i] = update ? k : label[i];
        best[i] = update ? row[i] : best[i];
      }
    }
    int n = 0;
    for (int i = 0; i < N; i++)
      if (best[i] >= cutoff) {
        cpu[n++] = {i,
                    label[i],
                    best[i],
                    {host[i], host[i + N], host[i + 2 * N], host[i + 3 * N]}};
      }
    return n;
  }
  int scan_gpu() {
    check(cudaMemset(size, 0, sizeof(int)));
    select_candidates<<<(N + 255) / 256, 256>>>(input, device, size);
    check(cudaGetLastError());
    int n;
    check(cudaMemcpy(&n, size, sizeof(int), cudaMemcpyDeviceToHost));
    if (n < 0 || n > N)
      throw runtime_error("bad count");
    if (n)
      check(cudaMemcpy(gpu.data(), device, n * sizeof(Detection),
                       cudaMemcpyDeviceToHost));
    sort(gpu.begin(), gpu.begin() + n,
         [](const Detection &a, const Detection &b) {
           return a.anchor < b.anchor;
         });
    return n;
  }
  void run(string name, vector<float> &data, int round, int order,
           int expected = -1) {
    check(cudaMemcpy(input, data.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaDeviceSynchronize());
    using clock_type = chrono::steady_clock;
    int n[2];
    double us[2];
    for (int j : {order, 1 - order}) {
      auto start = clock_type::now();
      n[j] = j ? scan_gpu() : scan_cpu();
      us[j] =
          chrono::duration<double, micro>(clock_type::now() - start).count();
    }
    if (n[0] != n[1] || (expected >= 0 && n[0] != expected) ||
        memcmp(cpu.data(), gpu.data(), n[0] * sizeof(Detection)))
      throw runtime_error("mismatch: " + name);
    if (round >= 0)
      printf("%s,%d,%s,%d,%.3f,%.3f,%.3f\n", name.c_str(), round,
             order ? "BA" : "AB", n[0], us[0], us[1], copy_us);
  }
};
int main(int argc, char **argv) {
  Replay r;
  vector<float> x(elements);
  r.run("empty", x, -1, 0, 0);
  x[4 * N] = nextafterf(cutoff, 0);
  x[4 * N + 1] = x[(3 + K) * N + 1] = cutoff;
  x[(3 + K) * N + N - 1] = nextafterf(cutoff, 1);
  if (K < 80) x[(4 + K) * N] = 1;
  r.run("boundary", x, -1, 1, 2);
  if (r.cpu[0].anchor != 1 || r.cpu[0].label != 0 || r.cpu[1].anchor != N - 1 ||
      r.cpu[1].label != K - 1)
    throw runtime_error("boundary");
  printf("sample,round,order,candidates,cpu_us,gpu_us,copy_us\n");
  vector<vector<float>> data;
  vector<string> names;
  vector<int> counts;
  if (argc == 1) {
    for (int count : {0, 32, 128, 512, 2048, 8192, 16800, N}) {
      fill(x.begin(), x.end(), 0);
      for (int i = 0; i < count; i++)
        x[(4 + i % K) * N + (i * 997) % N] = 0.5f;
      data.push_back(x);
      names.push_back("synthetic-" + to_string(count));
      counts.push_back(count);
    }
  } else
    for (int i = 1; i < argc; i++) {
      ifstream in(argv[i], ios::binary);
      if (!in.read(reinterpret_cast<char *>(x.data()), bytes) ||
          in.peek() != EOF ||
          !all_of(x.begin(), x.end(), [](float v) { return isfinite(v); }))
        throw runtime_error("invalid tensor");
      data.push_back(x);
      string path(argv[i]);
      names.push_back(path.substr(path.find_last_of('/') + 1));
      counts.push_back(-1);
    }
  for (int i = 0; i < 32; i++)
    r.run("warmup", data[i % data.size()], -1, i % 2);
  for (int round = 0; round < 10; round++)
    for (size_t i = 0; i < data.size(); i++)
      r.run(names[i], data[i], round, (round + i) % 2, counts[i]);
}
