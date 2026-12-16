// TensorRT 8.6, CUDA 12. One execution context per caller.
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <NvOnnxParser.h>
#include <cstdio>
#include <cuda_runtime_api.h>
#include <fstream>
#include <memory>
#include <vector>

using namespace nvinfer1;
namespace {
class Log : public ILogger {
public:
  void log(Severity level, const char *msg) noexcept override {
    if (level <= Severity::kWARNING)
      std::fprintf(stderr, "%s\n", msg);
  }
} logger;
struct Runner {
  std::unique_ptr<IRuntime> runtime;
  std::unique_ptr<ICudaEngine> engine;
  std::unique_ptr<IExecutionContext> context;
  cudaStream_t stream{};
  ~Runner() {
    if (stream)
      cudaStreamDestroy(stream);
  }
};
bool compatible(ICudaEngine &engine, const char *name, Dims expected,
                TensorIOMode mode) {
  auto d = engine.getTensorShape(name);
  if (engine.getTensorIOMode(name) != mode || d.nbDims != expected.nbDims ||
      engine.getTensorDataType(name) != DataType::kFLOAT ||
      engine.getTensorFormat(name) != TensorFormat::kLINEAR)
    return false;
  for (int i = 0; i < d.nbDims; i++)
    if (d.d[i] != expected.d[i])
      return false;
  return true;
}
} // namespace

extern "C" int build_engine(const char *input, const char *output) {
  initLibNvInferPlugins(&logger, "");
  std::unique_ptr<IBuilder> builder(createInferBuilder(logger));
  if (!builder || !builder->platformHasFastFp16())
    return 1;
  std::unique_ptr<INetworkDefinition> net(builder->createNetworkV2(
      1U << int(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH)));
  if (!net)
    return 2;
  std::unique_ptr<nvonnxparser::IParser> parser(
      nvonnxparser::createParser(*net, logger));
  if (!parser ||
      !parser->parseFromFile(input, int(ILogger::Severity::kWARNING)))
    return 3;
  std::unique_ptr<IBuilderConfig> config(builder->createBuilderConfig());
  if (!config)
    return 4;
  config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, 1ULL << 30);
  config->setFlag(BuilderFlag::kFP16);
  config->setBuilderOptimizationLevel(3);
  std::unique_ptr<IHostMemory> plan(
      builder->buildSerializedNetwork(*net, *config));
  if (!plan)
    return 5;
  std::ofstream out(output, std::ios::binary);
  out.write(static_cast<const char *>(plan->data()), plan->size());
  out.close();
  return out ? 0 : 6;
}

extern "C" void *open_engine(const char *path, void *image, void *raw) {
  initLibNvInferPlugins(&logger, "");
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  auto length = file.tellg();
  if (length <= 0)
    return nullptr;
  std::vector<char> data(static_cast<size_t>(length));
  file.seekg(0);
  if (!file.read(data.data(), length))
    return nullptr;
  auto r = std::make_unique<Runner>();
  r->runtime.reset(createInferRuntime(logger));
  if (!r->runtime)
    return nullptr;
  r->engine.reset(r->runtime->deserializeCudaEngine(data.data(), data.size()));
  if (!r->engine || r->engine->getNbIOTensors() != 2 ||
      !compatible(*r->engine, "images", Dims4(1, 3, 1280, 1280),
                  TensorIOMode::kINPUT) ||
      !compatible(*r->engine, "output0", Dims3(1, 84, 33600),
                  TensorIOMode::kOUTPUT))
    return nullptr;
  r->context.reset(r->engine->createExecutionContext());
  if (!r->context || !r->context->setTensorAddress("images", image) ||
      !r->context->setTensorAddress("output0", raw) ||
      cudaStreamCreateWithFlags(&r->stream, cudaStreamNonBlocking) !=
          cudaSuccess)
    return nullptr;
  return r.release();
}
extern "C" int infer(void *handle) {
  auto r = static_cast<Runner *>(handle);
  if (!r || !r->context->enqueueV3(r->stream))
    return -1;
  return int(cudaStreamSynchronize(r->stream));
}
extern "C" void close_engine(void *handle) {
  delete static_cast<Runner *>(handle);
}
