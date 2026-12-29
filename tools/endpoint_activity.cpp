// CUDA 12.1 CUPTI activity capture for the diagnostic pass only.
#include <cupti.h>
#include <cstdio>
#include <cstdlib>
#include <ctime>

namespace {
FILE *logfile;
constexpr CUpti_ActivityKind kinds[] = {
    CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, CUPTI_ACTIVITY_KIND_MEMCPY,
    CUPTI_ACTIVITY_KIND_MEMSET, CUPTI_ACTIVITY_KIND_DRIVER,
    CUPTI_ACTIVITY_KIND_RUNTIME};

void check(CUptiResult result) {
    if (result != CUPTI_SUCCESS) {
        const char *reason = "unknown";
        cuptiGetResultString(result, &reason);
        std::fprintf(stderr, "CUPTI failure %d %s\n", result, reason);
        std::abort();
    }
}

uint64_t CUPTIAPI monotonic() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000000000ULL + ts.tv_nsec;
}

void CUPTIAPI request(uint8_t **buffer, size_t *size, size_t *records) {
    *size = 4 << 20;
    *buffer = static_cast<uint8_t *>(std::malloc(*size));
    if (!*buffer)
        std::abort();
    *records = 0;
}

template <class Activity>
void device(const Activity &a, const char *kind, const char *name, uint64_t bytes) {
    std::fprintf(logfile, "%s\t%lu\t%lu\t%u\t%u\t%u\t%lu\t%s\n",
                 kind, a.start, a.end, a.correlationId, a.contextId,
                 a.streamId, bytes, name);
}

void CUPTIAPI complete(CUcontext ctx, uint32_t stream, uint8_t *buf,
                       size_t, size_t valid) {
    CUpti_Activity *record = nullptr;
    while (valid) {
        auto status = cuptiActivityGetNextRecord(buf, valid, &record);
        if (status == CUPTI_ERROR_MAX_LIMIT_REACHED)
            break;
        check(status);
        switch (record->kind) {
        case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: {
            auto &k = *reinterpret_cast<CUpti_ActivityKernel9 *>(record);
            device(k, "kernel", k.name, 0);
            break;
        }
        case CUPTI_ACTIVITY_KIND_MEMCPY: {
            auto &m = *reinterpret_cast<CUpti_ActivityMemcpy5 *>(record);
            device(m, "copy", m.copyKind == CUPTI_ACTIVITY_MEMCPY_KIND_DTOH
                                   ? "D2H" : "other", m.bytes);
            break;
        }
        case CUPTI_ACTIVITY_KIND_MEMSET: {
            auto &m = *reinterpret_cast<CUpti_ActivityMemset4 *>(record);
            device(m, "set", "memset", m.bytes);
            break;
        }
        case CUPTI_ACTIVITY_KIND_DRIVER:
        case CUPTI_ACTIVITY_KIND_RUNTIME: {
            auto &a = *reinterpret_cast<CUpti_ActivityAPI *>(record);
            bool driver = a.kind == CUPTI_ACTIVITY_KIND_DRIVER;
            const char *name = nullptr;
            check(cuptiGetCallbackName(driver ? CUPTI_CB_DOMAIN_DRIVER_API
                                              : CUPTI_CB_DOMAIN_RUNTIME_API,
                                       a.cbid, &name));
            std::fprintf(logfile, "%s\t%lu\t%lu\t%u\t%u\t%u\t%u\t%s\n",
                         driver ? "driver" : "runtime", a.start, a.end,
                         a.correlationId, a.processId, a.threadId, a.returnValue, name);
            break;
        }
        default:
            break;
        }
    }
    size_t dropped = 0;
    check(cuptiActivityGetNumDroppedRecords(ctx, stream, &dropped));
    if (dropped || std::ferror(logfile))
        std::abort();
    std::free(buf);
}
} // namespace

extern "C" void start_trace(const char *path) {
    logfile = std::fopen(path, "wx");
    if (!logfile)
        std::abort();
    check(cuptiActivityRegisterTimestampCallback(monotonic));
    check(cuptiSetThreadIdType(CUPTI_ACTIVITY_THREAD_ID_TYPE_SYSTEM));
    check(cuptiActivityRegisterCallbacks(request, complete));
    for (auto kind : kinds)
        check(cuptiActivityEnable(kind));
}

extern "C" void finish_trace() {
    for (auto kind : kinds)
        check(cuptiActivityDisable(kind));
    check(cuptiActivityFlushAll(0));
    if (std::fflush(logfile) || std::ferror(logfile))
        std::abort();
}
