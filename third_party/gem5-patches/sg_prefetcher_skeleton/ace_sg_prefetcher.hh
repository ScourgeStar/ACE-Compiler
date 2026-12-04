#ifndef __MEM_CACHE_PREFETCH_ACE_SG_PREFETCHER_HH__
#define __MEM_CACHE_PREFETCH_ACE_SG_PREFETCHER_HH__

/*
 * Skeleton for Milestone M3: Descriptor-Driven Scatter-Gather Cache Prefetcher
 * Target path in gem5 (`ace-v1-o3` branch):
 *   src/mem/cache/prefetch/ace_sg_prefetcher.hh
 *   src/mem/cache/prefetch/ace_sg_prefetcher.cc
 *
 * Co-designed with `include/ace/Runtime/ace_sg_prefetch_abi.h`.
 */

#include <array>
#include <cstdint>
#include <vector>

#include "mem/cache/prefetch/queued.hh"
#include "params/AceSGPrefetcher.hh"

namespace gem5::prefetch {

class AceSGPrefetcher : public Queued
{
  protected:
    struct StreamState
    {
        bool active = false;
        Addr dataBaseVA = 0;
        Addr indexBaseVA = 0;
        uint32_t numIndices = 0;
        uint32_t elemStrideBytes = 64;
        uint32_t cursor = 0;
        uint16_t leadDistance = 16;
        uint8_t indexBytes = 2;
        uint8_t l1dMshrWatermark = 10;
        uint16_t targetHint = 0;
    };

    static constexpr size_t MaxStreams = 4;
    std::array<StreamState, MaxStreams> streams;
    const unsigned defaultMshrWatermark;

  public:
    explicit AceSGPrefetcher(const AceSGPrefetcherParams &p);
    ~AceSGPrefetcher() override = default;

    void calculatePrefetch(const PrefetchInfo &pfi,
                           std::vector<AddrPriority> &addresses,
                           const CacheAccessor &cache) override;
};

} // namespace gem5::prefetch

#endif // __MEM_CACHE_PREFETCH_ACE_SG_PREFETCHER_HH__
