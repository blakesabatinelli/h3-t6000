#pragma once

#include <stdint.h>
#include <stddef.h>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

typedef struct {
    double standalone_gbps;
    double overlapped_compute_sec;
    double standalone_compute_sec;
    double overlap_stall_pct;
    size_t bytes_streamed;
    int    checksum_ok;
} H3IoRingResult;

#ifdef __OBJC__
// Runs a real MTLIOCommandQueue + F_NOCACHE + MTLSharedEvent 2-slot async ring
// test streaming `num_blocks` x `block_bytes` from a temporary file while the
// GPU simultaneously executes compute_fn on the alternate ring slot!
H3IoRingResult h3_io_ring_benchmark(id<MTLDevice> device,
                                    id<MTLCommandQueue> computeQueue,
                                    id<MTLComputePipelineState> w4Pso,
                                    id<MTLBuffer> bufA,
                                    id<MTLBuffer> bufScales,
                                    id<MTLBuffer> bufCodebook,
                                    id<MTLBuffer> bufC,
                                    uint32_t M, uint32_t N, uint32_t K,
                                    const char *tmp_file_path,
                                    uint32_t num_blocks);
#endif
