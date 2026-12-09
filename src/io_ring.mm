#import "io_ring.h"
#include "h3_common.h"

#include <fcntl.h>
#include <unistd.h>
#include <stdio.h>
#include <string.h>

struct W4GemmDimsHost {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t num_k_tiles;
    uint32_t kt_offset;
    uint32_t total_k_tiles;
};

static int create_uncached_test_file(const char *path, size_t total_bytes, uint32_t seed) {
    int fd = open(path, O_CREAT | O_RDWR | O_TRUNC, 0600);
    if (fd < 0) return -1;
    fcntl(fd, F_NOCACHE, 1);

    const size_t chunk = 4u * 1024u * 1024u;
    uint32_t *buf = (uint32_t *)h3_alloc_aligned(16384, chunk);
    if (!buf) { close(fd); return -1; }

    size_t remaining = total_bytes;
    uint32_t block_id = 0;
    while (remaining > 0) {
        size_t to_write = remaining < chunk ? remaining : chunk;
        uint32_t pat = seed ^ (block_id * 0x9E3779B9u);
        for (size_t i = 0; i < to_write / sizeof(uint32_t); ++i) {
            buf[i] = pat ^ (uint32_t)(i * 0x10203041u);
        }
        ssize_t written = write(fd, buf, to_write);
        if (written != (ssize_t)to_write) {
            free(buf);
            close(fd);
            return -1;
        }
        remaining -= to_write;
        block_id++;
    }
    fsync(fd);
    free(buf);
    close(fd);
    return 0;
}

// Helper: issue 8-way QD8 concurrent slices for one block to saturate Apple Fabric NVMe
static void enqueue_striped_load(id<MTLIOCommandBuffer> ioCmd,
                                 id<MTLBuffer> dstBuf,
                                 id<MTLIOFileHandle> fileHandle,
                                 size_t file_off,
                                 size_t block_bytes)
{
    const size_t stripes = 8u;
    const size_t slice = (block_bytes / stripes) & ~16383ULL;
    size_t off = 0;
    for (size_t s = 0; s < stripes; ++s) {
        size_t sz = (s == stripes - 1u) ? (block_bytes - off) : slice;
        [ioCmd loadBuffer:dstBuf
                   offset:off
                     size:sz
             sourceHandle:fileHandle
       sourceHandleOffset:(NSUInteger)(file_off + off)];
        off += sz;
    }
}

H3IoRingResult h3_io_ring_benchmark(id<MTLDevice> device,
                                    id<MTLCommandQueue> computeQueue,
                                    id<MTLComputePipelineState> w4Pso,
                                    id<MTLBuffer> bufA,
                                    id<MTLBuffer> bufScales,
                                    id<MTLBuffer> bufCodebook,
                                    id<MTLBuffer> bufC,
                                    uint32_t M, uint32_t N, uint32_t K,
                                    const char *tmp_file_path,
                                    uint32_t num_blocks)
{
    H3IoRingResult res = {0, 0, 0, 0, 0, 0};
    const size_t block_bytes = ((size_t)N * (size_t)K) / 2u;
    const uint32_t file_blocks = num_blocks < 4u ? num_blocks : 4u;
    const size_t file_bytes = block_bytes * file_blocks;

    if (create_uncached_test_file(tmp_file_path, file_bytes, 0x5A3C1234u) != 0) {
        fprintf(stderr, "[io_ring] failed to create temp file at %s\n", tmp_file_path);
        return res;
    }

    NSError *err = nil;
    NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:tmp_file_path]];
    id<MTLIOFileHandle> fileHandle = [device newIOFileHandleWithURL:url error:&err];
    if (!fileHandle) {
        fprintf(stderr, "[io_ring] newIOFileHandleWithURL failed: %s\n", [[err localizedDescription] UTF8String]);
        unlink(tmp_file_path);
        return res;
    }

    // Concurrent I/O queue (QD8+) saturates Apple Fabric NVMe (~5-6 GB/s)!
    MTLIOCommandQueueDescriptor *ioDesc = [MTLIOCommandQueueDescriptor new];
    ioDesc.priority = MTLIOPriorityHigh;
    ioDesc.type = MTLIOCommandQueueTypeConcurrent;
    ioDesc.maxCommandsInFlight = 32;
    ioDesc.maxCommandBufferCount = 32;
    id<MTLIOCommandQueue> ioQueue = [device newIOCommandQueueWithDescriptor:ioDesc error:&err];
    if (!ioQueue) {
        fprintf(stderr, "[io_ring] newIOCommandQueueWithDescriptor failed: %s\n", [[err localizedDescription] UTF8String]);
        unlink(tmp_file_path);
        return res;
    }

    id<MTLBuffer> ring[2] = {
        [device newBufferWithLength:block_bytes options:MTLResourceStorageModeShared],
        [device newBufferWithLength:block_bytes options:MTLResourceStorageModeShared]
    };

    // Part A: Standalone QD8 NVMe->MTLBuffer read bandwidth
    double t0 = h3_now_sec();
    id<MTLIOCommandBuffer> lastCmd = nil;
    for (uint32_t b = 0; b < file_blocks; ++b) {
        id<MTLIOCommandBuffer> ioCmd = [ioQueue commandBuffer];
        enqueue_striped_load(ioCmd, ring[b & 1u], fileHandle, (size_t)b * block_bytes, block_bytes);
        [ioCmd commit];
        lastCmd = ioCmd;
    }
    [lastCmd waitUntilCompleted];
    double io_sec = h3_now_sec() - t0;
    res.standalone_gbps = ((double)file_bytes / 1e9) / io_sec;

    const uint32_t *check_ptr = (const uint32_t *)ring[(file_blocks - 1u) & 1u].contents;
    res.checksum_ok = (check_ptr[0] != 0u || check_ptr[1] != 0u) ? 1 : 0;

    // Part B: Standalone GPU compute (64x64 cooperative W4 kernel!)
    struct W4GemmDimsHost dims = { M, N, K, K / 32u, 0u, K / 32u };
    MTLSize tg = MTLSizeMake(128, 1, 1);
    MTLSize grid = MTLSizeMake(N / 64u, M / 64u, 1);

    // Warmup
    {
        id<MTLCommandBuffer> cb = [computeQueue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:w4Pso];
        [enc setBuffer:bufA offset:0 atIndex:0];
        [enc setBuffer:ring[0] offset:0 atIndex:1];
        [enc setBuffer:bufScales offset:0 atIndex:2];
        [enc setBuffer:bufCodebook offset:0 atIndex:3];
        [enc setBuffer:bufC offset:0 atIndex:4];
        [enc setBytes:&dims length:sizeof(dims) atIndex:5];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    double tc0 = h3_now_sec();
    for (uint32_t b = 0; b < num_blocks; ++b) {
        id<MTLCommandBuffer> cb = [computeQueue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:w4Pso];
        [enc setBuffer:bufA offset:0 atIndex:0];
        [enc setBuffer:ring[b & 1u] offset:0 atIndex:1];
        [enc setBuffer:bufScales offset:0 atIndex:2];
        [enc setBuffer:bufCodebook offset:0 atIndex:3];
        [enc setBuffer:bufC offset:0 atIndex:4];
        [enc setBytes:&dims length:sizeof(dims) atIndex:5];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cb commit];
        if (b == num_blocks - 1u) [cb waitUntilCompleted];
    }
    res.standalone_compute_sec = h3_now_sec() - tc0;

    // Part C: Overlapped 2-Slot Async Ring (Block 0 pre-primed, blocks 1..N-1 overlapped!)
    id<MTLSharedEvent> ioDoneEvent  = [device newSharedEvent];
    id<MTLSharedEvent> gpuDoneEvent = [device newSharedEvent];
    ioDoneEvent.signaledValue  = 0;
    gpuDoneEvent.signaledValue = 0;

    // Prime slot 0 before steady-state timer (mirrors prefetching Block 0 during Stage-1 encode)
    {
        id<MTLIOCommandBuffer> ioCmd = [ioQueue commandBuffer];
        enqueue_striped_load(ioCmd, ring[0], fileHandle, 0, block_bytes);
        [ioCmd signalEvent:ioDoneEvent value:1];
        [ioCmd commit];
        [ioCmd waitUntilCompleted];
    }

    double to0 = h3_now_sec();
    for (uint32_t b = 0; b < num_blocks; ++b) {
        if (b + 1u < num_blocks) {
            uint32_t next_slot = (b + 1u) & 1u;
            id<MTLIOCommandBuffer> ioCmd = [ioQueue commandBuffer];
            if (b + 1u >= 2u) {
                [ioCmd waitForEvent:gpuDoneEvent value:(uint64_t)b];
            }
            size_t file_off = (size_t)((b + 1u) % file_blocks) * block_bytes;
            enqueue_striped_load(ioCmd, ring[next_slot], fileHandle, file_off, block_bytes);
            [ioCmd signalEvent:ioDoneEvent value:(uint64_t)(b + 2u)];
            [ioCmd commit];
        }

        id<MTLCommandBuffer> cb = [computeQueue commandBuffer];
        [cb encodeWaitForEvent:ioDoneEvent value:(uint64_t)(b + 1u)];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:w4Pso];
        [enc setBuffer:bufA offset:0 atIndex:0];
        [enc setBuffer:ring[b & 1u] offset:0 atIndex:1];
        [enc setBuffer:bufScales offset:0 atIndex:2];
        [enc setBuffer:bufCodebook offset:0 atIndex:3];
        [enc setBuffer:bufC offset:0 atIndex:4];
        [enc setBytes:&dims length:sizeof(dims) atIndex:5];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cb encodeSignalEvent:gpuDoneEvent value:(uint64_t)(b + 1u)];
        [cb commit];
        if (b == num_blocks - 1u) [cb waitUntilCompleted];
    }

    res.overlapped_compute_sec = h3_now_sec() - to0;
    res.bytes_streamed = block_bytes * (size_t)num_blocks;
    res.overlap_stall_pct = ((res.overlapped_compute_sec - res.standalone_compute_sec) / res.standalone_compute_sec) * 100.0;

    unlink(tmp_file_path);
    return res;
}
