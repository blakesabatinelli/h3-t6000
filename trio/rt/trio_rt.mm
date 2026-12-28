// trio_rt.mm - runs a Trio plan on the three engines of an Apple chip: the GPU, the CPU's matrix unit and the Neural Engine.
//
// The compiler hands over a list of items and what each one waits for. An item is one step for one block of rows: a matrix product,
// the queries of an attention head, a row program. Nobody gets a fixed share. Every engine takes the next bite it is best at as soon
// as it is free, so there is no moment where all three wait for the slowest one:
//   Neural Engine   products only, a whole block of rows at a time, prepared by the GPU while it still works on the one before
//   CPU             attention first (it stays in its own cache), otherwise rows of a product nobody has started
//   GPU             products while there are enough of them for the Neural Engine too, otherwise attention; it also feeds the Neural
//                   Engine and runs the row programs
// Called from trio.py; the C functions are at the end of this file.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>

#include "h3_common.h"
#include "amx_worker.h"
#include "ane_worker.h"
#include "trio_cpu.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <vector>
#include <math.h>
#include <pthread.h>
#include <setjmp.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <unistd.h>

enum { GPU = 0, CPU = 1, ANE = 2 };
enum { MUL = 0, LOOK = 1, MAP = 2, FEED = 3 };
static const uint32_t QUARTERS = 4;                                      // the queries of an attention item can be cut into this many pieces

static size_t up_to(size_t x, size_t a) { return (x + a - 1) / a * a; }

// Does this chip have the matrix unit's instructions (AMX)? M1 to M5 do, the M6 is said not to, and there is nobody to ask. So one is tried: if the chip does not know
// it, the system sends a signal. Then the GPU and the Neural Engine do everything. TRIO_AMX=0: as if there was none
static sigjmp_buf not_known;
static bool matrix_unit()
{
    static const bool there = [] {
        const char *e = getenv("TRIO_AMX");
        if (e && *e == '0') return false;
#ifdef __aarch64__
        struct sigaction mine = {}, before = {};
        mine.sa_handler = [](int) { siglongjmp(not_known, 1); };
        sigemptyset(&mine.sa_mask);
        if (sigaction(SIGILL, &mine, &before)) return true;
        volatile bool ok = false;
        if (!sigsetjmp(not_known, 1)) {
            __asm__ volatile("nop\nnop\nnop\n.word 0x00201220" : : : "memory");      // on
            __asm__ volatile("nop\nnop\nnop\n.word 0x00201221" : : : "memory");      // off
            ok = true;
        }
        sigaction(SIGILL, &before, nullptr);
        return (bool)ok;
#else
        return true;
#endif
    }();
    return there;
}

struct Span { id<MTLBuffer> b; size_t at = 0; };
struct Buf {                                                             // rows of numbers, one after the other
    Span s; void *p = nullptr;
    uint32_t rows = 0, cols = 0, bytes = 2;
    __fp16 *packed = nullptr; std::vector<uint64_t> have;                // the same rows in the matrix unit's order, and which contents, per 32 rows
    bool scratch = false;                                                // only matters during a run
};
struct PartG { Span w, s, b; TrioPart p; };
struct Mul   { int x, y; uint32_t slab, xcol, K, oc, col, r0, y0, rows, seq, xid, now; std::vector<PartG> part; std::vector<TrioPart> raw; uint32_t back; bool ane; float up; };   // up: what the Neural Engine's weights are multiplied with; r0, y0: its first row in x and in y; seq: rows of a full block; xid: same number, same contents of x; now: its rows in this run
struct TrioHead {                                                        // as in trio.py
    int32_t  q, k, v, out;                                               // buffers; k = v = -1: keys and values from the cache buffers below
    uint32_t qcol, kcol, vcol, ocol, T, S, first, causal, turned, angle_ld;
    uint32_t r0, r1, kv, q_at;                                           // the queries of this item; same kv and S, same keys and values; row q_at is the first one in buffer q
    float    eps, scale, out_scale;
    int32_t  cos, sin, cache_k, cache_v;                                 // buffers or -1; kept keys and values, ready to use: [lane][room][d]
    uint32_t cache_at, d;                                                // the row of the kept keys where this head's begin; how wide the head is: 128 or 256
    const void *q_norm, *k_norm;
};
struct TrioKeep {                                                        // new rows of keys and values, normalized and turned, to where they are kept
    int32_t  x, cos, sin, cache_k, cache_v;
    uint32_t lanes, r0, r1, room, turned, angle_ld; float eps; uint32_t d, unused;           // lane i: keys in columns cols[i], values in cols[lanes + i]
    const uint32_t *cols; const void *k_norm;
};
struct Look  { TrioHead h; Span qn, kn; uint32_t lo, hi; };
struct Map   { id<MTLComputePipelineState> pso; std::vector<int> bufs; std::vector<Span> spans; uint32_t rows = 0, tgs = 0, threads = 0, fixed = 0, per = 1, block = 0;       // fixed: so many threadgroups, whatever the rows; per: rows a threadgroup does; block: which one of the plan
               bool keep = false; TrioKeep k = {}; std::vector<uint32_t> cols; Span kn; };
struct Item  {
    int kind, m, phase = 0;                                              // attention and the products that can go on next to it have the same phase
    std::vector<int> then; int waits = 0, waiting = 0;
    uint32_t at = 0, total = 0, done = 0, claimed = 0; double flop = 0;  // at: the first row of its block; flop of one unit (row, quarter)
    bool open = false, over = false; double rank = 0;                    // lower ranks go first
};
struct Program { H3AneKernel *k = nullptr; uint32_t ic, kc, oc, seq; std::vector<Span> in, out; std::vector<int> busy; std::vector<uint64_t> x, w; double ms = 0; };
struct Job   { int item; Program *p; int slot, state; };        // 1 fill, 2 being filled, 3 ready, 4 running, 5 copy, 6 being copied, 7 free
struct Op    { int what, item; uint32_t a, n; Job *job; };                           // MUL, LOOK, MAP; FEED: fill (a = 0) or copy (a = 1)
struct Flight { id<MTLCommandBuffer> cb; std::vector<Op> ops; double t0; };
struct TrioEvent { int32_t engine, kind, item; uint32_t units; double t0, t1; };      // seconds since the start

struct UnpackHost { uint32_t K, oc, cols, col, n0, N, k0, all, group, bf16, ic, kc, seq; float up; };
struct MoveHost   { uint32_t ic, kc, oc, seq, ld, rows; float down; };
struct GemmHost   { uint32_t M, N, K, ldA, ldC; };
struct PrepHost   { uint32_t what, from, row0, rows, first, ld, qcol, kcol, vcol, turned, norm, angle_ld; float eps; uint32_t d; };
struct LookHost   { uint32_t T, S, tile0, causal, ld; float scale, out_scale, skip_eps; };

struct Trio {
    id<MTLDevice> dev; id<MTLCommandQueue> q; id<MTLLibrary> lib;
    id<MTLComputePipelineState> pUnpack[6][2], pGemm, pXin, pYout, pPrep, pLook, pLook256;
    std::vector<Buf> bufs; std::vector<Mul> muls; std::vector<Look> looks; std::vector<Map> maps; std::vector<Item> items;
    std::vector<int> now;                                                // items that can be worked on and are not finished, earlier ones first
    std::map<std::string, id<MTLComputePipelineState>> made;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, Program> programs;             // K, oc, rows of a block
    std::map<const void *, Span> wrapped;
    std::map<std::vector<uint64_t>, uint32_t> slabs; uint64_t weights_ver = 1;      // every different piece of the weights has a number
    size_t page = 16384, copied = 0;
    int    threads = 8, compiled = 0;
    uint32_t pairs = 2;                                                  // of slots for every program of the Neural Engine: while one works, the others are filled and emptied
    char   err[512] = "";
    double bite_ms = 5.0, reserve_ms = 30.0, queue_ms = 15.0;

    // one slab in each engine's own order
    Span slabG[2]; uint64_t tagG[2] = {}; uint32_t ageG = 0, usedG[2] = {};
    __fp16 *slabC[2] = {}; size_t sizeC[2] = {}; uint64_t tagC[2] = {}; uint32_t usedC[2] = {}, ageC = 0;
    Span headG[4][3]; uint64_t kvTag[4] = {}, qTag[4] = {}; uint32_t kvUsed[4] = {}, qUsed[4] = {}, headAge = 0; size_t headBytes = 0;      // Q K V of a head; K and V stay for the head's other blocks

    // while running
    std::mutex m; std::condition_variable cv;
    uint32_t past = 0, use = 0;                                          // rows that were kept before the first row of this plan; rows of the plan in this run, 0: all
    uint32_t mask = 7; uint64_t run = 0; int left = 0; bool stop = false, ane_off = false;
    double speed[3][2] = { { 3.9e12, 2.35e12 }, { 3.4e12, 3.3e12 }, { 4.4e12, 1.0e12 } };        // FLOP a second, learned while running
    std::deque<Job *> jobs; std::deque<Op> redo; std::vector<std::array<double, 2>> todo; size_t phase = 0;      // per phase: FLOP of products and attention that nobody has taken yet, open or not
    std::vector<TrioEvent> log; double start = 0; bool failed = false;
    double cpu_sec[4] = {};                                              // the CPU's time: weights, rows into the unit's order, products, attention

    bool fail(const char *what, NSError *e = nil) { snprintf(err, sizeof(err), "%s%s%s", what, e ? ": " : "", e ? [[e localizedDescription] UTF8String] : ""); return false; }

    id<MTLComputePipelineState> pso(const char *name)
    {
        auto it = made.find(name);
        if (it != made.end()) return it->second;
        id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        NSError *e = nil;
        id<MTLComputePipelineState> p = f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil;
        if (p) made[name] = p; else fail(name, e);
        return p;
    }
    bool open(const char *source)
    {
        dev = MTLCreateSystemDefaultDevice();
        q = [dev newCommandQueue];
        if (!q) return fail("no GPU");
        NSError *e = nil;
        lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:source] options:nil error:&e];
        if (!lib) return fail("the GPU program does not compile", e);
        static const char *names[6][2] = { { "trio_unpack_mlx4_gpu", "trio_unpack_mlx4_ane" }, { "trio_unpack_mlx8_gpu", "trio_unpack_mlx8_ane" }, { "trio_unpack_h3w8_gpu", "trio_unpack_h3w8_ane" },
                                           { "trio_unpack_mlx2_gpu", "trio_unpack_mlx2_ane" }, { "trio_unpack_half_gpu", "trio_unpack_half_ane" }, { "trio_unpack_three_gpu", "trio_unpack_three_ane" } };
        for (int i = 0; i < 6; ++i) for (int j = 0; j < 2; ++j) if (!(pUnpack[i][j] = pso(names[i][j]))) return false;
        pGemm = pso("trio_gemm"); pXin = pso("trio_x_to_ane"); pYout = pso("trio_y_from_ane"); pPrep = pso("trio_look_prep"); pLook = pso("trio_look"); pLook256 = pso("trio_look_256");
        if (!pGemm || !pXin || !pYout || !pPrep || !pLook || !pLook256) return false;
        page = (size_t)getpagesize();
        int cores = 0; size_t z = sizeof(cores);
        if (sysctlbyname("hw.perflevel0.physicalcpu", &cores, &z, NULL, 0) == 0 && cores > 0) threads = cores < 8 ? cores : 8;
        return true;
    }
    // Metal looks after the memory of every GPU command: what was not used for a moment has to be made ready again, 2 GB a second. A 27B model
    // lost 15% of its time to that. So everything a plan uses is said to be needed all the time, until rest() is called. The weights are said to be
    // needed for longer: whoever goes on with the model needs them too, and what is not needed for a moment may be moved to the SSD
    struct Held { id set = nil; size_t known = 0; bool on = false; } weights, work;
    bool lent = false;
    void lend(bool give)                                                 // between two runs nobody needs what is in the working memory: if others need the room, the system takes it and does not have to write it to the SSD
    {
        if (give == lent) return;
        lent = give;
        const MTLPurgeableState s = give ? MTLPurgeableStateVolatile : MTLPurgeableStateNonVolatile;
        for (Buf &b : bufs) if (b.scratch && b.s.b) [b.s.b setPurgeableState:s];
        for (Span &g : slabG) if (g.b) [g.b setPurgeableState:s];
        for (auto &a : headG) for (Span &b : a) if (b.b) [b.b setPurgeableState:s];
        if (!give) return;
        for (Buf &b : bufs) { free(b.packed); b.packed = nullptr; b.have.clear(); }
        for (uint64_t &t : tagG) t = 0;
        for (int i = 0; i < 4; ++i) kvTag[i] = qTag[i] = 0;
    }
    void forget()                                                        // whoever lent us memory may want it back
    {
        std::lock_guard<std::mutex> l(hm);
        lend(false);
        if (@available(macOS 15.0, *)) for (Held *h : { &work, &weights }) {
            id<MTLResidencySet> set = h->set;
            if (set) { if (h->on) [set endResidency]; [set removeAllAllocations]; [set commit]; }
            h->on = false; h->known = 0;
        }
    }
    double held_s = 0; std::mutex hm; bool going = false;                // held_s: what the last run waited for it
    template <class F> void hold(Held &h, size_t n, F each)
    {
        if (@available(macOS 15.0, *)) {
            id<MTLResidencySet> set = h.set;
            if (n != h.known) {                                          // something new
                if (!set) {
                    MTLResidencySetDescriptor *d = [[MTLResidencySetDescriptor alloc] init];
                    d.initialCapacity = 256;
                    set = [dev newResidencySetWithDescriptor:d error:nil];
                    if (!set) return;
                    [q addResidencySet:set]; h.set = set;
                }
                [set removeAllAllocations];
                each([&](id<MTLBuffer> b) { if (b) [set addAllocation:b]; });
                [set commit];
                h.known = n; h.on = false;
            }
            if (!h.on) { [set requestResidency]; h.on = true; }
        }
    }
    void hold()
    {
        std::lock_guard<std::mutex> l(hm);
        going = true;
        lend(false);
        if (getenv("TRIO_NOT_HELD")) return;
        const double t0 = h3_now_sec();
        hold(weights, wrapped.size(), [&](auto add) { for (auto &w : wrapped) add(w.second.b); });
        size_t n = bufs.size() + programs.size() * 8 + 14;
        for (auto &g : slabG) n += g.b ? g.b.length : 0;
        for (auto &a : headG) for (auto &b : a) n += b.b ? b.b.length : 0;
        hold(work, n, [&](auto add) {
            for (Buf &b : bufs) add(b.s.b);
            for (auto &p : programs) { for (Span &x : p.second.in) add(x.b); for (Span &x : p.second.out) add(x.b); }
            for (auto &g : slabG) add(g.b);
            for (auto &a : headG) for (auto &b : a) add(b.b);
        });
        held_s = h3_now_sec() - t0;
    }
    void rest(bool all)
    {
        std::lock_guard<std::mutex> l(hm);
        if (going) return;
        if (@available(macOS 15.0, *)) for (Held *h : { &work, &weights }) if (h->on && (all || h == &work)) { [(id<MTLResidencySet>)h->set endResidency]; h->on = false; }
        lend(true);
    }
    id<MTLBuffer> room(size_t n) { return [dev newBufferWithLength:up_to(std::max(n, (size_t)64), page) options:MTLResourceStorageModeShared]; }
    Span wrap(const void *p, size_t n)                                   // somebody else's memory; copied only if the GPU cannot use it in place
    {
        Span s;
        if (!p) return s;
        auto it = wrapped.find(p);
        if (it != wrapped.end() && it->second.b.length >= it->second.at + n) return it->second;
        const uintptr_t a = (uintptr_t)p / page * page;
        s.at = (uintptr_t)p - a;
        s.b = [dev newBufferWithBytesNoCopy:(void *)a length:up_to(s.at + n, page) options:MTLResourceStorageModeShared deallocator:nil];
        if (!s.b || s.at % 4) { s.b = room(n); s.at = 0; memcpy(s.b.contents, p, n); copied += n; }
        wrapped[p] = s;
        return s;
    }

    // -------------------------------------------------------------------------------------------- Neural Engine programs
    Program *program(uint32_t K, uint32_t oc, uint32_t seq)
    {
        const auto key = std::make_tuple(K, oc, seq);
        auto it = programs.find(key);
        if (it != programs.end()) return it->second.k ? &it->second : nullptr;
        Program &p = programs[key];
        for (uint32_t kc = 1, tries = 0; kc <= 32 && tries < 3 && compiled < 90 && !p.k; ++kc) {
            const uint32_t ic = K / kc;
            if (K % kc || ic > 2816 || ic % 64) continue;
            ++tries; ++compiled;
            H3AneKernel *k = h3_ane_compile_dyn_matmul(ic, kc, oc, seq);
            if (!k) continue;
            p.k = k; p.ic = ic; p.kc = kc; p.oc = oc; p.seq = seq;
            for (uint32_t i = 0; i < pairs; ++i) {
                if (i && h3_ane_add_slot_pair(k, i) != 0) break;
                bool ok = true;
                for (int s = (int)i * 2; s < (int)i * 2 + 2 && ok; ++s) {
                    IOSurfaceRef a = (IOSurfaceRef)h3_ane_input_iosurface_slot(k, s), b = (IOSurfaceRef)h3_ane_output_iosurface_slot(k, s);
                    if (!a || !b) { ok = false; break; }
                    IOSurfaceLock(a, 0, NULL); void *pa = IOSurfaceGetBaseAddress(a); IOSurfaceUnlock(a, 0, NULL);
                    IOSurfaceLock(b, 0, NULL); void *pb = IOSurfaceGetBaseAddress(b); IOSurfaceUnlock(b, 0, NULL);
                    Span in, out;
                    in.b  = [dev newBufferWithBytesNoCopy:pa length:up_to(IOSurfaceGetAllocSize(a), page) options:MTLResourceStorageModeShared deallocator:nil];
                    out.b = [dev newBufferWithBytesNoCopy:pb length:up_to(IOSurfaceGetAllocSize(b), page) options:MTLResourceStorageModeShared deallocator:nil];
                    ok = in.b && out.b && h3_ane_eval_slot(k, s) == 0;             // proven with a real run before it is used
                    if (ok) { p.in.push_back(in); p.out.push_back(out); }
                }
                if (!ok) break;
            }
            if (p.in.empty()) { h3_ane_destroy(k); p.k = nullptr; continue; }
            p.busy.assign(p.in.size(), 0); p.w.assign(p.in.size(), 0); p.x.assign(p.in.size(), 0);
        }
        return p.k ? &p : nullptr;
    }

    // -------------------------------------------------------------------------------------------- choosing (the lock is held)
    double open_work(int kind) { double f = 0; for (int n : now) { const Item &i = items[n]; if (i.kind == kind) f += i.flop * (i.total - i.claimed); } return f; }

    void taken(const Item &it, uint32_t n) { if (it.phase >= 0) todo[(size_t)it.phase][it.kind] -= it.flop * n; }
    // rows of a product from the back
    bool take_rows(int e, uint32_t &item, uint32_t &r0, uint32_t &n, bool crumbs = false)
    {
        for (int i : now) {
            Item &it = items[i];
            if (it.kind != MUL) continue;
            Mul &u = muls[it.m];
            if (u.ane || !u.back || (crumbs && u.back == u.now)) continue;                          // crumbs: only what has been started
            const uint32_t step = e == CPU ? 32u * (uint32_t)threads : 64u, have = u.back;
            const double left_ms = open_work(MUL) / (speed[GPU][0] + speed[CPU][0] + speed[ANE][0]) * 1e3;
            const double ms = std::min(bite_ms, std::max(1.0, left_ms * 0.4));
            uint32_t want = (uint32_t)(ms * 1e-3 * speed[e][0] / it.flop / step + 0.5) * step;
            want = std::max(want, step);
            if (have <= want + want / 2) want = have;                   // no crumbs
            want = std::min((uint32_t)up_to(want, 64), have);
            u.back -= want; it.claimed += want; taken(it, want);
            item = (uint32_t)i; r0 = u.back; n = want;
            return true;
        }
        return false;
    }
    bool take_head(int e, uint32_t &item, uint32_t &a, uint32_t &n)
    {
        const int N = (int)now.size();
        const double all = open_work(LOOK);
        for (int j = 0; j < 2 * N; ++j) {                               // the first head that is untouched or already its own, then any
            const int i = now[j % N];
            Item &it = items[i];
            if (it.kind != LOOK) continue;
            Look &l = looks[it.m];
            if (l.lo >= l.hi || (j < N && (e == CPU ? l.hi < QUARTERS : l.lo > 0))) continue;
            const double ms = it.flop / speed[e][1] * 1e3;              // of one quarter
            const uint32_t most = all > it.flop * 24 ? QUARTERS : 1;    // small pieces only where the attention is about to run out
            n = std::max(1u, std::min((uint32_t)(1.6 * bite_ms / ms), most));
            n = std::min(n, l.hi - l.lo);
            if (e == CPU) { a = l.lo; l.lo += n; } else { l.hi -= n; a = l.hi; }
            it.claimed += n; taken(it, n); item = (uint32_t)i;
            return true;
        }
        return false;
    }
    void claim_ane()
    {
        if (ane_off || !(mask & (1u << ANE))) return;
        for (;;) {
            double queued = 0; int n = 0;
            for (Job *j : jobs) if (j->state >= 1 && j->state <= 4) { queued += j->p->ms > 0 ? j->p->ms : 2.0 * j->p->seq * j->p->ic * j->p->kc * j->p->oc / speed[ANE][0] * 1e3; ++n; }
            if (n >= 3 && queued >= queue_ms) return;                    // always enough in front of it that the GPU can feed it in time
            // would the others be done with everything before the Neural Engine gets to it?
            const double others = ((mask & 1 ? speed[GPU][0] : 0) + (mask & 2 ? speed[CPU][0] : 0)), looks_left = open_work(LOOK) / (speed[GPU][1] + speed[CPU][1]) * 1e3;
            const double without = others > 0 ? looks_left + open_work(MUL) / others * 1e3 : 1e9;
            bool got = false;
            for (int n_ : now) {
                const uint32_t i = (uint32_t)n_;
                Item &it = items[i];
                if (it.kind != MUL) continue;
                Mul &u = muls[it.m];
                if (u.ane || u.back < u.now) continue;
                auto f = programs.find(std::make_tuple(u.K, u.oc, u.seq));
                if (f == programs.end() || !f->second.k) continue;
                Program *p = &f->second;
                const double ms = p->ms > 0 ? p->ms : 2.0 * u.seq * u.K * u.oc / speed[ANE][0] * 1e3;
                if (queued + ms > without + 2.0) return;
                int best = -1, score = -1;
                for (int s = 0; s < (int)p->busy.size(); ++s) {
                    if (p->busy[s]) continue;
                    const int c = (p->x[s] == xtag(i) ? 2 : 0) + (p->w[s] == wtag(i) ? 1 : 0) + (p->x[s] ? 0 : 1);
                    if (c > score) { score = c; best = s; }
                }
                if (best < 0) return;
                p->busy[best] = 1;
                u.ane = true; it.claimed = it.total; taken(it, it.total);
                jobs.push_back(new Job{ (int)i, p, best, 1 });
                got = true;
                break;
            }
            if (!got) return;
        }
    }
    uint64_t tag(uint32_t n) const { return run << 32 | (n + 1u); }
    uint64_t xtag(uint32_t item) const { return tag(muls[items[item].m].xid); }
    uint64_t wtag(uint32_t item) const { return weights_ver << 32 | (muls[items[item].m].slab + 1u); }

    // -------------------------------------------------------------------------------------------- after a bite (the lock is held)
    void open_item(int first)
    {
        std::vector<int> todo = { first };
        while (!todo.empty()) {
            const int i = todo.back(); todo.pop_back();
            if (!items[i].total) {                                       // none of its rows are there in this run
                items[i].over = true; --left;
                for (int t : items[i].then) if (--items[t].waiting == 0) todo.push_back(t);
                continue;
            }
            items[i].open = true;
            now.insert(std::upper_bound(now.begin(), now.end(), i, [&](int a, int b) { return items[a].rank != items[b].rank ? items[a].rank < items[b].rank : a < b; }), i);
        }
    }
    // the queries of a head in this run, and how many keys there are for query 0
    struct Sight { uint32_t r0, r1, T, S; };
    Sight sight(const TrioHead &h) const
    {
        const uint32_t end = use ? use : ~0u, r1 = std::min(h.r1, end), T = h.causal ? r1 : std::min(h.T, end);
        return Sight{ h.r0, r1, T, T + (h.S - h.T) + past };
    }
    void finish(int i, uint32_t n)
    {
        Item &it = items[i];
        it.done += n;
        if (it.done < it.total) return;
        it.over = true; --left;
        now.erase(std::find(now.begin(), now.end(), i));
        for (int t : it.then) if (--items[t].waiting == 0) open_item(t);
    }
    void note(int e, int kind, int item, uint32_t units, double t0, double t1) { log.push_back(TrioEvent{ e, kind, item, units, t0 - start, t1 - start }); }
    void learn(int e, int kind, double flop, double sec) { if (sec > 2e-4 && kind < 2) speed[e][kind] = 0.8 * speed[e][kind] + 0.2 * std::min(3.0, std::max(0.33, flop / sec / speed[e][kind])) * speed[e][kind]; }

    // -------------------------------------------------------------------------------------------- GPU
    void unpack(id<MTLComputeCommandEncoder> e, const Mul &u, const Span &out, const Program *p)
    {
        for (const PartG &g : u.part) {
            const TrioPart &t = g.p;
            const UnpackHost d = { u.K, u.oc, t.cols, t.at, t.n0, t.N, t.k0, t.all, t.group, t.bf16, p ? p->ic : u.K, p ? p->kc : 1, p ? p->seq : 0, p ? u.up : 1.0f };
            [e setComputePipelineState:pUnpack[t.fmt][p ? 1 : 0]];
            [e setBuffer:g.w.b offset:g.w.at atIndex:0];
            const Span &s = g.s.b ? g.s : g.w, &b = g.b.b ? g.b : s;                 // a format without scales or biases does not look at them
            [e setBuffer:s.b offset:s.at atIndex:1];
            [e setBuffer:b.b offset:b.at atIndex:2];
            [e setBuffer:out.b offset:out.at atIndex:3];
            [e setBytes:&d length:sizeof(d) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(t.cols / 32, u.K / (t.fmt == TRIO_THREE ? 128 : 64), 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    }
    void encode_rows(id<MTLComputeCommandEncoder> e, const Op &o)
    {
        const Mul &u = muls[items[o.item].m];
        const uint64_t w = wtag((uint32_t)o.item);
        int s = tagG[0] == w ? 0 : tagG[1] == w ? 1 : -1;
        if (s < 0) {
            s = usedG[0] <= usedG[1] ? 0 : 1;
            const size_t need = (size_t)u.K * u.oc * 2;
            if (!slabG[s].b || slabG[s].b.length < need) slabG[s].b = room(need);
            unpack(e, u, slabG[s], nullptr);
            tagG[s] = w;
        }
        usedG[s] = ++ageG;
        const Buf &x = bufs[u.x], &y = bufs[u.y];
        const GemmHost d = { (uint32_t)up_to(o.n, 64), u.oc, u.K, x.cols, y.cols };
        [e setComputePipelineState:pGemm];
        [e setBuffer:x.s.b     offset:x.s.at + (((size_t)u.r0 + o.a) * x.cols + u.xcol) * 2 atIndex:0];
        [e setBuffer:slabG[s].b offset:0 atIndex:1];
        [e setBuffer:y.s.b     offset:y.s.at + (((size_t)u.y0 + o.a) * y.cols + u.col) * 2 atIndex:2];
        [e setBytes:&d length:sizeof(d) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(u.oc / 64, d.M / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    int slot_for(uint64_t t, uint64_t *tags, uint32_t *used, bool &fresh)
    {
        int s = -1;
        for (int i = 0; i < 4; ++i) if (tags[i] == t) s = i;
        fresh = s < 0;
        if (fresh) { s = 0; for (int i = 1; i < 4; ++i) if (used[i] < used[s]) s = i; tags[s] = t; }
        used[s] = ++headAge;
        return s;
    }
    void prepare(id<MTLComputeCommandEncoder> e, const Look &l, uint32_t what, uint32_t count, uint32_t row0, uint32_t rows, const Span (&to)[3])
    {
        const TrioHead &h = l.h;
        const Buf &x = bufs[h.q];
        const PrepHost p = { what, what ? row0 : row0 - h.q_at, row0, rows, h.first + past, x.cols, h.qcol, h.kcol, h.vcol, h.turned, l.qn.b ? 1u : 0u, h.angle_ld, h.eps, h.d };
        const Span none = to[0];
        [e setComputePipelineState:pPrep];
        [e setBuffer:x.s.b offset:x.s.at atIndex:0];
        for (int i = 0; i < 3; ++i) [e setBuffer:to[i].b offset:0 atIndex:1 + i];
        [e setBuffer:l.qn.b ? l.qn.b : none.b offset:l.qn.b ? l.qn.at : 0 atIndex:4];
        [e setBuffer:l.kn.b ? l.kn.b : none.b offset:l.kn.b ? l.kn.at : 0 atIndex:5];
        [e setBuffer:h.cos >= 0 ? bufs[h.cos].s.b : none.b offset:h.cos >= 0 ? bufs[h.cos].s.at : 0 atIndex:6];
        [e setBuffer:h.sin >= 0 ? bufs[h.sin].s.b : none.b offset:h.sin >= 0 ? bufs[h.sin].s.at : 0 atIndex:7];
        [e setBytes:&p length:sizeof(p) atIndex:8];
        [e dispatchThreadgroups:MTLSizeMake(count, rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    void encode_head(id<MTLComputeCommandEncoder> e, const Op &o)
    {
        const Look &l = looks[items[o.item].m];
        const TrioHead &h = l.h;
        const size_t need = up_to(std::max(h.T, h.S), 64) * h.d * 2;
        if (need > headBytes) { for (auto &a : headG) for (auto &b : a) b.b = room(need); headBytes = need; for (int i = 0; i < 4; ++i) kvTag[i] = qTag[i] = 0; }
        bool fresh;
        const int q = slot_for(tag((uint32_t)o.item), qTag, qUsed, fresh);
        const Sight w = sight(h);
        if (fresh) prepare(e, l, 0, 1, w.r0, w.r1 - w.r0, headG[q]);
        int kv = 0;
        if (h.cache_k < 0) {
            kv = slot_for(run << 44 | (uint64_t)(h.kv + 1u) << 24 | w.S, kvTag, kvUsed, fresh);
            if (fresh) prepare(e, l, 1, 2, 0, w.S, headG[kv]);
        }
        const uint32_t first = w.r0 / 32, tiles = (w.r1 + 31) / 32 - first, t0 = tiles * o.a / QUARTERS, t1 = tiles * (o.a + o.n) / QUARTERS;
        if (t1 == t0) return;
        const Buf &y = bufs[h.out];
        const LookHost d = { w.T, w.S, first + t0, h.causal, y.cols, h.scale, h.out_scale, 1e-6f };
        [e setComputePipelineState:h.d == 256 ? pLook256 : pLook];
        [e setBuffer:headG[q][0].b offset:0 atIndex:0];
        for (int i = 1; i < 3; ++i) {
            const int c = i == 1 ? h.cache_k : h.cache_v;
            [e setBuffer:c >= 0 ? bufs[c].s.b : headG[kv][i].b offset:c >= 0 ? bufs[c].s.at + (size_t)h.cache_at * h.d * 2 : 0 atIndex:i];
        }
        [e setBuffer:y.s.b offset:y.s.at + (size_t)h.ocol * 2 atIndex:3];
        [e setBytes:&d length:sizeof(d) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((t1 - t0) * h.d / 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(h.d, 1, 1)];     // 32 queries, or 16 of twice the width
    }
    void encode_map(id<MTLComputeCommandEncoder> e, const Op &o)
    {
        const Map &p = maps[items[o.item].m];
        if (p.keep) {
            const TrioKeep &k = p.k; const Buf &x = bufs[k.x]; const Span none = x.s;
            [e setComputePipelineState:pPrep];
            [e setBuffer:x.s.b offset:x.s.at atIndex:0];
            [e setBuffer:none.b offset:none.at atIndex:1];
            [e setBuffer:p.kn.b ? p.kn.b : none.b offset:p.kn.b ? p.kn.at : 0 atIndex:4];
            [e setBuffer:p.kn.b ? p.kn.b : none.b offset:p.kn.b ? p.kn.at : 0 atIndex:5];
            [e setBuffer:k.cos >= 0 ? bufs[k.cos].s.b : none.b offset:k.cos >= 0 ? bufs[k.cos].s.at + (size_t)(past + k.r0) * k.angle_ld * 4 : 0 atIndex:6];
            [e setBuffer:k.sin >= 0 ? bufs[k.sin].s.b : none.b offset:k.sin >= 0 ? bufs[k.sin].s.at + (size_t)(past + k.r0) * k.angle_ld * 4 : 0 atIndex:7];
            for (uint32_t i = 0; i < k.lanes; ++i) {
                const PrepHost d = { 1, 0, 0, p.tgs, 0, x.cols, 0, p.cols[i], p.cols[k.lanes + i], k.turned, p.kn.b ? 1u : 0u, k.angle_ld, k.eps, k.d };
                const size_t at = ((size_t)i * k.room + past + k.r0) * k.d * 2;
                [e setBuffer:bufs[k.cache_k].s.b offset:bufs[k.cache_k].s.at + at atIndex:2];
                [e setBuffer:bufs[k.cache_v].s.b offset:bufs[k.cache_v].s.at + at atIndex:3];
                [e setBytes:&d length:sizeof(d) atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake(2, p.tgs, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            return;
        }
        [e setComputePipelineState:p.pso];
        NSUInteger at = 0;
        for (int b : p.bufs)          { [e setBuffer:bufs[b].s.b offset:bufs[b].s.at atIndex:at]; ++at; }
        for (const Span &s : p.spans) { [e setBuffer:s.b offset:s.at atIndex:at]; ++at; }
        const uint32_t rows[4] = { items[o.item].at, p.tgs, p.block, 0 };
        [e setBytes:rows length:sizeof(rows) atIndex:at];
        [e dispatchThreadgroups:MTLSizeMake(p.fixed ? p.fixed : (p.tgs + p.per - 1) / p.per, 1, 1) threadsPerThreadgroup:MTLSizeMake(p.threads, 1, 1)];
    }
    void encode_feed(id<MTLComputeCommandEncoder> e, const Op &o)
    {
        Job *j = o.job;
        Program *p = j->p;
        const Mul &u = muls[items[j->item].m];
        const Buf &x = bufs[u.x], &y = bufs[u.y];
        if (o.a == 0) {
            const uint64_t xt = xtag((uint32_t)j->item);
            if (p->x[j->slot] != xt) {
                const MoveHost d = { p->ic, p->kc, p->oc, p->seq, x.cols, u.now, 1.0f };
                [e setComputePipelineState:pXin];
                [e setBuffer:x.s.b offset:x.s.at + ((size_t)u.r0 * x.cols + u.xcol) * 2 atIndex:0];
                [e setBuffer:p->in[j->slot].b offset:0 atIndex:1];
                [e setBytes:&d length:sizeof(d) atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake(p->seq / 32, u.K / 32, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                p->x[j->slot] = xt;
            }
            if (p->w[j->slot] != wtag((uint32_t)j->item)) { unpack(e, u, p->in[j->slot], p); p->w[j->slot] = wtag((uint32_t)j->item); }
        } else {
            const MoveHost d = { p->ic, p->kc, p->oc, p->seq, y.cols, u.now, 1.0f / u.up };
            [e setComputePipelineState:pYout];
            [e setBuffer:p->out[j->slot].b offset:0 atIndex:0];
            [e setBuffer:y.s.b offset:y.s.at + ((size_t)u.y0 * y.cols + u.col) * 2 atIndex:1];
            [e setBytes:&d length:sizeof(d) atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(p->oc / 32, p->seq / 32, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }
    }
    bool small_ops(std::vector<Op> &ops)                                 // what others wait for: feeding, copying, row programs
    {
        for (Job *j : jobs) {
            if (j->state == 5) { j->state = 6; ops.push_back(Op{ FEED, j->item, 1, 0, j }); }
            else if (j->state == 1) { j->state = 2; ops.push_back(Op{ FEED, j->item, 0, 0, j }); }
        }
        for (int i : now) {
            Item &it = items[i];
            if (it.kind == MAP && !it.claimed) { it.claimed = 1; ops.push_back(Op{ MAP, i, 0, 1, nullptr }); }
        }
        return !ops.empty();
    }
    bool big_op(std::vector<Op> &ops)
    {
        if (!redo.empty()) { ops.push_back(redo.front()); redo.pop_front(); return true; }
        if (!(mask & 1)) return false;
        const double look = open_work(LOOK), mul = open_work(MUL);
        uint32_t i, a, n;
        if (look > 0 && take_rows(GPU, i, a, n, true)) { ops.push_back(Op{ MUL, (int)i, a, n, nullptr }); return true; }
        // The CPU is the better one at attention, the GPU at products. It helps with attention if the CPU alone would still look when
        // the products that can go on next to it are done, or if the Neural Engine, which can do nothing else, needs the open ones
        while (phase + 1 < todo.size() && todo[phase][LOOK] < 1.0) ++phase;
        const double nn = mask & 4 && !ane_off ? speed[ANE][0] : 0;
        const double tl = mask & 2 ? todo[phase][LOOK] / speed[CPU][1] : 1e9, tm = todo[phase][MUL] / (speed[GPU][0] + nn);
        const bool head_first = look > 0 && (tl > tm || mul <= nn * reserve_ms * 1e-3);
        for (int k = 0; k < 2; ++k) {
            if ((k == 0) == head_first) { if (take_head(GPU, i, a, n)) { ops.push_back(Op{ LOOK, (int)i, a, n, nullptr }); return true; } }
            else if (take_rows(GPU, i, a, n)) { ops.push_back(Op{ MUL, (int)i, a, n, nullptr }); return true; }
        }
        return false;
    }
    Flight submit(std::vector<Op> &ops)
    {
        Flight f; f.ops = ops; f.cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [f.cb computeCommandEncoder];
        for (const Op &o : f.ops) {
            if (o.what == MUL) encode_rows(e, o); else if (o.what == LOOK) encode_head(e, o); else if (o.what == MAP) encode_map(e, o); else encode_feed(e, o);
        }
        [e endEncoding]; [f.cb commit];
        f.t0 = h3_now_sec();
        return f;
    }
    void landed(Flight &f)
    {
        [f.cb waitUntilCompleted];
        const bool bad = f.cb.status == MTLCommandBufferStatusError;
        const double g0 = f.cb.GPUStartTime, g1 = f.cb.GPUEndTime;
        {
            std::lock_guard<std::mutex> l(m);
            if (bad) { fail("GPU", f.cb.error); failed = stop = true; }
            for (const Op &o : f.ops) {
                if (o.what == FEED) {
                    if (o.a == 0) o.job->state = 3;
                    else { o.job->p->busy[o.job->slot] = 0; o.job->state = 7; finish(o.item, items[o.item].total); }
                } else finish(o.item, o.n);
                note(GPU, o.what, o.item, o.n, g0, g1);
            }
            bool same = f.ops[0].what < 2; double flop = 0;
            for (const Op &o : f.ops) { same = same && o.what == f.ops[0].what; if (o.what < 2) flop += items[o.item].flop * o.n; }
            if (same) learn(GPU, f.ops[0].what, flop, g1 - g0);
            while (!jobs.empty() && jobs.front()->state == 7) { delete jobs.front(); jobs.pop_front(); }
        }
        cv.notify_all();
    }
    void gpu_loop()
    {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        std::deque<Flight> fly; int big = 0;
        for (;;) {
            std::vector<Op> small, large;
            {
                std::unique_lock<std::mutex> l(m);
                for (;;) {
                    if (!stop) { claim_ane(); small_ops(small); if (big < 2) big_op(large); }
                    if (!small.empty() || !large.empty() || !fly.empty() || stop || left == 0) break;
                    cv.wait(l);
                }
            }
            @autoreleasepool {
                if (!small.empty()) fly.push_back(submit(small));
                if (!large.empty()) { fly.push_back(submit(large)); ++big; }
                if (fly.empty()) break;                                  // everything is done, or a failure
                if (big >= 2 || large.empty()) {
                    Flight f = fly.front(); fly.pop_front();
                    if (f.ops[0].what < 2) --big;
                    landed(f);
                }
            }
        }
        cv.notify_all();
    }

    // -------------------------------------------------------------------------------------------- Neural Engine
    void ane_loop()
    {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        for (;;) {
            Job *j = nullptr;
            {
                std::unique_lock<std::mutex> l(m);
                cv.wait(l, [&] { for (Job *x : jobs) { if (x->state == 3) { j = x; break; } if (x->state < 3) break; } return j || stop || left == 0; });
                if (!j) return;
                j->state = 4;
            }
            const double t0 = h3_now_sec();
            int rc;
            @autoreleasepool { rc = h3_ane_eval_slot(j->p->k, j->slot); }
            const double t1 = h3_now_sec();
            {
                std::lock_guard<std::mutex> l(m);
                if (rc) {                                                // the GPU does these rows; the engine stays out for the rest of the run
                    ane_off = true; fail("the Neural Engine stopped working; going on without it");
                    redo.push_back(Op{ MUL, j->item, 0, items[j->item].total, nullptr });
                    j->p->busy[j->slot] = 0; j->state = 7;
                } else {
                    j->state = 5;
                    j->p->ms = j->p->ms > 0 ? 0.7 * j->p->ms + 0.3 * (t1 - t0) * 1e3 : (t1 - t0) * 1e3;
                    learn(ANE, MUL, items[j->item].flop * j->p->seq, t1 - t0);
                    note(ANE, MUL, j->item, items[j->item].total, t0, t1);
                }
            }
            cv.notify_all();
        }
    }

    // -------------------------------------------------------------------------------------------- CPU
    void cpu_rows(uint32_t i, uint32_t r0, uint32_t n)
    {
        Mul &u = muls[items[i].m];
        Buf &x = bufs[u.x], &y = bufs[u.y];
        const uint64_t w = wtag(i);
        int s = tagC[0] == w ? 0 : tagC[1] == w ? 1 : -1;
        if (s < 0) {
            s = usedC[0] <= usedC[1] ? 0 : 1;
            const size_t need = (size_t)u.K * u.oc * 2;
            if (sizeC[s] < need) { free(slabC[s]); slabC[s] = (__fp16 *)h3_alloc_aligned(128, need); sizeC[s] = need; }
            const double t0 = h3_now_sec();
            trio_unpack_cpu(u.raw.data(), (int)u.raw.size(), u.K, slabC[s], threads);
            tagC[s] = w;
            cpu_sec[0] += h3_now_sec() - t0;
        }
        usedC[s] = ++ageC;
        // the columns this product uses, in the matrix unit's order: kept for the other slabs of the same matrix
        const double t1 = h3_now_sec();
        const size_t tiles = up_to(x.rows, 64) / 32, base = (size_t)u.xcol * tiles * 32;
        const uint64_t want = xtag(i);
        const size_t to = (size_t)u.y0 + r0;
        r0 += u.r0;
        if (!x.packed) { x.packed = (__fp16 *)h3_alloc_aligned(128, tiles * 32 * x.cols * 2); x.have.assign(tiles * (x.cols / 128), 0); }
        uint64_t *have = x.have.data() + tiles * (u.xcol / 128);
        for (uint32_t t = r0 / 32; t < (r0 + n) / 32;) {
            uint32_t e = t;
            while (e < (r0 + n) / 32 && have[e] != want) have[e++] = want;
            if (e > t) trio_pack_rows((const __fp16 *)x.p + (size_t)t * 32 * x.cols + u.xcol, x.cols, (e - t) * 32, u.K, x.packed + base + (size_t)t * 32 * u.K, threads);
            t = e + 1;
        }
        const double t2 = h3_now_sec();
        h3_amx_gemm_f16_kchunk(x.packed + base + (size_t)r0 * u.K, slabC[s], (__fp16 *)y.p + to * y.cols + u.col, n, u.oc, u.K, y.cols, 0, threads);
        cpu_sec[1] += t2 - t1; cpu_sec[2] += h3_now_sec() - t2;
    }
    void cpu_head(uint32_t i, uint32_t a, uint32_t n)
    {
        const Look &l = looks[items[i].m];
        const TrioHead &h = l.h;
        const Sight w = sight(h);
        const uint32_t first = w.r0 / 32, tiles = (w.r1 + 31) / 32 - first;
        const Buf &x = bufs[h.q];
        TrioLook k = {};
        k.Q = (const uint16_t *)x.p + h.qcol - (size_t)h.q_at * x.cols; k.q_row = x.cols;
        if (h.cache_k >= 0) { k.K = (const uint16_t *)bufs[h.cache_k].p + (size_t)h.cache_at * h.d; k.V = (const uint16_t *)bufs[h.cache_v].p + (size_t)h.cache_at * h.d; k.k_row = k.v_row = h.d; k.keys_ready = 1; }
        else                { k.K = (const uint16_t *)x.p + h.kcol; k.V = (const uint16_t *)x.p + h.vcol; k.k_row = k.v_row = x.cols; }
        k.q_norm = (const __fp16 *)h.q_norm; k.k_norm = (const __fp16 *)h.k_norm; k.eps = h.eps;
        if (h.cos >= 0) { k.cos = (const float *)bufs[h.cos].p; k.sin = (const float *)bufs[h.sin].p; k.angle_row = h.angle_ld; k.turned = h.turned; }
        k.O = (__fp16 *)bufs[h.out].p + h.ocol; k.o_row = bufs[h.out].cols;
        k.scale = h.scale; k.out_scale = h.out_scale; k.T = w.T; k.S = w.S; k.nq = k.nkv = 1; k.h1 = 1;
        k.t0 = (first + tiles * a / QUARTERS) * 32; k.t1 = std::min(w.r1, (first + tiles * (a + n) / QUARTERS) * 32);
        k.causal = (int)h.causal; k.tag = tag(h.kv); k.d = h.d;
        trio_look_cpu(&k, threads);
    }
    void cpu_loop()
    {
        for (;;) {
            uint32_t i = 0, a = 0, n = 0; int kind = -1;
            {
                std::unique_lock<std::mutex> l(m);
                for (;;) {
                    if (stop || left == 0) return;
                    if (mask & 2) { if (take_head(CPU, i, a, n)) kind = LOOK; else if (take_rows(CPU, i, a, n)) kind = MUL; }
                    if (kind >= 0) break;
                    cv.wait(l);
                }
            }
            const double t0 = h3_now_sec();
            if (kind == LOOK) cpu_head(i, a, n); else cpu_rows(i, a, n);
            const double t1 = h3_now_sec();
            if (kind == LOOK) cpu_sec[3] += t1 - t0;
            {
                std::lock_guard<std::mutex> l(m);
                finish((int)i, n);
                learn(CPU, kind, items[i].flop * n, t1 - t0);
                note(CPU, kind, (int)i, n, t0, t1);
            }
            cv.notify_all();
        }
    }

    // -------------------------------------------------------------------------------------------- a run
    int go(uint32_t engines)
    {
        mask = engines & (matrix_unit() ? 7u : 5u); ++run; stop = failed = false; left = (int)items.size(); log.clear(); err[0] = 0; std::fill(cpu_sec, cpu_sec + 4, 0.0);
        if (!(mask & 3)) mask |= 1;                                     // the Neural Engine cannot do attention; without its bit the GPU only feeds and runs the row programs
        todo.assign(1, {}); phase = 0;
        for (Item &i : items) {                                          // what there is to do for the rows of this run
            const uint32_t have = !use ? ~0u : use > i.at ? use - i.at : 0;
            if (i.kind == MUL) { Mul &u = muls[i.m]; i.total = u.now = have >= u.rows ? u.rows : (uint32_t)up_to(have, 64); }
            else if (i.kind == LOOK) { i.total = have ? QUARTERS : 0; if (have) i.flop = look_flop(looks[i.m].h); }
            else { Map &p = maps[i.m]; p.tgs = std::min(p.rows, have); i.total = have ? 1 : 0; }
        }
        for (Item &i : items) { i.done = i.claimed = 0; i.over = false; i.waiting = i.waits; i.open = false; if (i.kind < 2 && i.phase >= 0) { if ((size_t)i.phase >= todo.size()) todo.resize((size_t)i.phase + 1); todo[(size_t)i.phase][i.kind] += i.flop * i.total; } }
        now.clear();
        for (size_t i = 0; i < items.size(); ++i) if (items[i].waits == 0) open_item((int)i);
        for (Mul &u : muls) { u.ane = false; u.back = u.now; if (mask & 4 && !ane_off && u.oc >= 256) program(u.K, u.oc, u.seq); }       // smaller ones are not worth bringing the rows there
        for (Look &l : looks) { l.lo = 0; l.hi = QUARTERS; }
        hold();
        start = h3_now_sec();
        std::thread g([this] { gpu_loop(); }), n([this] { ane_loop(); });
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);      // this thread computes; the other two only look after the GPU and the Neural Engine
        bool over = false; std::mutex wm; std::condition_variable wv;
        std::thread w([&] {                                              // Nothing at all for two minutes: say where it stands and give up. When memory is short, the GPU can wait long for its first command
            size_t last = 0; double t = h3_now_sec(), told = 20;
            std::unique_lock<std::mutex> wl(wm);
            while (!wv.wait_for(wl, std::chrono::milliseconds(500), [&] { return over; })) {
                size_t now; { std::lock_guard<std::mutex> l(m); now = log.size(); }
                const double still = h3_now_sec() - t;
                if (now != last) { last = now; t = h3_now_sec(); told = 20; }
                else if (still > told && told < 100) { fprintf(stderr, "trio: nothing has moved for %.0f s, the Mac is probably short of memory; waiting\n", still); told += 40; }
                else if (still > 120) {
                    fprintf(stderr, "trio: stuck with %d items left\n", left);
                    for (size_t i = 0; i < items.size(); ++i) if (items[i].open && !items[i].over) fprintf(stderr, "  item %zu kind %d: %u of %u done, %u claimed\n", i, items[i].kind, items[i].done, items[i].total, items[i].claimed);
                    _exit(3);
                }
            }
        });
        cpu_loop();
        g.join(); n.join();
        { std::lock_guard<std::mutex> l(wm); over = true; }
        wv.notify_all(); w.join();
        for (Job *j : jobs) delete j;
        jobs.clear(); redo.clear();
        for (auto &p : programs) std::fill(p.second.busy.begin(), p.second.busy.end(), 0);
        { std::lock_guard<std::mutex> l(hm); going = false; }
        return failed ? -1 : 0;
    }
    double look_flop(const TrioHead &h) const                             // of a quarter of an item
    {
        const Sight w = sight(h);
        const double n = w.r1 - w.r0, seen = h.causal ? w.S - w.T + (w.r0 + w.r1) / 2.0 : w.S;
        return 4.0 * h.d * n * seen / QUARTERS;
    }
    int add(int kind, int m_, uint32_t at, uint32_t total, double flop, const int *deps, int n)
    {
        Item it; it.kind = kind; it.m = m_; it.at = at; it.total = total; it.flop = flop;
        const int id = (int)items.size();
        for (int i = 0; i < n; ++i) { items[deps[i]].then.push_back(id); it.waits++; }
        it.rank = id;
        items.push_back(it);
        return id;
    }
};

// ---------------------------------------------------------------------------------------------------------------- C functions
#define API extern "C" __attribute__((visibility("default")))
API void *trio_open(const char *source, char *err, int n)
{
    @autoreleasepool { Trio *t = new Trio(); if (t->open(source)) return t; snprintf(err, (size_t)n, "%s", t->err); delete t; return nullptr; }
}
API int trio_buf(void *h, uint32_t rows, uint32_t cols, uint32_t bytes, void *memory)
{
    @autoreleasepool {
        Trio *t = (Trio *)h; Buf b;
        const size_t n = up_to(rows, 64) * cols * bytes;                 // engines work in blocks of 64 rows
        b.rows = rows; b.cols = cols; b.bytes = bytes;
        if (memory && (uintptr_t)memory % t->page) { t->fail("shared memory has to begin at a page"); return -1; }
        if (memory) {
            b.s.b = [t->dev newBufferWithBytesNoCopy:memory length:up_to((size_t)rows * cols * bytes, t->page) options:MTLResourceStorageModeShared deallocator:nil]; b.p = memory;
            if (!b.s.b || b.s.b.contents != memory) { t->fail("the GPU cannot use this memory in place"); return -1; }
        } else { b.s.b = t->room(n); b.p = b.s.b ? b.s.b.contents : nullptr; }
        if (!b.p) return -1;
        t->bufs.push_back(b);
        return (int)t->bufs.size() - 1;
    }
}
API void *trio_ptr(void *h, int b) { return ((Trio *)h)->bufs[b].p; }
API void trio_scratch(void *h, int b) { ((Trio *)h)->bufs[b].scratch = true; }        // what is in there only matters during a run
API void trio_also(void *h, const void *p, size_t n)                      // weights we do not use, but whoever goes on after us does: they stay in memory with the others
{
    @autoreleasepool {
        Trio *t = (Trio *)h;
        if (!p || t->wrapped.count(p)) return;
        const uintptr_t a = (uintptr_t)p / t->page * t->page;
        Span s; s.at = (uintptr_t)p - a;
        s.b = [t->dev newBufferWithBytesNoCopy:(void *)a length:up_to(s.at + n, t->page) options:MTLResourceStorageModeShared deallocator:nil];
        if (s.b) t->wrapped[p] = s;
    }
}
API void trio_weights_changed(void *h) { ((Trio *)h)->weights_ver++; }   // other weights now lie where the old ones were
API int trio_mul(void *h, int x, uint32_t xcol, int y, uint32_t col, uint32_t K, uint32_t oc, uint32_t at, uint32_t r0, uint32_t y0, uint32_t rows, uint32_t seq, uint32_t xid, float up, int parts, const TrioPart *part, int deps, const int *dep)
{
    @autoreleasepool {
        Trio *t = (Trio *)h; Mul u = {};
        u.x = x; u.xcol = xcol; u.y = y; u.col = col; u.K = K; u.oc = oc; u.r0 = r0; u.y0 = y0; u.rows = rows; u.seq = seq; u.xid = xid; u.up = up;
        if (K % 128 || oc % 64 || xcol % 128 || r0 % 64 || y0 % 64 || rows % 64 || !rows || rows > seq) { t->fail("a product's shape is not supported"); return -1; }
        for (int i = 0; i < parts; ++i) {
            const TrioPart &p = part[i]; PartG g; g.p = p;
            const size_t all = (size_t)p.N * p.all, w = p.fmt == TRIO_MLX4 ? all / 2 : p.fmt == TRIO_MLX2 ? all / 4 : p.fmt == TRIO_HALF ? all * 2 : p.fmt == TRIO_THREE ? all / 256 * 52 : all, s = p.fmt == TRIO_HALF ? 0 : p.fmt == TRIO_H3W8 ? (size_t)p.N * p.all / 32 * 2 : (size_t)p.N * (p.all / p.group) * 2;
            g.w = t->wrap(p.w, w); g.s = t->wrap(p.s, s); if (p.b) g.b = t->wrap(p.b, s);
            u.part.push_back(g); u.raw.push_back(p);
        }
        std::vector<uint64_t> key = { K, oc };
        for (int i = 0; i < parts; ++i) for (uint64_t v : { (uint64_t)(uintptr_t)part[i].w, (uint64_t)part[i].n0, (uint64_t)part[i].cols, (uint64_t)part[i].at, (uint64_t)part[i].k0 }) key.push_back(v);
        u.slab = t->slabs.emplace(key, (uint32_t)t->slabs.size()).first->second;
        t->muls.push_back(u);
        return t->add(MUL, (int)t->muls.size() - 1, at, rows, 2.0 * K * oc, dep, deps);
    }
}
API int trio_head(void *h, const TrioHead *d, int deps, const int *dep)
{
    @autoreleasepool {
        Trio *t = (Trio *)h; Look l = {};
        if (d->d != 128 && d->d != 256) { t->fail("heads have to be 128 or 256 wide"); return -1; }
        l.h = *d; l.qn = t->wrap(d->q_norm, d->d * 2); l.kn = t->wrap(d->k_norm, d->d * 2);
        t->looks.push_back(l);
        return t->add(LOOK, (int)t->looks.size() - 1, d->r0, QUARTERS, 0, dep, deps);
    }
}
API int trio_map(void *h, const char *kernel, uint32_t at, uint32_t rows, uint32_t threads, uint32_t fixed, uint32_t per, uint32_t block, int nbufs, const int *buf, int nspans, const void *const *span, const size_t *span_bytes,
                 int deps, const int *dep)
{
    @autoreleasepool {
        Trio *t = (Trio *)h; Map p;
        if (!(p.pso = t->pso(kernel))) return -1;
        p.bufs.assign(buf, buf + nbufs);
        for (int i = 0; i < nspans; ++i) p.spans.push_back(t->wrap(span[i], span_bytes[i]));
        p.rows = rows; p.threads = threads; p.fixed = fixed; p.per = per; p.block = block;
        t->maps.push_back(p);
        return t->add(MAP, (int)t->maps.size() - 1, at, 1, 0, dep, deps);
    }
}
API int trio_keep(void *h, const TrioKeep *d, int deps, const int *dep)
{
    @autoreleasepool {
        Trio *t = (Trio *)h; Map p;
        p.keep = true; p.k = *d; p.cols.assign(d->cols, d->cols + 2 * d->lanes); p.kn = t->wrap(d->k_norm, d->d * 2); p.rows = d->r1 - d->r0;
        t->maps.push_back(p);
        return t->add(MAP, (int)t->maps.size() - 1, d->r0, 1, 0, dep, deps);
    }
}
API void trio_rows(void *h, uint32_t past, uint32_t use) { ((Trio *)h)->past = past; ((Trio *)h)->use = use; }      // rows that were kept before; rows of the plan to do, 0: all
API void trio_rank(void *h, int item, double rank) { ((Trio *)h)->items[item].rank = rank; }
API void trio_phase(void *h, int item, int phase) { ((Trio *)h)->items[item].phase = phase; }     // -1: neither, everybody has to wait for it
API int trio_matrix_unit(void) { return matrix_unit(); }
API int trio_go(void *h, uint32_t engines) { @autoreleasepool { return ((Trio *)h)->go(engines); } }       // 1 GPU, 2 CPU, 4 Neural Engine; returns 0 if all went well
API void trio_clear(void *h)                                              // a new plan; what lies at an address may be something else from now on
{
    @autoreleasepool {
        Trio *t = (Trio *)h;
        t->forget();
        for (Buf &b : t->bufs) free(b.packed);
        t->bufs.clear(); t->items.clear(); t->muls.clear(); t->looks.clear(); t->maps.clear(); t->wrapped.clear(); t->slabs.clear(); t->weights_ver++;
    }
}
API void trio_close(void *h)
{
    @autoreleasepool {
        Trio *t = (Trio *)h;
        trio_clear(h);
        t->rest(true);
        for (auto &p : t->programs) { p.second.in.clear(); p.second.out.clear(); }
        for (auto &p : t->programs) if (p.second.k) h3_ane_destroy(p.second.k);
        for (auto &p : t->slabC) free(p);
        delete t;
    }
}
API void trio_rest(void *h, int all) { @autoreleasepool { ((Trio *)h)->rest(all != 0); } }       // for now nothing will run: the memory may go to somebody else, all: the weights too
API double trio_held(void *h) { return ((Trio *)h)->held_s; }
API const char *trio_error(void *h) { return ((Trio *)h)->err; }
API int trio_log(void *h, TrioEvent *out, int most) { Trio *t = (Trio *)h; const int n = std::min(most, (int)t->log.size()); memcpy(out, t->log.data(), (size_t)n * sizeof(TrioEvent)); return (int)t->log.size(); }
API void trio_set(void *h, const char *what, double v)
{
    Trio *t = (Trio *)h; const std::string s = what;
    if (s == "threads") t->threads = (int)v; else if (s == "bite_ms") t->bite_ms = v; else if (s == "ane_off") t->ane_off = v != 0; else if (s == "reserve_ms") t->reserve_ms = v; else if (s == "queue_ms") t->queue_ms = v; else if (s == "pairs" && v >= 1 && v <= 2) t->pairs = (uint32_t)v;
}
API int trio_ane(void *h, uint32_t K, uint32_t oc, uint32_t seq, const __fp16 *X, const __fp16 *W, __fp16 *Y)     // X [seq][K], W [K][oc] -> Y [seq][oc] on the Neural Engine alone, as it is; for tests
{
    @autoreleasepool {
        Trio *t = (Trio *)h; Program *p = t->program(K, oc, seq);
        if (!p) { t->fail("the Neural Engine does not take this shape"); return -1; }
        h3_ane_load_inputs(p->k, X, K, W, oc);
        p->x[0] = p->w[0] = 0;
        if (h3_ane_eval_slot(p->k, 0)) return -1;
        const __fp16 *out = (const __fp16 *)p->out[0].b.contents;
        for (uint32_t s = 0; s < seq; ++s) for (uint32_t o = 0; o < oc; ++o) Y[(size_t)s * oc + o] = out[(size_t)o * seq + s];
        return 0;
    }
}
API double trio_memory(void *h)                                           // bytes of our own: what a plan works in, and the Neural Engine's slots
{
    Trio *t = (Trio *)h; size_t n = 0;
    for (const Buf &b : t->bufs) if (b.s.b.contents == b.p) n += b.scratch ? b.s.b.length : 0, n += b.packed ? up_to(b.rows, 64) * b.cols * 2 : 0;
    for (const Span &g : t->slabG) n += g.b ? g.b.length : 0;
    for (const auto &a : t->headG) for (const Span &b : a) n += b.b ? b.b.length : 0;
    for (const auto &p : t->programs) { for (const Span &x : p.second.in) n += x.b.length; for (const Span &x : p.second.out) n += x.b.length; }
    return (double)(n + t->sizeC[0] + t->sizeC[1]);
}
API double trio_copied(void *h) { return (double)((Trio *)h)->copied; }    // bytes of weights the GPU could not use where they are
API void trio_cpu_times(void *h, double *out) { memcpy(out, ((Trio *)h)->cpu_sec, sizeof(double) * 4); }
API void trio_speeds(void *h, double *out) { memcpy(out, ((Trio *)h)->speed, sizeof(double) * 6); }
