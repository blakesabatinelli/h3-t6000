// care.c: the Mac belongs to whoever sits in front of it
//
// A 27B model takes half of the memory of a Mac with 16 GB. If what is left is not enough for the other programs, macOS moves memory to the SSD and
// back all the time, and nothing on the screen moves any more. The thread in this file lives like a program whose window is used: twice a second it
// wants 4 MB of new memory and looks at something it has not needed for half a minute. If it waits most of the time, for about as long as the caller
// says, the Mac is stuck. Then this process ends at once, with exit code 75, and everything it had is free.
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#define CLOCK CLOCK_UPTIME_RAW                                           // stands still while the Mac sleeps
#else
#define CLOCK CLOCK_MONOTONIC
#endif
#define API __attribute__((visibility("default")))

static double now(void) { struct timespec t; clock_gettime(CLOCK, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

API double trio_wait(size_t n)                                           // seconds until n bytes of new memory are there; a thousandth for 4 MB if there is enough
{
    const double t = now(); const size_t page = (size_t)getpagesize();
    volatile uint8_t *m = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (m == MAP_FAILED) return 1.0;
    for (size_t i = 0; i < n; i += page) m[i] = 1;
    munmap((void *)m, n);
    return now() - t;
}

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static double limit, waited, slowest, watched;                           // seconds: waited and the slowest one, out of so many, since somebody asked

static void *care(void *unused)
{
    (void)unused;
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    enum { BLOCKS = 64 }; const size_t block = 256 << 10, page = (size_t)getpagesize(); const double pause = 0.5;
    uint8_t *old = mmap(NULL, BLOCKS * block, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (old == MAP_FAILED) return NULL;
    uint64_t r = 88172645463325252ull;
    for (size_t i = 0; i < BLOCKS * block / 8; ++i) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; ((uint64_t *)old)[i] = r; }      // cannot be made smaller, so it goes to the SSD like the memory of others
    double share = 0, t = now();
    for (uint32_t i = 0;; ++i) {
        usleep((useconds_t)(pause * 1e6));
        trio_wait(4 << 20);
        volatile uint8_t *b = old + (i % BLOCKS) * block;
        for (size_t k = 0; k < block; k += page) b[k]++;
        const double e = now(), all = fmin(e - t, 5.0), w = fmax(all - pause, 0.0);      // one long stop alone, a debugger for example, is not enough
        t = e;
        share += (1 - exp(-all / limit)) * (w / all - share);
        pthread_mutex_lock(&lock);
        waited += w; watched += all; slowest = fmax(slowest, w);
        pthread_mutex_unlock(&lock);
        if (share > 0.5) {
            static const char say[] = "\n== this Mac ran out of memory: other programs could hardly move any more. The model has stopped and given its memory back ==\n";
            if (write(2, say, sizeof(say) - 1)) {}
            _exit(75);
        }
    }
}

API void trio_care(double seconds)                                       // from now on. Stuck means: more than half of the time, for about so many seconds
{
    pthread_mutex_lock(&lock);
    const int first = limit == 0;
    limit = seconds;
    pthread_t t;
    if (first && pthread_create(&t, NULL, care, NULL) == 0) pthread_detach(t);
    pthread_mutex_unlock(&lock);
}

API void trio_waited(double *out)                                        // since the last time: which part of the time a program waited for memory, and the longest wait in seconds
{
    pthread_mutex_lock(&lock);
    out[0] = watched > 0 ? waited / watched : 0; out[1] = slowest;
    waited = watched = slowest = 0;
    pthread_mutex_unlock(&lock);
}
