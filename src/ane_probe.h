#pragma once

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int ane_framework_loaded;
    int espresso_loaded;
    int has_ane_client;
    int has_ane_in_memory_model;
    int has_ane_in_memory_desc;
    int has_ane_request;
    int has_ane_iosurface_obj;
    int has_e5rt_compiler;
    int has_e5rt_stream_exec;
    int client_connected;
    int ane_arch_cores_hint;
} H3AneProbeResult;

H3AneProbeResult h3_probe_ane_runtime(void);

#ifdef __cplusplus
}
#endif
