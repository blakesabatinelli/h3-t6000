#import "ane_probe.h"
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <objc/message.h>
#include <dlfcn.h>

H3AneProbeResult h3_probe_ane_runtime(void) {
    H3AneProbeResult r = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

    void *ane_handle = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_LAZY);
    if (ane_handle) {
        r.ane_framework_loaded = 1;
        Class clsClient  = objc_getClass("_ANEClient");
        Class clsInMem   = objc_getClass("_ANEInMemoryModel");
        Class clsDesc    = objc_getClass("_ANEInMemoryModelDescriptor");
        Class clsReq     = objc_getClass("_ANERequest");
        Class clsSurf    = objc_getClass("_ANEIOSurfaceObject");

        r.has_ane_client          = (clsClient != nil);
        r.has_ane_in_memory_model = (clsInMem  != nil);
        r.has_ane_in_memory_desc  = (clsDesc   != nil);
        r.has_ane_request         = (clsReq    != nil);
        r.has_ane_iosurface_obj   = (clsSurf   != nil);

        // Try acquiring the shared _ANEClient singleton safely
        if (clsClient && [clsClient respondsToSelector:NSSelectorFromString(@"sharedConnection")]) {
            id client = ((id (*)(id, SEL))objc_msgSend)(clsClient, NSSelectorFromString(@"sharedConnection"));
            if (client != nil) {
                r.client_connected = 1;
            }
        }
        // Check _ANEDeviceInfo for ANE core count if exposed
        Class clsDevInfo = objc_getClass("_ANEDeviceInfo");
        if (clsDevInfo && [clsDevInfo respondsToSelector:NSSelectorFromString(@"numANECores")]) {
            r.ane_arch_cores_hint = (int)((long (*)(id, SEL))objc_msgSend)(clsDevInfo, NSSelectorFromString(@"numANECores"));
        }
    }

    void *esp_handle = dlopen("/System/Library/PrivateFrameworks/Espresso.framework/Espresso", RTLD_LAZY);
    if (esp_handle) {
        r.espresso_loaded = 1;
        r.has_e5rt_compiler    = (dlsym(esp_handle, "e5rt_e5_compiler_compile") != NULL ||
                                  dlsym(esp_handle, "e5rt_e5_compiler_create") != NULL);
        r.has_e5rt_stream_exec = (dlsym(esp_handle, "e5rt_execution_stream_execute_sync") != NULL);
    }

    return r;
}
