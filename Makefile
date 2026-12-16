CC       = clang
CXX      = clang++
METAL    = xcrun -sdk macosx metal
METALLIB = xcrun -sdk macosx metallib

CFLAGS      = -O3 -mcpu=apple-m1 -Wall -Wextra -std=c11 -D_DARWIN_C_SOURCE -DACCELERATE_NEW_LAPACK -Isrc
OBJCXXFLAGS = -O3 -mcpu=apple-m1 -Wall -Wextra -std=c++20 -fobjc-arc -DACCELERATE_NEW_LAPACK -Isrc
METALFLAGS  = -std=metal3.2 -O3 -ffast-math

LDFLAGS  = -framework Metal -framework MetalPerformanceShaders -framework Foundation -framework Accelerate -framework IOSurface -lpthread

BUILD_DIR = build
BIN_M1    = $(BUILD_DIR)/h3_m1_bench
BIN_M2    = $(BUILD_DIR)/h3_m2_block_test
BIN_ANE   = $(BUILD_DIR)/h3_ane_spike
BIN_H3    = $(BUILD_DIR)/h3_t6000
BIN_ENC   = $(BUILD_DIR)/h3_qwen3_enc
BIN_VAE   = $(BUILD_DIR)/h3_vae_dec
BIN_HOLO  = $(BUILD_DIR)/h3_holobit_bench
BIN_QUAD  = $(BUILD_DIR)/h3_quadfabric_bench
BIN_PACK  = $(BUILD_DIR)/h3_pack_holobit
BIN_UP    = $(BUILD_DIR)/h3_upscale
MLIB      = $(BUILD_DIR)/h3_kernels.metallib
MLIB_HOLO = $(BUILD_DIR)/h3_holobit_metal.metallib

METAL_SRCS = \
	src/kernels/bench_gate.metal \
	src/kernels/h3_w4_orbit_mma.metal \
	src/kernels/h3_rmsnorm_hadamard.metal \
	src/kernels/h3_nope32_flash_attn.metal \
	src/kernels/h3_chunked_swiglu.metal \
	src/kernels/h3_ane_bridge.metal \
	src/kernels/qwen3_gqa.metal \
	src/kernels/h3_vae_vit.metal \
	src/kernels/h3_holobit_metal.metal \
	src/kernels/h3_span_vsr.metal

AIR_OBJS = $(patsubst src/kernels/%.metal,$(BUILD_DIR)/%.air,$(METAL_SRCS))

.PHONY: all clean run run-m1 run-m2 run-ane

all: $(BIN_M1) $(BIN_M2) $(BIN_ANE) $(BIN_H3) $(BIN_ENC) $(BIN_VAE) $(BIN_PACK) $(BIN_UP) $(MLIB)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.air: src/kernels/%.metal | $(BUILD_DIR)
	$(METAL) $(METALFLAGS) -c $< -o $@

$(MLIB): $(AIR_OBJS)
	$(METALLIB) $(AIR_OBJS) -o $@

$(BUILD_DIR)/amx_kernels.o: src/amx_kernels.S | $(BUILD_DIR)
	$(CC) -O3 -mcpu=apple-m1 -c $< -o $@

$(BUILD_DIR)/amx_worker.o: src/amx_worker.c src/amx_worker.h src/h3_common.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/adaln_cheb.o: src/adaln_cheb.c src/adaln_cheb.h src/h3_common.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/dit_scheduler.o: src/dit_scheduler.c src/dit_scheduler.h src/h3_common.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/io_ring.o: src/io_ring.mm src/io_ring.h src/h3_common.h | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(BUILD_DIR)/ane_probe.o: src/ane_probe.mm src/ane_probe.h src/h3_common.h | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(BUILD_DIR)/ane_worker.o: src/ane_worker.mm src/ane_worker.h src/h3_common.h | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(BUILD_DIR)/h3_block.o: src/h3_block.mm src/h3_block.h src/h3bt_format.h src/adaln_cheb.h src/amx_worker.h src/ane_worker.h src/h3_common.h | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(BUILD_DIR)/main_m1.o: src/main_m1.mm src/h3_common.h src/amx_worker.h src/io_ring.h src/ane_probe.h | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(BUILD_DIR)/main_m2.o: src/main_m2.mm src/h3_common.h src/amx_worker.h src/adaln_cheb.h src/h3_block.h | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(BUILD_DIR)/main_ane_spike.o: src/main_ane_spike.mm src/ane_worker.h src/amx_worker.h src/h3_common.h | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(BUILD_DIR)/h3_runner.o: src/h3_runner.mm src/h3m1_format.h src/h3bt_format.h src/dit_scheduler.h src/h3_block.h src/adaln_cheb.h src/h3_common.h | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(BUILD_DIR)/qwen3vl_stream.o: src/qwen3vl_stream.mm src/h3enc_format.h src/h3m1_format.h src/h3_common.h | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(BUILD_DIR)/h3_vae_dec.o: src/h3_vae_dec.mm src/amx_worker.h src/ane_worker.h src/h3_common.h | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(BIN_M1): $(BUILD_DIR)/amx_kernels.o $(BUILD_DIR)/amx_worker.o $(BUILD_DIR)/io_ring.o $(BUILD_DIR)/ane_probe.o $(BUILD_DIR)/main_m1.o
	$(CXX) $^ $(LDFLAGS) -o $@

$(BIN_M2): $(BUILD_DIR)/amx_kernels.o $(BUILD_DIR)/amx_worker.o $(BUILD_DIR)/adaln_cheb.o $(BUILD_DIR)/ane_worker.o $(BUILD_DIR)/h3_block.o $(BUILD_DIR)/main_m2.o
	$(CXX) $^ $(LDFLAGS) -o $@

$(BIN_ANE): $(BUILD_DIR)/ane_worker.o $(BUILD_DIR)/amx_kernels.o $(BUILD_DIR)/amx_worker.o $(BUILD_DIR)/main_ane_spike.o
	$(CXX) $^ $(LDFLAGS) -o $@

$(BIN_H3): $(BUILD_DIR)/amx_kernels.o $(BUILD_DIR)/amx_worker.o $(BUILD_DIR)/adaln_cheb.o $(BUILD_DIR)/ane_worker.o $(BUILD_DIR)/dit_scheduler.o $(BUILD_DIR)/h3_block.o $(BUILD_DIR)/h3_runner.o
	$(CXX) $^ $(LDFLAGS) -o $@

$(BIN_ENC): $(BUILD_DIR)/qwen3vl_stream.o
	$(CXX) $^ $(LDFLAGS) -o $@

$(BIN_VAE): $(BUILD_DIR)/amx_kernels.o $(BUILD_DIR)/amx_worker.o $(BUILD_DIR)/ane_worker.o $(BUILD_DIR)/h3_vae_dec.o
	$(CXX) $^ $(LDFLAGS) -o $@

$(MLIB_HOLO): $(BUILD_DIR)/h3_holobit_metal.air
	$(METALLIB) $< -o $@

$(BUILD_DIR)/main_holobit_metal.o: src/main_holobit_metal.mm | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(BUILD_DIR)/main_quadfabric_bench.o: src/main_quadfabric_bench.mm src/amx_worker.h | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(BIN_HOLO): $(BUILD_DIR)/main_holobit_metal.o $(MLIB_HOLO)
	$(CXX) $(BUILD_DIR)/main_holobit_metal.o $(LDFLAGS) -o $@

$(BIN_QUAD): $(BUILD_DIR)/amx_kernels.o $(BUILD_DIR)/amx_worker.o $(BUILD_DIR)/main_quadfabric_bench.o $(MLIB_HOLO)
	$(CXX) $(BUILD_DIR)/amx_kernels.o $(BUILD_DIR)/amx_worker.o $(BUILD_DIR)/main_quadfabric_bench.o $(LDFLAGS) -o $@

$(BUILD_DIR)/main_pack_holobit.o: src/main_pack_holobit.mm src/h3m1_format.h src/h3bt_format.h src/h3_common.h | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(BIN_PACK): $(BUILD_DIR)/main_pack_holobit.o $(MLIB) $(MLIB_HOLO)
	$(CXX) $(BUILD_DIR)/main_pack_holobit.o $(LDFLAGS) -o $@

$(BUILD_DIR)/h3_upscale_metal.o: src/h3_upscale_metal.mm | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(BIN_UP): $(BUILD_DIR)/h3_upscale_metal.o $(MLIB)
	$(CXX) $(BUILD_DIR)/h3_upscale_metal.o $(LDFLAGS) -o $@

run: run-m2

run-m1: $(BIN_M1) $(MLIB)
	./$(BIN_M1) $(MLIB)

run-m2: $(BIN_M2) $(MLIB)
	./$(BIN_M2) $(MLIB)

run-ane: $(BIN_ANE) $(MLIB)
	./$(BIN_ANE) $(MLIB)

clean:
	rm -rf $(BUILD_DIR)
