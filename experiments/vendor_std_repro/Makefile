# Standalone repro: vendor NPU .a archives carry HIDDEN copies of libstdc++ internals.
# Same probe.cpp, three link variants; same runner. No SDK, no mediad, no NPU init.
#   make            -> build/ (copy the whole build/ directory to the board)
#   sh build/run_repro.sh   (on the board)
HERE := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
SDK := $(abspath $(HERE)/../..)
CROSS ?= /home/mark/arm-fhva12c-linux-uclibcgnueabihf-b5.3/arm-fhva12c-linux-uclibcgnueabihf-b5/bin/arm-fhva12c-linux-uclibcgnueabihf-
CXX := $(CROSS)g++
READELF := $(CROSS)readelf
MPP ?= /home/mark/nn_release/npu_inference/mpp
VENDOR_SO_SRC ?= $(SDK)/build/release_npu/libHermesII_npu_vendor.so
OUT ?= $(HERE)/build

# Same flags as the SDK (experiments/yolo_bg/Makefile.npu).
CXXFLAGS := -std=c++17 -O2 -g -Wall -fPIC -mcpu=cortex-a7 -mfloat-abi=hard -mfpu=neon-vfpv4
LIBS := -lpthread -lm -ldl

# Same vendor inputs and roots the SDK pulls in.
VENDOR_ARCHIVES := $(wildcard $(MPP)/linux/va12c/lib/npu/*.a) $(MPP)/linux/va12c/lib/libmpi.a
VENDOR_API := FH_SYS_VmmAllocEx64 FH_SYS_VmmAllocEx_Cached64 FH_SYS_VmmFlushCache64 FH_SYS_VmmFreeOne64 TY_CV_SysInit TY_NPU_CreateModelFromPhyMem TY_NPU_CreateTask TY_NPU_ForwardAsync TY_NPU_GetTaskMemSize TY_NPU_Query TY_NPU_ReleaseModel TY_NPU_ReleaseTask TY_NPU_SysExit TY_NPU_SysInit
VENDOR_ROOTS := $(foreach sym,$(VENDOR_API),-Wl,--undefined=$(sym))

LIBS_OUT := $(OUT)/libprobe_plain.so $(OUT)/libprobe_static_vendor.so
# The isolated variant needs our libHermesII_npu_vendor.so; skip it when unavailable
# (e.g. when the vendor rebuilds this repro without our SDK tree).
ifneq ($(wildcard $(VENDOR_SO_SRC) $(OUT)/libHermesII_npu_vendor.so),)
LIBS_OUT += $(OUT)/libprobe_isolated_vendor.so
endif
all: $(OUT)/std_repro $(LIBS_OUT) $(OUT)/run_repro.sh $(OUT)/symbols.txt

$(OUT)/probe.o: $(HERE)/probe.cpp $(HERE)/Makefile
	@mkdir -p $(OUT)
	$(CXX) $(CXXFLAGS) -c $< -o $@
$(OUT)/main.o: $(HERE)/main.cpp $(HERE)/Makefile
	@mkdir -p $(OUT)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Control: no vendor code at all.
$(OUT)/libprobe_plain.so: $(OUT)/probe.o
	$(CXX) -shared -o $@ $< $(LIBS)
# Problem: vendor archives linked straight into the .so (how the SDK was linked before v2.1.0).
$(OUT)/libprobe_static_vendor.so: $(OUT)/probe.o $(VENDOR_ARCHIVES)
	$(CXX) -shared -o $@ $< $(VENDOR_ROOTS) -Wl,--start-group $(VENDOR_ARCHIVES) -Wl,--end-group $(LIBS)
# Fix: vendor code only through the isolated libHermesII_npu_vendor.so (current SDK).
$(OUT)/libHermesII_npu_vendor.so: $(wildcard $(VENDOR_SO_SRC))
	@mkdir -p $(OUT)
	cp $(VENDOR_SO_SRC) $@
$(OUT)/libprobe_isolated_vendor.so: $(OUT)/probe.o $(OUT)/libHermesII_npu_vendor.so
	$(CXX) -shared -o $@ $< $(VENDOR_ROOTS) -Wl,--no-as-needed -L$(OUT) -lHermesII_npu_vendor -Wl,-rpath,'$$ORIGIN' $(LIBS)

$(OUT)/std_repro: $(OUT)/main.o
	$(CXX) -o $@ $< $(LIBS)

$(OUT)/run_repro.sh: $(HERE)/run_repro.sh
	cp $< $@

# Static evidence: how each .so binds num_put<char>::id and the empty-string storage.
# LOCAL / HIDDEN = the .so keeps its own private copy (the problem).
$(OUT)/symbols.txt: $(LIBS_OUT)
	@for f in $(LIBS_OUT); do \
	  echo "== $$(basename $$f)"; \
	  $(READELF) -Ws $$f | grep -E '_ZNSt7num_putIcSt19ostreambuf_iteratorIcSt11char_traitsIcEEE2idE|_S_empty_rep_storage' || echo "   (no definition: resolved from libstdc++.so)"; \
	done > $@
	@cat $@

clean:
	rm -rf $(OUT)
.PHONY: all clean
