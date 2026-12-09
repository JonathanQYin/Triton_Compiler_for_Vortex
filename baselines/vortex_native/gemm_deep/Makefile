ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk
PROJECT_HOME ?= $(error PROJECT_HOME is the repository root; scripts/build_native.py passes it)
PROJECT := native_gemm_deep
TILE_KD ?= 64
CONFIGS += -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_NUM_WARPS=16 -DVX_CFG_ISSUE_WIDTH=4
SRCS := $(PROJECT_HOME)/baselines/vortex_native/driver.cpp
VX_SRCS := $(PROJECT_HOME)/baselines/vortex_native/gemm_deep/kernel.cpp
CXXFLAGS += -DWORKLOAD_GEMM -DTILE_KD=$(TILE_KD) -I$(VORTEX_HOME)/tests/regression/sgemm_tcu_wg_dxa_mcast
VX_CFLAGS += -DTILE_KD=$(TILE_KD) -I$(VORTEX_HOME)/tests/regression/sgemm_tcu_wg_dxa_mcast
KERNEL_LIB := vortex2
HDRS := $(PROJECT_HOME)/baselines/vortex_native/session.h
include ../common.mk
