ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk
PROJECT_HOME ?= $(error PROJECT_HOME is the repository root; scripts/build_native.py passes it)
PROJECT := native_gemm
CONFIGS += -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_NUM_WARPS=16 -DVX_CFG_ISSUE_WIDTH=4
SRCS := $(PROJECT_HOME)/baselines/vortex_native/driver.cpp
VX_SRCS := $(VORTEX_HOME)/tests/regression/sgemm_tcu_wg_dxa_mcast/kernel.cpp
CXXFLAGS += -DWORKLOAD_GEMM -I$(VORTEX_HOME)/tests/regression/sgemm_tcu_wg_dxa_mcast
KERNEL_LIB := vortex2
HDRS := $(PROJECT_HOME)/baselines/vortex_native/session.h
include ../common.mk
