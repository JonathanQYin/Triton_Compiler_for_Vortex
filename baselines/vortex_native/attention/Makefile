ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk
PROJECT_HOME ?= $(error PROJECT_HOME is the repository root; scripts/build_native.py passes it)
PROJECT := native_attention
CONFIGS += -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_NUM_WARPS=16 -DVX_CFG_ISSUE_WIDTH=4
SRCS := $(PROJECT_HOME)/baselines/vortex_native/driver.cpp
VX_SRCS := $(PROJECT_HOME)/baselines/vortex_native/attention/kernel.cpp
CXXFLAGS += -I$(PROJECT_HOME)/baselines/vortex_native/attention
VX_HDRS := $(PROJECT_HOME)/baselines/vortex_native/attention/abi.h
HDRS := $(VX_HDRS) $(PROJECT_HOME)/baselines/vortex_native/session.h
KERNEL_LIB := vortex2
include ../common.mk
