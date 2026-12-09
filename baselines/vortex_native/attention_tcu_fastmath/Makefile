ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk
PROJECT_HOME ?= $(error PROJECT_HOME is the repository root; scripts/build_native.py passes it)
PROJECT := native_attention_tcu_fastmath
CONFIGS += -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_NUM_WARPS=16 -DVX_CFG_ISSUE_WIDTH=4
SRC_DIR := $(PROJECT_HOME)/baselines/vortex_native/attention_tcu
SRCS := $(SRC_DIR)/main.cpp
VX_SRCS := $(SRC_DIR)/stages.cpp $(SRC_DIR)/gemm_stage.cpp
CXXFLAGS += -I$(SRC_DIR) -I$(VORTEX_HOME)/tests/regression/sgemm_tcu_wg_dxa_mcast
VX_CFLAGS += -I$(VORTEX_HOME) -DSOFTMAX_POLY_EXP -DSOFTMAX_INLINE_HALF -I$(PROJECT_HOME)/backend/vortex/runtime
VX_HDRS := $(SRC_DIR)/abi.h
HDRS := $(VX_HDRS) $(PROJECT_HOME)/baselines/vortex_native/session.h
KERNEL_LIB := vortex2
include ../common.mk
