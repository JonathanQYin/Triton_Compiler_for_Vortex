#pragma once
#include <vortex2.h>
#include <VX_types.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

inline void check(int result) {
  if (result != VX_SUCCESS)
    throw std::runtime_error(vx_result_string(static_cast<vx_result_t>(result)));
}

inline std::vector<char> read_input(const std::string& path, size_t bytes) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file || file.tellg() != std::streampos(bytes))
    throw std::runtime_error("input size mismatch: " + path);
  file.seekg(0);
  std::vector<char> values(bytes);
  if (!file.read(values.data(), bytes)) throw std::runtime_error("read failed: " + path);
  return values;
}

struct Session {
  vx_device_h device = nullptr;
  vx_queue_h queue = nullptr;
  vx_module_h module = nullptr;
  std::vector<vx_buffer_h> buffers;
  std::vector<vx_kernel_h> kernels;
  uint64_t cycles = 0, instructions = 0;

  explicit Session(const char* binary) {
    check(vx_device_open(0, &device));
    vx_queue_info_t info{sizeof(info), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0};
    check(vx_queue_create(device, &info, &queue));
    check(vx_module_load_file(device, binary, &module));
  }

  ~Session() {
    for (auto kernel : kernels) vx_kernel_release(kernel);
    for (auto buffer : buffers) vx_buffer_release(buffer);
    if (module) vx_module_release(module);
    if (queue) vx_queue_release(queue);
    if (device) vx_device_release(device);
  }

  vx_buffer_h allocate(size_t bytes, uint32_t flags, uint64_t& address) {
    vx_buffer_h buffer = nullptr;
    check(vx_buffer_create(device, bytes, flags, &buffer));
    buffers.push_back(buffer);
    check(vx_buffer_address(buffer, &address));
    return buffer;
  }

  void upload(vx_buffer_h buffer, const std::vector<char>& values) {
    vx_event_h event = nullptr;
    check(vx_enqueue_write(queue, buffer, 0, values.data(), values.size(), 0, nullptr, &event));
    check(vx_event_wait_value(event, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(event);
  }

  // Per-launch deltas of free-running counters: {name, MPM class, address}.
  struct Probe { const char* name; uint32_t cls; uint32_t address; uint64_t total; };
  std::vector<Probe> probes = {
    {"tcu_retired_uops", 1, 0xB17, 0}, {"lsu_retired_traces", 1, 0xB15, 0},
    {"dxa_transfers", 16, 0xB03, 0}, {"dxa_gmem_reads", 16, 0xB04, 0},
    {"dxa_lmem_writes", 16, 0xB06, 0}, {"dxa_gmem_latency_cycles", 16, 0xB07, 0},
    {"dxa_noslot_stall_cycles", 16, 0xB08, 0}, {"sched_idle_cycles", 1, 0xB03, 0},
    {"active_warp_cycles", 1, 0xB04, 0}, {"stalled_warp_cycles", 1, 0xB05, 0},
    {"issued_warp_cycles", 1, 0xB06, 0}, {"tcu_dispatch_stall_cycles", 1, 0xB10, 0},
    {"tcu_tbuf_stall_cycles", 11, 0xB03, 0}};

  void measurement() const {
    std::cout << "MEASUREMENT {\"device_cycles\":" << cycles
              << ",\"retired_instructions\":" << instructions;
    for (const auto& probe : probes)
      std::cout << ",\"" << probe.name << "\":" << probe.total;
    std::cout << "}\n";
  }

  void launch(const char* name, vx_launch_info_t info) {
    uint64_t before_cycles = 0, before_instructions = 0;
    std::vector<uint64_t> before(probes.size());
    for (size_t i = 0; i < probes.size(); ++i)
      check(vx_device_mpm_query(device, probes[i].cls, probes[i].address, 0, &before[i]));
    check(vx_device_mpm_query(device, 0, VX_CSR_MCYCLE, 0, &before_cycles));
    check(vx_device_mpm_query(device, 0, VX_CSR_MINSTRET, 0, &before_instructions));
    vx_kernel_h kernel = nullptr;
    check(vx_module_get_kernel(module, name, &kernel));
    kernels.push_back(kernel);
    info.kernel = kernel;
    vx_event_h event = nullptr;
    check(vx_enqueue_launch(queue, &info, 0, nullptr, &event));
    check(vx_event_wait_value(event, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(event);
    uint64_t cycle_count = 0, instruction_count = 0;
    check(vx_device_mpm_query(device, 0, VX_CSR_MCYCLE, 0, &cycle_count));
    check(vx_device_mpm_query(device, 0, VX_CSR_MINSTRET, 0, &instruction_count));
    if (cycle_count < before_cycles || instruction_count < before_instructions)
      throw std::runtime_error("device counters decreased across a launch");
    // Pipeline reset preserves MPM counters; launches need before/after deltas.
    for (size_t i = 0; i < probes.size(); ++i) {
      uint64_t after = 0;
      check(vx_device_mpm_query(device, probes[i].cls, probes[i].address, 0, &after));
      // Core counters (class 1) run freely across launches; the TCU (11) and DXA
      // (16) unit counters restart at every launch, so their value is the delta.
      probes[i].total += probes[i].cls == 1 ? after - before[i] : after;
    }
    cycles += cycle_count - before_cycles;
    instructions += instruction_count - before_instructions;
    std::cout << "STAGE " << name << " cycles=" << cycle_count - before_cycles
              << " total_cycles=" << cycle_count
              << " instructions=" << instruction_count - before_instructions << std::endl;
  }

  void download(vx_buffer_h buffer, const char* path, size_t count) {
    std::vector<float> result(count);
    vx_event_h event = nullptr;
    check(vx_enqueue_read(queue, result.data(), buffer, 0, count * sizeof(float),
                          0, nullptr, &event));
    check(vx_event_wait_value(event, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(event);
    std::ofstream file(path, std::ios::binary);
    if (!file.write(reinterpret_cast<const char*>(result.data()), count * sizeof(float)))
      throw std::runtime_error("output write failed");
  }
};
