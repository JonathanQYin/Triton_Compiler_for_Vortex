import ctypes as C
import os
from pathlib import Path
import socket
import struct
import sys
import time

import numpy as np
from triton.backends.compiler import GPUTarget
from triton.backends.driver import DriverBase

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))
from backend.vortex.lowering import Type
from backend.vortex.runtime.dxa import DxaEncoder

Handle = C.c_void_p
U32, U64 = C.c_uint32, C.c_uint64


class QueueInfo(C.Structure):
    _fields_ = [('struct_size', C.c_size_t), ('next', Handle), ('priority', C.c_int), ('flags', U32)]


class LaunchInfo(C.Structure):
    _fields_ = [('struct_size', C.c_size_t), ('next', Handle), ('kernel', Handle),
                ('args_host', Handle), ('args_size', C.c_size_t), ('ndim', U32),
                ('grid_dim', U32*3), ('block_dim', U32*3), ('lmem_size', U32), ('cluster_dim', U32*3)]


class VortexDriver(DriverBase):
    _opened_processes = set()

    @staticmethod
    def is_active():
        return os.environ.get('TRITON_VORTEX') == '1'

    def get_current_target(self):
        return GPUTarget('vortex', 'rv32', 4)

    def get_active_torch_device(self):
        raise NotImplementedError('the Vortex driver currently accepts CPU NumPy buffers')

    def get_benchmarker(self):
        raise NotImplementedError('use the project runner for device-cycle measurements')

    @staticmethod
    def get_current_device():
        return 0

    @staticmethod
    def get_current_stream(device=None):
        return 0

    def __init__(self):
        super().__init__()
        self.library = None

    def load(self):
        if self.library is not None: return
        if (os.environ.get('TRITON_VORTEX_LOCAL') != '1'
                and socket.gethostname().split('.')[0] not in {f'c0{i}' for i in range(6)}):
            raise RuntimeError('device execution requires c00–c05')
        build = Path(os.environ['TRITON_VORTEX_BUILD'])
        # TRITON_VORTEX_DRIVER=rtlsim selects the Verilator runtime plugin for an RTL
        # cross-check; the timed/functional distinction only exists for SimX.
        backend = os.environ.get('TRITON_VORTEX_DRIVER', 'simx')
        if backend == 'simx':
            functional = '-DSIMX_FUNCTIONAL' in (build/'sw/runtime/simx_rt_config.stamp').read_text()
            requested = os.environ.get('TRITON_VORTEX_SIMULATION', 'timed')
            if functional != (requested == 'functional'):
                raise RuntimeError('requested simulation mode disagrees with the runtime build')
        os.environ['VORTEX_DRIVER'] = backend
        self.library = C.CDLL(str(build/'sw/runtime/libvortex.so'), mode=C.RTLD_GLOBAL)
        pointer = C.POINTER(Handle)
        signatures = {
            'vx_device_open': [U32, pointer],
            'vx_queue_create': [Handle, C.POINTER(QueueInfo), pointer],
            'vx_module_load_bytes': [Handle, Handle, C.c_size_t, pointer],
            'vx_module_get_kernel': [Handle, C.c_char_p, pointer],
            'vx_buffer_create': [Handle, U64, U32, pointer],
            'vx_buffer_address': [Handle, C.POINTER(U64)],
            'vx_enqueue_write': [Handle, Handle, U64, Handle, U64, U32, pointer, pointer],
            'vx_enqueue_read': [Handle, Handle, Handle, U64, U64, U32, pointer, pointer],
            'vx_enqueue_launch': [Handle, C.POINTER(LaunchInfo), U32, pointer, pointer],
            'vx_event_wait_value': [Handle, U64, U64],
            'vx_device_mpm_query': [Handle, U32, U32, U32, C.POINTER(U64)],
            'vx_dcr_write': [Handle, U32, U32],
        }
        for name in ['device', 'queue', 'module', 'kernel', 'buffer', 'event']:
            signatures[f'vx_{name}_release'] = [Handle]
        for name, arguments in signatures.items():
            function = getattr(self.library, name)
            function.argtypes = arguments
            function.restype = C.c_int
        self.library.vx_result_string.argtypes = [C.c_int]
        self.library.vx_result_string.restype = C.c_char_p

    def check(self, result):
        if result:
            raise RuntimeError(self.library.vx_result_string(result).decode())

    def wait(self, event):
        try:
            timeout = int(os.environ.get('TRITON_VORTEX_EVENT_TIMEOUT_NS', '60000000000'))
            self.check(self.library.vx_event_wait_value(event, 1, timeout))
        finally:
            self.library.vx_event_release(event)

    def counter(self, device, address, counter_class=0):
        result = U64()
        self.check(self.library.vx_device_mpm_query(device, counter_class, address, 0, C.byref(result)))
        return result.value

    def launch(self, compiled, grid, arguments):
        if os.getpid() in self._opened_processes:
            raise RuntimeError('this SimX revision requires one device lifetime per process; '
                               'launch the next case in a fresh worker process')
        self.load()
        library = self.library
        metadata = compiled.metadata
        if len(arguments) != len(metadata.abi):
            raise ValueError('runtime argument count does not match compiled ABI')
        grid = tuple(grid)+(1,)*(3-len(grid))
        if len(grid) != 3 or any(int(x) <= 0 for x in grid):
            raise ValueError('grid must contain 1–3 positive dimensions')
        device, queue, module, kernel = Handle(), Handle(), Handle(), Handle()
        buffers, seen = [], {}
        blob = bytearray(metadata.args_size)
        scalar_formats = dict(i1='B', i8='b', i16='h', i32='i', index='i', i64='q', f16='e', f32='f')
        binary = C.create_string_buffer(compiled.kernel)
        started = time.monotonic()
        try:
            self.check(library.vx_device_open(0, C.byref(device)))
            self._opened_processes.add(os.getpid())
            info = QueueInfo(C.sizeof(QueueInfo), None, 1, 0)
            self.check(library.vx_queue_create(device, C.byref(info), C.byref(queue)))
            self.check(library.vx_module_load_bytes(device, binary, len(compiled.kernel), C.byref(module)))
            self.check(library.vx_module_get_kernel(module, metadata.name.encode(), C.byref(kernel)))
            for entry, value in zip(metadata.abi, arguments):
                if not entry['pointer']:
                    struct.pack_into('<'+scalar_formats[entry['type']], blob, entry['offset'], value)
                    continue
                if not isinstance(value, np.ndarray) or not value.flags.c_contiguous:
                    raise ValueError('pointer arguments require contiguous NumPy arrays')
                pointee = Type.parse(entry['type']).pointee
                expected = dict(f16='<f2', f32='<f4', i32='<i4', i64='<i8', i8='i1', i16='<i2')[pointee]
                if value.dtype != np.dtype(expected):
                    raise TypeError(f'buffer dtype {value.dtype} does not match {pointee}')
                key = value.ctypes.data, value.nbytes
                if key not in seen:
                    if any(np.shares_memory(value, array) for _, array in buffers):
                        raise NotImplementedError('partially overlapping pointer views')
                    buffer, address = Handle(), U64()
                    flags = 3 | (8 if metadata.dxa_descriptors else 0)
                    self.check(library.vx_buffer_create(device, value.nbytes, flags, C.byref(buffer)))
                    buffers.append((buffer, value))
                    self.check(library.vx_buffer_address(buffer, C.byref(address)))
                    seen[key] = buffer, address.value
                    event = Handle()
                    self.check(library.vx_enqueue_write(queue, buffer, 0, value.ctypes.data,
                                                       value.nbytes, 0, None, C.byref(event)))
                    self.wait(event)
                struct.pack_into('<Q', blob, entry['offset'], seen[key][1])
            if metadata.dxa_descriptors:
                encoder = DxaEncoder(Path(os.environ['TRITON_VORTEX_BUILD']))
                for descriptor in metadata.dxa_descriptors:
                    array = arguments[descriptor['argument']]
                    address = seen[(array.ctypes.data, array.nbytes)][1]
                    for register, value in encoder.writes(descriptor, address, arguments, array.nbytes):
                        self.check(library.vx_dcr_write(device, register, value))
            packed = C.create_string_buffer(bytes(blob))
            launch = LaunchInfo()
            launch.struct_size = C.sizeof(LaunchInfo)
            launch.kernel = kernel
            launch.args_host = C.cast(packed, Handle)
            launch.args_size = len(blob)
            launch.ndim = 3
            launch.grid_dim[:] = grid
            launch.block_dim[:] = metadata.block_threads, 1, 1
            launch.cluster_dim[:] = 1, 1, 1
            launch.lmem_size = metadata.shared
            before_cycles = self.counter(device, 0xB00)
            before_instructions = self.counter(device, 0xB02)
            before_tcu = self.counter(device, 0xB17, 1)
            probes = dict(lsu_retired_traces=(0xB15, 1), dxa_transfers=(0xB03, 16),
                          dxa_gmem_reads=(0xB04, 16), dxa_lmem_writes=(0xB06, 16),
                          dxa_gmem_latency_cycles=(0xB07, 16), dxa_noslot_stall_cycles=(0xB08, 16),
                          sched_idle_cycles=(0xB03, 1), active_warp_cycles=(0xB04, 1),
                          stalled_warp_cycles=(0xB05, 1), issued_warp_cycles=(0xB06, 1),
                          tcu_dispatch_stall_cycles=(0xB10, 1), tcu_tbuf_stall_cycles=(0xB03, 11))
            before_probes = {key: self.counter(device, *spec) for key, spec in probes.items()}
            event = Handle()
            self.check(library.vx_enqueue_launch(queue, C.byref(launch), 0, None, C.byref(event)))
            self.wait(event)
            cycles = self.counter(device, 0xB00)-before_cycles
            instructions = self.counter(device, 0xB02)-before_instructions
            tcu = self.counter(device, 0xB17, 1)-before_tcu
            measured_probes = {key: self.counter(device, *spec)-before_probes[key]
                               for key, spec in probes.items()}
            for buffer, array in buffers:
                event = Handle()
                self.check(library.vx_enqueue_read(queue, array.ctypes.data, buffer, 0,
                                                  array.nbytes, 0, None, C.byref(event)))
                self.wait(event)
            return dict(device_cycles=cycles, retired_instructions=instructions,
                        tcu_retired_uops=tcu,
                        **measured_probes,
                        driver_wall_time_ms=(time.monotonic()-started)*1000)
        finally:
            for buffer, _ in buffers: library.vx_buffer_release(buffer)
            if kernel: library.vx_kernel_release(kernel)
            if module: library.vx_module_release(module)
            if queue: library.vx_queue_release(queue)
            if device: library.vx_device_release(device)
