# Copyright (C) 2026 Ömer Tarık Banuş
"""Calls the robot library (batch.cu) with Torch tensors, without copying them."""
import ctypes as C
from contextlib import nullcontext

import numpy as np
import torch

P, I = C.c_void_p, C.c_int


class RobotBatch:
    def __init__(self, library, urdf, n, device, seed, settings):
        self.n, self.device = n, torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.handle = None
        self.lib = lib = C.CDLL(str(library))
        if bool(lib.ula_batch_on_gpu()) != self.cuda:
            raise ValueError(f"{library} is not built for {device}")
        lib.ula_batch_create.restype = P
        lib.ula_batch_create.argtypes = [C.c_char_p, I, C.c_ulonglong, C.c_char_p, P, P]
        lib.ula_batch_delete.argtypes = [P]
        lib.ula_batch_start.argtypes = [P] * 7
        lib.ula_batch_control.argtypes = [P, P, I, C.c_float, P, P]
        lib.ula_batch_torque.argtypes = [P] * 5
        lib.ula_batch_sense.argtypes = [P] * 4
        lib.ula_batch_finish.argtypes = [P, P, I] + [P] * 6
        lib.ula_batch_commands.argtypes = [P] * 3
        values = [np.atleast_1d(np.asarray(v, dtype=np.float64)) for v in settings.values()]
        counts = np.array([len(v) for v in values], dtype=np.int32)
        flat = np.concatenate(values)
        with self._device():
            self.handle = lib.ula_batch_create(
                str(urdf).encode(), n, seed, "\n".join(settings).encode(),
                counts.ctypes.data, flat.ctypes.data)
        if not self.handle:
            raise RuntimeError("cannot create the robots, see the message above")

    def _device(self):
        return torch.cuda.device(self.device) if self.cuda else nullcontext()

    def call(self, name, *args):
        """Runs ula_batch_<name> on the current Torch stream."""
        pointers = []
        for a in args:
            if isinstance(a, torch.Tensor):
                if a.device.type != self.device.type or not a.is_contiguous():
                    raise ValueError(f"{name}: tensor on {a.device}, or not contiguous")
                a = a.data_ptr()
            pointers.append(a)
        with self._device():
            stream = torch.cuda.current_stream(self.device).cuda_stream if self.cuda else None
            error = getattr(self.lib, "ula_batch_" + name)(self.handle, *pointers, stream)
        if error:
            raise RuntimeError(f"ula_batch_{name}: CUDA error {error}")

    def close(self):
        if self.handle:
            with self._device():
                self.lib.ula_batch_delete(self.handle)
            self.handle = None
