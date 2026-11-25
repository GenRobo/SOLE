"""TensorRT engines for the exported graphs, torch-free (tensorrt + cuda-python, or the CUDA runtime through ctypes):
built from the ONNX file on first use and cached beside it (``<graph>[_fp16].engine``; an engine only runs on the GPU
and TensorRT version that built it, so build on the robot). Same call as an onnxruntime session: ``run(None, feeds) ->
outputs``. Runs on TensorRT 10 (JetPack 6) and 8.5 (JetPack 5.1, the G1's Orin NX image: no cuda-python there)."""

from __future__ import annotations

import ctypes
import json
import os

import numpy as np
import tensorrt as trt


class _CtypesCudart:
    """The few CUDA runtime calls used here, in cuda-python's (error, value) style, from libcudart through ctypes."""

    class cudaMemcpyKind:
        cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost = 1, 2

    def __init__(self):
        for name in ("libcudart.so", "/usr/local/cuda/lib64/libcudart.so"):
            try:
                self.lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        else:
            raise ImportError("neither cuda-python nor libcudart.so found")
        self.lib.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]

    def cudaStreamCreate(self):
        s = ctypes.c_void_p()
        return self.lib.cudaStreamCreate(ctypes.byref(s)), s.value

    def cudaMalloc(self, n: int):
        p = ctypes.c_void_p()
        return self.lib.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(n)), p.value

    def cudaMemcpyAsync(self, dst, src, n: int, kind: int, stream):
        return (self.lib.cudaMemcpyAsync(dst, src, n, kind, stream),)

    def cudaStreamSynchronize(self, stream):
        return (self.lib.cudaStreamSynchronize(ctypes.c_void_p(stream)),)


try:
    from cuda.bindings import runtime as cudart
except ImportError:  # cuda-python < 12.6
    try:
        from cuda import cudart
    except ImportError:
        cudart = _CtypesCudart()


def _nptype(dt) -> type:
    """trt.nptype without its np.bool (TensorRT 8.5's breaks on numpy >= 1.24, where that alias is gone)."""
    m = {trt.float32: np.float32, trt.float16: np.float16, trt.int32: np.int32, trt.int8: np.int8, trt.bool: np.bool_}
    return m[dt] if dt in m else trt.nptype(dt)


def _ck(r):
    if int(r[0]) != 0:
        raise RuntimeError(f"CUDA error {r[0]}")
    return r[1] if len(r) == 2 else None


class TrtGraph:
    def __init__(self, onnx_path: str, precision: str = "tf32", workspace_mb: int = 1024):
        """``precision``: fp32 (strict), tf32 (TensorRT's default on Ampere and later: fp32 with 10-bit-mantissa
        convolutions), bf16 (the precision the encoder ran at in training) or fp16 (breaks the policy: its input
        normalizers make activations too large)."""
        log = trt.Logger(trt.Logger.WARNING)
        eng = onnx_path.replace(".onnx", f"_{precision}.engine")
        # beside the engine: the ONNX graph's output order (an engine lists its tensors in its own order) and the ONNX
        # file it was built from, by size and mtime (the G1's clock reads 1970, so comparing file times would rebuild on
        # every start)
        side = eng + ".json"
        st = os.stat(onnx_path)
        src = {"onnx_size": st.st_size, "onnx_mtime": st.st_mtime}
        built = json.load(open(side)) if os.path.exists(side) else {}
        if not os.path.exists(eng) or any(built.get(k) != v for k, v in src.items()):
            builder = trt.Builder(log)
            explicit = int(trt.__version__.split(".")[0]) < 10  # TensorRT 10 made explicit batch the only mode
            net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH) if explicit else 0)
            parser = trt.OnnxParser(net, log)
            if not parser.parse(open(onnx_path, "rb").read()):
                raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
            cfg = builder.create_builder_config()
            cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb << 20)
            if precision == "fp32":
                cfg.clear_flag(trt.BuilderFlag.TF32)
            elif precision in ("bf16", "fp16"):
                # TensorRT 10 (JetPack 6; 8.5 has fp16 only); TensorRT 11 dropped these for strong typing
                flag = getattr(trt.BuilderFlag, precision.upper(), None)
                assert flag is not None, f"TensorRT {trt.__version__} has no {precision} builder flag"
                cfg.set_flag(flag)
            ser = builder.build_serialized_network(net, cfg)
            if ser is None:
                raise RuntimeError(f"TensorRT could not build {onnx_path}")
            open(eng, "wb").write(ser)
            built = dict(src, outputs=[net.get_output(i).name for i in range(net.num_outputs)])
            json.dump(built, open(side, "w"))
        self.engine = trt.Runtime(log).deserialize_cuda_engine(open(eng, "rb").read())
        self.ctx = self.engine.create_execution_context()
        self.stream = _ck(cudart.cudaStreamCreate())
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = built["outputs"]  # the ONNX graph's order (in the engine's, the policy returns (qloc, action))
        assert sorted(self.outputs) == sorted(
            n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT
        )
        self.host, self.dev = {}, {}
        for n in names:
            self.host[n] = np.zeros(tuple(self.engine.get_tensor_shape(n)), _nptype(self.engine.get_tensor_dtype(n)))
            self.dev[n] = _ck(cudart.cudaMalloc(max(self.host[n].nbytes, 1)))
            self.ctx.set_tensor_address(n, self.dev[n])

    def run(self, _, feeds: dict) -> list[np.ndarray]:
        h2d, d2h = cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost
        for n in self.inputs:
            # numpy would broadcast a smaller array in silently (onnxruntime refuses)
            if np.shape(feeds[n]) != self.host[n].shape:
                raise ValueError(f"{n}: shape {np.shape(feeds[n])}, the engine takes {self.host[n].shape}")
            self.host[n][...] = feeds[n]
            _ck(cudart.cudaMemcpyAsync(self.dev[n], self.host[n].ctypes.data, self.host[n].nbytes, h2d, self.stream))
        if not self.ctx.execute_async_v3(self.stream):
            raise RuntimeError("TensorRT execution failed")
        for n in self.outputs:
            _ck(cudart.cudaMemcpyAsync(self.host[n].ctypes.data, self.dev[n], self.host[n].nbytes, d2h, self.stream))
        _ck(cudart.cudaStreamSynchronize(self.stream))
        return [self.host[n].copy() for n in self.outputs]
