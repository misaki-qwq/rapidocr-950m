"""Self-contained ctypes wrapper around rapidocr_cuda_sm50.dll + bundled sm_50 cubin & cuBLAS 12."""

import ctypes
import json
import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
BIN_DIR = ASSETS_DIR / "bin"
MODELS_DIR = ASSETS_DIR / "models"


class COpDesc(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("op", ctypes.c_int32),
        ("n_in", ctypes.c_int32),
        ("in_tids", ctypes.c_int32 * 4),
        ("out_tid", ctypes.c_int32),
        ("w_off", ctypes.c_int64),
        ("b_off", ctypes.c_int64),
        ("i_params", ctypes.c_int32 * 12),
        ("f_params", ctypes.c_float * 4),
    ]


def _pack_op_desc(d: dict) -> COpDesc:
    c = COpDesc()
    c.op = int(d["op"])
    ins = d["in"]
    c.n_in = len(ins)
    for k in range(min(4, len(ins))):
        c.in_tids[k] = int(ins[k])
    c.out_tid = int(d["out"])
    c.w_off = int(d["w_off"])
    c.b_off = int(d["b_off"])
    p = d.get("params", {})
    c.i_params[0] = int(p.get("cin", p.get("in_dim", p.get("num_heads", p.get("dim", 0)))))
    c.i_params[1] = int(p.get("cout", p.get("out_dim", p.get("head_dim", p.get("vocab_size", 0)))))
    c.i_params[2] = int(p.get("kh", 0))
    c.i_params[3] = int(p.get("kw", 0))
    c.i_params[4] = int(p.get("sh", p.get("scale_h", 1)))
    c.i_params[5] = int(p.get("sw", p.get("scale_w", 1)))
    c.i_params[6] = int(p.get("ph", 0))
    c.i_params[7] = int(p.get("pw", 0))
    c.i_params[8] = int(p.get("group", 1))
    c.i_params[9] = int(p.get("act", 0))
    c.i_params[10] = int(p.get("has_res", 0))
    c.i_params[11] = int(p.get("extra", 0))
    c.f_params[0] = float(p.get("eps", p.get("scale", 0.0)))
    return c


class NativeCudaEngine:
    """Low-level self-contained wrapper around bundled rapidocr_cuda_sm50.dll."""

    def __init__(
        self,
        dll_path: Optional[Path] = None,
        cubin_path: Optional[Path] = None,
        use_cuda_graphs: bool = True,
    ):
        self._dll_dir_handle = None
        if BIN_DIR.exists():
            self._dll_dir_handle = os.add_dll_directory(str(BIN_DIR))
            cur_path = os.environ.get("PATH", "")
            if str(BIN_DIR) not in cur_path:
                os.environ["PATH"] = str(BIN_DIR) + os.pathsep + cur_path

        dll_p = dll_path or (BIN_DIR / "rapidocr_cuda_sm50.dll")
        cubin_p = cubin_path or (BIN_DIR / "kernels_sm50.cubin")
        cublas_p = BIN_DIR / "cublas64_12.dll"

        self.dll = ctypes.CDLL(str(dll_p))
        self.dll.r950m_init.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        self.dll.r950m_init.restype = ctypes.c_void_p
        self.dll.r950m_set_graphs.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.dll.r950m_set_graphs.restype = None
        self.dll.r950m_load_model.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(COpDesc),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.dll.r950m_load_model.restype = ctypes.c_void_p
        self.dll.r950m_run_fp32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
        ]
        self.dll.r950m_run_fp32.restype = ctypes.c_int
        self.dll.r950m_free_model.argtypes = [ctypes.c_void_p]
        self.dll.r950m_destroy.argtypes = [ctypes.c_void_p]

        self.ctx = self.dll.r950m_init(
            os.fsencode(cubin_p),
            os.fsencode(cublas_p),
            1 if use_cuda_graphs else 0,
        )
        if not self.ctx:
            raise RuntimeError("r950m_init failed")
        self._models: List[int] = []

    def load_model(self, prefix: Path) -> Tuple[int, dict]:
        ir = json.loads(Path(str(prefix) + ".r950m.json").read_text(encoding="utf-8"))
        bin_p = Path(str(prefix) + ".r950m.bin")
        ops_c = (COpDesc * len(ir["ops"]))(*[_pack_op_desc(op) for op in ir["ops"]])
        h = self.dll.r950m_load_model(
            self.ctx,
            os.fsencode(bin_p),
            ops_c,
            len(ir["ops"]),
            int(ir["num_tensors"]),
            int(ir["input_tid"]),
            int(ir["output_tid"]),
            1 if ir.get("is_rec_argmax", False) else 0,
        )
        if not h:
            raise RuntimeError(f"r950m_load_model failed for {prefix}")
        self._models.append(h)
        return h, ir

    def run_det(self, handle: int, x_nchw: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x_nchw, dtype=np.float32)
        b, c, h, w = x.shape
        out = np.empty((b, 1, h, w), dtype=np.float32)
        os4 = (ctypes.c_int * 4)()
        rc = self.dll.r950m_run_fp32(handle, x.ctypes.data, b, c, h, w, out.ctypes.data, os4)
        if rc != 0:
            raise RuntimeError(f"r950m_run_fp32 (det) failed rc={rc}")
        return out

    def run_cls(self, handle: int, x_nchw: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x_nchw, dtype=np.float32)
        b, c, h, w = x.shape
        out = np.empty((b, 2), dtype=np.float32)
        os4 = (ctypes.c_int * 4)()
        rc = self.dll.r950m_run_fp32(handle, x.ctypes.data, b, c, h, w, out.ctypes.data, os4)
        if rc != 0:
            raise RuntimeError(f"r950m_run_fp32 (cls) failed rc={rc}")
        return out

    def run_rec_argmax(self, handle: int, x_nchw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = np.ascontiguousarray(x_nchw, dtype=np.float32)
        b, c, h, w = x.shape
        max_t = (w + 7) // 8 + 4
        raw = np.empty((b * max_t * 2,), dtype=np.float32)
        os4 = (ctypes.c_int * 4)()
        rc = self.dll.r950m_run_fp32(handle, x.ctypes.data, b, c, h, w, raw.ctypes.data, os4)
        if rc != 0:
            raise RuntimeError(f"r950m_run_fp32 (rec) failed rc={rc}")
        ob, ot = int(os4[0]), int(os4[1])
        m = ob * ot
        idx = np.frombuffer(raw[:m].tobytes(), dtype=np.int32).reshape(ob, ot).copy()
        prob = raw[m : 2 * m].reshape(ob, ot).copy()
        return idx, prob

    def close(self) -> None:
        if getattr(self, "ctx", None):
            for h in self._models:
                self.dll.r950m_free_model(h)
            self._models.clear()
            self.dll.r950m_destroy(self.ctx)
            self.ctx = None
        if getattr(self, "_dll_dir_handle", None) is not None:
            self._dll_dir_handle.close()
            self._dll_dir_handle = None
