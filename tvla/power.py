"""Power sensors of the boards, read by a process of its own.

Orin NX: INA3221 (VDD_CPU_GPU_CV). Thor: INA3221 (VDD_GPU) and INA238 (VIN).
"""

import contextlib
import multiprocessing as mp
import os
import sys
import time
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np

_REC = np.dtype([("t_ns", np.int64), ("a", np.float64), ("b", np.float64)], align=True)
_RING = 262144


def detect_board():
    hw = []
    for folder in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        name_file = folder / "name"
        if name_file.is_file():
            hw.append((str(folder.resolve()), name_file.read_text().strip()))
    d238 = next((path for path, name in hw if name == "ina238"), None)
    seen = []
    for d3221, name in hw:
        if name != "ina3221":
            continue
        labels = {}
        for ch in (1, 2, 3):
            label_file = Path(d3221) / f"in{ch}_label"
            if label_file.is_file():
                labels[label_file.read_text().strip().upper()] = ch
        seen.extend(labels)
        samples_file = Path(d3221) / "samples"
        if samples_file.is_file():
            val = samples_file.read_text().strip()
            if int(val) != 1:
                print(f"warning: {samples_file}={val} (set to 1 for kHz sampling)", file=sys.stderr)
        if "VDD_GPU" in labels and d238 is not None:
            ch = labels["VDD_GPU"]
            shunt_file = Path(d3221) / f"shunt{ch}_resistor"
            shunt = int(shunt_file.read_text()) if shunt_file.is_file() else 2000
            return {"board": "thor", "rail": "VDD_GPU", "ch": ch, "d3221": d3221, "d238": d238, "shunt": shunt}
        if "VDD_CPU_GPU_CV" in labels:
            ch = labels["VDD_CPU_GPU_CV"]
            return {"board": "orin", "rail": "VDD_CPU_GPU_CV", "ch": ch, "d3221": d3221, "d238": None, "shunt": 0}
    sys.exit(f"no supported INA3221 rail under /sys/class/hwmon (saw {sorted(set(seen))})")


def _worker(shm_name, hw, cpu, meta, stop_evt, err_q):
    """Writes (time, power or current, power or voltage) to a ring buffer"""
    shm = None
    fds = []
    try:
        with contextlib.suppress(OSError):
            os.sched_setaffinity(0, {cpu})
        shm = shared_memory.SharedMemory(name=shm_name)
        ring = np.ndarray((_RING,), dtype=_REC, buffer=shm.buf)
        ch = hw["ch"]
        d3221 = hw["d3221"]
        fd_v = os.open(f"{d3221}/in{ch}_input", os.O_RDONLY)
        a_name = f"in{ch + 3}_input" if hw["board"] == "thor" else f"curr{ch}_input"
        fd_a = os.open(f"{d3221}/{a_name}", os.O_RDONLY)
        fd_b = os.open(f"{hw['d238']}/power1_input", os.O_RDONLY) if hw["d238"] else None
        fds = [fd for fd in (fd_v, fd_a, fd_b) if fd is not None]
        inv_shunt = 1.0 / hw["shunt"] if hw["shunt"] else 0.0
        v_mv = float(int(os.pread(fd_v, 32, 0)))
        seq = 0
        clock = time.monotonic_ns
        while not stop_evt.is_set():
            t0 = clock()
            raw_a = int(os.pread(fd_a, 32, 0))
            if (seq & 255) == 0:
                v_mv = float(int(os.pread(fd_v, 32, 0)))
            if fd_b is not None:
                a = raw_a * inv_shunt * v_mv * 1e-3
                b = int(os.pread(fd_b, 32, 0)) * 1e-6
            else:
                a = float(raw_a)
                b = v_mv
            t_mid = (t0 + clock()) >> 1
            ring[seq % _RING] = (t_mid, a, b)
            seq += 1
            meta[1] = t_mid
            meta[0] = seq
    except BaseException as exc:
        err_q.put_nowait(repr(exc))
    finally:
        for fd in fds:
            os.close(fd)
        if shm is not None:
            shm.close()


def _bins(t, y, edges):
    """Mean of y(t), linear between the samples, in each interval"""
    keep = np.concatenate(([True], np.diff(t) > 0)) if len(t) > 1 else np.ones(len(t), bool)
    t = t[keep]
    y = y[keep]
    if len(t) < 2:
        return np.full(len(edges) - 1, float(y[0]) if len(y) else 0.0)
    dt = np.diff(t)
    ec = np.clip(edges, t[0], t[-1])
    cum = np.concatenate(([0.0], np.cumsum(0.5 * (y[:-1] + y[1:]) * dt)))
    idx = np.clip(np.searchsorted(t, ec, side="right") - 1, 0, len(t) - 2)
    dx = ec - t[idx]
    vals = cum[idx] + 0.5 * (2.0 * y[idx] + (y[idx + 1] - y[idx]) * dx / dt[idx]) * dx
    return np.diff(vals) / np.diff(edges)


class PowerSampler:
    def __init__(self):
        self.hw = detect_board()
        self.board = self.hw["board"]
        self._ctx = mp.get_context("spawn")

    def _wait(self, slot, target, timeout_s):
        deadline = time.monotonic() + timeout_s
        while self._meta[slot] < target:
            if not self._err.empty():
                raise RuntimeError(self._err.get_nowait())
            if time.monotonic() > deadline:
                raise TimeoutError("power sampler timed out")
            time.sleep(0.0005)

    def __enter__(self):
        self._shm = shared_memory.SharedMemory(create=True, size=_RING * _REC.itemsize)
        self._ring = np.ndarray((_RING,), dtype=_REC, buffer=self._shm.buf)
        self._ring[:] = 0
        self._meta = self._ctx.Array("q", 2, lock=False)
        self._stop = self._ctx.Event()
        self._err = self._ctx.Queue()
        cpu = max(0, (os.cpu_count() or 1) - 1)
        args = (self._shm.name, self.hw, cpu, self._meta, self._stop, self._err)
        self._proc = self._ctx.Process(target=_worker, args=args, daemon=True)
        self._proc.start()
        try:
            self._wait(0, 8, 5.0)
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._proc.join(timeout=3.0)
        if self._proc.is_alive():
            self._proc.terminate()
        self._shm.close()
        self._shm.unlink()

    def window(self, t0_ns, t1_ns):
        """Trace and energy between two times"""
        pad = 3_000_000
        self._wait(1, t1_ns + pad, 3.0)
        seq = int(self._meta[0])
        dur_s = (t1_ns - t0_ns) * 1e-9
        est = int((dur_s + 0.5) * 5000) + 512
        take = min(seq if seq < _RING else _RING - 64, est)
        lo = (seq - take) % _RING
        hi = seq % _RING
        snap = self._ring[lo:hi].copy() if lo < hi else np.concatenate((self._ring[lo:], self._ring[:hi]))
        t = snap["t_ns"]
        start = max(0, int(np.searchsorted(t, t0_ns - pad)) - 1)
        end = min(len(t), int(np.searchsorted(t, t1_ns + pad, "right")) + 1)
        sl = snap[start:end]
        ts = sl["t_ns"].astype(np.float64)
        a = sl["a"]
        b = sl["b"]
        inside = (ts >= t0_ns) & (ts <= t1_ns)
        if self.board == "thor":
            edges = np.linspace(float(t0_ns), float(t1_ns), 121)
            gw = _bins(ts, a, edges)
            vw = _bins(ts, b, edges)
            return {
                "gpu_w": gw.astype(np.float32),
                "vin_w": vw.astype(np.float32),
                "gpu_energy_mj": float(gw.sum() * dur_s / 120.0 * 1e3),
                "vin_energy_mj": float(vw.sum() * dur_s / 120.0 * 1e3),
                "dur_ms": dur_s * 1e3,
                "n_samples": int(inside.sum()),
            }
        edges = np.linspace(float(t0_ns), float(t1_ns), 129)
        wf = _bins(ts, a, edges)
        v_mean = float(b[inside].mean() if inside.any() else b.mean())
        mean_mw = float(wf.mean()) * v_mean * 1e-3
        return {
            "mean_mw": mean_mw,
            "energy_mj": mean_mw * dur_s,
            "waveform_ma": wf.astype(np.float32),
            "n_samples": int(inside.sum()),
        }
