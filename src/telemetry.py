"""
Telemetria de sistemas Windows + detectores de patologias (loops de repeticao,
integridade SHA-256) para o Artigo 1.

Funciona com `psutil` se disponivel, ou via Win32 API nativa (`ctypes` + `psapi.dll`)
para garantir execucao imediata no Windows sem dependencias extras obrigatorias.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import re
from pathlib import Path


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_process_memory_mb(pid: int | None = None) -> dict[str, float]:
    """Retorna Working Set atual e Peak Working Set em MiB."""
    try:
        import psutil  # type: ignore

        proc = psutil.Process(pid or os.getpid())
        mi = proc.memory_info()
        rss = mi.rss / (1024 * 1024)
        peak = getattr(mi, "peak_wset", mi.rss) / (1024 * 1024)
        return {"rss_mib": round(rss, 2), "peak_rss_mib": round(peak, 2)}
    except Exception:
        pass

    if os.name == "nt":
        try:
            k32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
            k32.OpenProcess.restype = ctypes.c_void_p
            k32.CloseHandle.argtypes = [ctypes.c_void_p]
            psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
            psapi.GetProcessMemoryInfo.restype = ctypes.c_int

            handle = k32.GetCurrentProcess() if pid is None else k32.OpenProcess(0x0400 | 0x0010, False, pid)
            counters = _PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
            if pid is not None and handle:
                k32.CloseHandle(handle)
            if ok:
                return {
                    "rss_mib": round(counters.WorkingSetSize / (1024 * 1024), 2),
                    "peak_rss_mib": round(counters.PeakWorkingSetSize / (1024 * 1024), 2),
                }
        except Exception:
            pass
    return {"rss_mib": 0.0, "peak_rss_mib": 0.0}


def detect_repetition_loop(text: str, ngram_n: int = 8, min_repeats: int = 3) -> bool:
    """Detecta degeneracao em loop se um n-grama de palavras se repetir >= min_repeats vezes."""
    words = re.findall(r"\S+", text.lower())
    if len(words) < ngram_n * min_repeats:
        return False
    counts: dict[tuple[str, ...], int] = {}
    for i in range(len(words) - ngram_n + 1):
        ng = tuple(words[i : i + ngram_n])
        counts[ng] = counts.get(ng, 0) + 1
        if counts[ng] >= min_repeats:
            return True
    return False


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()
