"""Chunking statistics and lightweight Windows/cross-platform RSS memory helper."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import statistics
from collections.abc import Sequence

import numpy as np

from benchqa.chunking.schemas import ChunkRecord, ChunkValidationReport


def get_process_memory_mb() -> dict[str, float | None]:
    """Return current and peak process working-set RSS memory in MB (64-bit Windows safe)."""
    try:

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            ctypes.wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return {
                "rss_mb": round(counters.WorkingSetSize / (1024 * 1024), 2),
                "peak_rss_mb": round(counters.PeakWorkingSetSize / (1024 * 1024), 2),
            }
    except Exception:
        pass
    return {"rss_mb": None, "peak_rss_mb": None}


def get_process_rss_mb() -> float | None:
    """Return current process RSS memory in MB (stdlib only, 64-bit Windows safe)."""
    return get_process_memory_mb()["rss_mb"]


def summarize_chunks(
    chunks: Sequence[ChunkRecord],
    validations: Sequence[ChunkValidationReport],
) -> dict[str, object]:
    """Compute real descriptive statistics over generated chunks and provenance checks."""
    if not chunks:
        return {
            "paper_count": len(validations),
            "total_chunks": 0,
            "avg_chunks_per_paper": 0.0,
            "tokens": {"min": 0, "max": 0, "mean": 0.0, "median": 0.0, "p95": 0.0},
            "all_papers_valid": all(v.valid for v in validations),
        }

    tokens = [c.token_count for c in chunks]
    n_papers = len(validations)
    total_src_chars = sum(v.total_source_chars for v in validations)
    cov_src_chars = sum(v.covered_source_chars for v in validations)
    total_src_paras = sum(v.total_source_paragraphs for v in validations)
    cov_src_paras = sum(v.covered_source_paragraphs for v in validations)
    unique_sections = len({c.section_path for c in chunks})
    total_warnings = sum(len(v.warnings) for v in validations)
    total_errors = sum(len(v.errors) for v in validations)

    return {
        "paper_count": n_papers,
        "total_chunks": len(chunks),
        "avg_chunks_per_paper": round(len(chunks) / n_papers, 2) if n_papers else 0.0,
        "unique_section_paths": unique_sections,
        "tokens": {
            "min": int(min(tokens)),
            "max": int(max(tokens)),
            "mean": round(statistics.fmean(tokens), 2),
            "median": round(statistics.median(tokens), 2),
            "p95": round(float(np.percentile(tokens, 95)), 2),
        },
        "source_char_coverage_ratio": round(
            (cov_src_chars / total_src_chars) if total_src_chars else 1.0, 6
        ),
        "source_paragraph_coverage_ratio": round(
            (cov_src_paras / total_src_paras) if total_src_paras else 1.0, 6
        ),
        "all_papers_valid": all(v.valid for v in validations),
        "validation_error_count": total_errors,
        "validation_warning_count": total_warnings,
    }
