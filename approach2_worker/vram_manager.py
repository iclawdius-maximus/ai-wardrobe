"""VRAM Residency & Eviction Manager for NVIDIA L4 (24.0 GB GDDR6).

Enforces V2 §5B & §7A hard rules:
  - Peak VRAM must stay <= 21.5 GB (leaving >= 2.5 GB safety headroom).
  - Never load two large DiT / VTON synthesis models on GPU simultaneously.
  - Keep lightweight perception models pinned in CPU RAM when a large DiT runs,
    moving them back to GPU only during pre/post stages.
  - Swap cleanly via `gc.collect()` + `torch.cuda.empty_cache()` + `ipc_collect()`.
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set

from .config import L4_TOTAL_VRAM_GB, MODEL_VRAM_BUDGET_GB, PEAK_VRAM_LIMIT_GB

LARGE_SYNTHESIS_GROUPS: Set[str] = {
    "track1_qwen",
    "track1_flux2_klein",
    "track2_fitdit",
    "track2_catvton",
    "track2_fashn15",
    "vlm_qwen25vl",
}


@dataclass
class ResidencyEntry:
    name: str
    estimated_vram_gb: float
    device: str = "cpu"  # 'cuda' | 'cpu'
    model_obj: Any = None
    last_used_ts: float = field(default_factory=time.time)
    evict_fn: Optional[Callable[[Any], None]] = None
    to_cpu_fn: Optional[Callable[[Any], None]] = None
    to_cuda_fn: Optional[Callable[[Any], None]] = None


class VRAMResidencyManager:
    """Coordinates GPU residency and deterministic eviction under 21.5 GB peak."""

    def __init__(self, peak_limit_gb: float = PEAK_VRAM_LIMIT_GB) -> None:
        self.peak_limit_gb = min(peak_limit_gb, L4_TOTAL_VRAM_GB - 1.5)
        self._entries: Dict[str, ResidencyEntry] = {}
        self.peak_observed_gb: float = 0.0
        self.eviction_history: List[str] = []

    @staticmethod
    def _torch_cuda_available() -> bool:
        try:
            import torch

            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def current_allocated_gb(self) -> float:
        """Returns actual CUDA allocated VRAM if GPU present, else estimated residency sum."""
        if self._torch_cuda_available():
            try:
                import torch

                alloc = torch.cuda.memory_allocated() / (1024 ** 3)
                reserved = torch.cuda.memory_reserved() / (1024 ** 3)
                val = max(alloc, reserved)
                if val > self.peak_observed_gb:
                    self.peak_observed_gb = val
                return round(val, 2)
            except Exception:
                pass
        est = sum(
            e.estimated_vram_gb for e in self._entries.values() if e.device == "cuda"
        )
        if est > self.peak_observed_gb:
            self.peak_observed_gb = est
        return round(est, 2)

    def resident_gpu_groups(self) -> List[str]:
        return [name for name, e in self._entries.items() if e.device == "cuda"]

    def _cuda_gc(self) -> None:
        gc.collect()
        if self._torch_cuda_available():
            try:
                import torch

                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
            except Exception:
                pass

    def offload_to_cpu(self, name: str) -> None:
        """Demote a model group from GPU to CPU RAM (fast reload for perception)."""
        entry = self._entries.get(name)
        if not entry or entry.device != "cuda":
            return
        if entry.to_cpu_fn is not None and entry.model_obj is not None:
            entry.to_cpu_fn(entry.model_obj)
        elif entry.model_obj is not None and hasattr(entry.model_obj, "to"):
            try:
                entry.model_obj.to("cpu")
            except Exception:
                pass
        entry.device = "cpu"
        self.eviction_history.append(f"offload_cpu:{name}")
        self._cuda_gc()

    def evict(self, name: str) -> None:
        """Completely unload a large synthesis model from GPU & CPU RAM."""
        entry = self._entries.pop(name, None)
        if not entry:
            return
        if entry.evict_fn is not None and entry.model_obj is not None:
            entry.evict_fn(entry.model_obj)
        entry.model_obj = None
        self.eviction_history.append(f"evict:{name}")
        self._cuda_gc()

    def evict_all_synthesis(self, keep: Optional[str] = None) -> None:
        """Guarantee no two large synthesis DiTs coexist on the L4."""
        for name in list(self._entries.keys()):
            if name in LARGE_SYNTHESIS_GROUPS and name != keep:
                self.evict(name)

    def prepare_for(self, target_group: str, required_gb: Optional[float] = None) -> None:
        """Make room on GPU before activating `target_group`, enforcing <= peak_limit_gb."""
        need = required_gb if required_gb is not None else MODEL_VRAM_BUDGET_GB.get(target_group, 10.0)
        if need > self.peak_limit_gb:
            raise MemoryError(
                f"Model group '{target_group}' requires {need:.1f} GB > L4 ceiling {self.peak_limit_gb:.1f} GB"
            )

        # Rule 1: Never allow two large synthesis models simultaneously
        if target_group in LARGE_SYNTHESIS_GROUPS:
            self.evict_all_synthesis(keep=target_group)

        # Rule 2: Compute projected VRAM and offload/evict LRU groups until under budget
        def projected_gb() -> float:
            already = sum(
                e.estimated_vram_gb
                for n, e in self._entries.items()
                if e.device == "cuda" and n != target_group
            )
            return already + need

        if projected_gb() > self.peak_limit_gb:
            # First offload perception to CPU RAM (fast <0.3s reload)
            if target_group != "perception" and "perception" in self._entries:
                self.offload_to_cpu("perception")

        # If still over budget, evict remaining GPU groups in LRU order
        while projected_gb() > self.peak_limit_gb:
            candidates = sorted(
                (e for n, e in self._entries.items() if e.device == "cuda" and n != target_group),
                key=lambda x: x.last_used_ts,
            )
            if not candidates:
                break
            victim = candidates[0]
            if victim.name == "perception":
                self.offload_to_cpu(victim.name)
            else:
                self.evict(victim.name)

        self._cuda_gc()

    def acquire(
        self,
        name: str,
        loader_fn: Callable[[], Any],
        *,
        estimated_vram_gb: Optional[float] = None,
        to_cpu_fn: Optional[Callable[[Any], None]] = None,
        to_cuda_fn: Optional[Callable[[Any], None]] = None,
        evict_fn: Optional[Callable[[Any], None]] = None,
    ) -> Any:
        """Load or promote `name` onto GPU while honoring the 21.5 GB peak cap."""
        est = estimated_vram_gb if estimated_vram_gb is not None else MODEL_VRAM_BUDGET_GB.get(name, 10.0)
        self.prepare_for(name, required_gb=est)

        entry = self._entries.get(name)
        if entry is not None and entry.model_obj is not None:
            if entry.device != "cuda":
                if entry.to_cuda_fn is not None:
                    entry.to_cuda_fn(entry.model_obj)
                elif hasattr(entry.model_obj, "to") and self._torch_cuda_available():
                    entry.model_obj.to("cuda")
                entry.device = "cuda"
            entry.last_used_ts = time.time()
            self.current_allocated_gb()
            return entry.model_obj

        model_obj = loader_fn()
        self._entries[name] = ResidencyEntry(
            name=name,
            estimated_vram_gb=est,
            device="cuda",
            model_obj=model_obj,
            last_used_ts=time.time(),
            evict_fn=evict_fn,
            to_cpu_fn=to_cpu_fn,
            to_cuda_fn=to_cuda_fn,
        )
        self.current_allocated_gb()
        return model_obj

    def telemetry(self) -> Dict[str, Any]:
        return {
            "peak_limit_gb": self.peak_limit_gb,
            "current_gb": self.current_allocated_gb(),
            "peak_observed_gb": round(self.peak_observed_gb, 2),
            "resident_gpu": self.resident_gpu_groups(),
            "pinned_cpu": [n for n, e in self._entries.items() if e.device == "cpu"],
            "evictions": len(self.eviction_history),
        }
