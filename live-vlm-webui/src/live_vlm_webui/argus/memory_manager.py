"""Dynamic VRAM and memory guard for proactive model throttling and OOM prevention."""

from __future__ import annotations

import gc
import logging
import os
from typing import Any

import psutil

log = logging.getLogger("argus.memory_manager")


class MemoryManager:
    """Monitors GPU VRAM and host RAM to dynamically throttle model loading and prevent OOM."""

    def __init__(self, safety_margin_mb: int | None = None):
        if safety_margin_mb is None:
            safety_margin_mb = int(os.environ.get("ARGUS_VRAM_SAFETY_MARGIN_MB", "1200"))
        self.safety_margin_mb = safety_margin_mb
        self.device_type = self._detect_device()
        log.info(
            f"MemoryManager active on {self.device_type} (Safety margin: {self.safety_margin_mb} MB)"
        )

    def _detect_device(self) -> str:
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass
        return "cpu"

    def get_memory_info(self) -> dict[str, Any]:
        """Query current memory metrics in Megabytes."""
        info = {
            "device": self.device_type,
            "total_mb": 0,
            "used_mb": 0,
            "free_mb": 0,
            "pressure": "normal",
        }

        if self.device_type == "cuda":
            try:
                import torch

                free_bytes, total_bytes = torch.cuda.mem_get_info()
                info["free_mb"] = int(free_bytes / (1024 * 1024))
                info["total_mb"] = int(total_bytes / (1024 * 1024))
                info["used_mb"] = info["total_mb"] - info["free_mb"]
            except Exception as e:
                log.debug(f"CUDA memory query failed: {e}")

        # On Apple Silicon (MPS / unified memory) or CPU, host RAM is the unified pool
        if info["total_mb"] == 0:
            vm = psutil.virtual_memory()
            info["total_mb"] = int(vm.total / (1024 * 1024))
            info["used_mb"] = int(vm.used / (1024 * 1024))
            info["free_mb"] = int(vm.available / (1024 * 1024))

        # Evaluate pressure
        free = info["free_mb"]
        if free < (self.safety_margin_mb * 0.5):
            info["pressure"] = "critical"
        elif free < self.safety_margin_mb:
            info["pressure"] = "high"
        elif free < (self.safety_margin_mb * 1.5):
            info["pressure"] = "moderate"
        else:
            info["pressure"] = "normal"

        return info

    def get_safe_max_loaded(self, default_max: int = 3) -> int:
        """Compute the maximum number of models that can safely remain in memory."""
        info = self.get_memory_info()
        pressure = info["pressure"]

        if pressure == "critical":
            safe_max = 1
        elif pressure == "high":
            safe_max = min(default_max, 2)
        else:
            safe_max = default_max

        return max(1, safe_max)

    def can_load_new_model(self, estimated_model_mb: int = 500) -> bool:
        """Check whether there is sufficient memory headroom to spawn a new model."""
        info = self.get_memory_info()
        return info["free_mb"] >= (estimated_model_mb + self.safety_margin_mb * 0.5)

    def clean_memory_caches(self):
        """Proactively release cached GPU tensors and run Python garbage collection."""
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
        except Exception as e:
            log.debug(f"Memory cache flush failed: {e}")
        log.debug("Flushed tensor and memory caches")
