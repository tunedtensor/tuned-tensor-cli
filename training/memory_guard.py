"""Per-worker limits. The GPU and host can be the same pool on integrated CUDA."""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

GIB = 1024**3


def host_memory() -> tuple[int, int] | None:
    """Return physical (total, available) bytes. Never count swap as headroom."""
    if sys.platform == "linux":
        try:
            values = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                key, _, value = line.partition(":")
                if key in ("MemTotal", "MemAvailable"):
                    values[key] = int(value.split()[0]) * 1024
            return values["MemTotal"], values["MemAvailable"]
        except (KeyError, ValueError, IndexError, OSError):
            return None
    try:
        import psutil
        memory = psutil.virtual_memory()
        return memory.total, memory.available
    except (ImportError, OSError):
        return None


def report(message: str) -> None:
    print(f"[memory] {message}", file=sys.stderr, flush=True)


def stop(message: str) -> None:
    raise SystemExit(f"[memory] {message} Stopping this worker. Free memory or use a smaller model or sequence.")


def watch_emergency(reserve: int) -> None:
    # Last resort for CPU allocations and non-PyTorch libraries between batches.
    # Never try to serialize another model while the OS is critically low.
    consecutive = 0
    while True:
        time.sleep(0.25)
        ram = host_memory()
        consecutive = consecutive + 1 if ram and ram[1] < reserve // 4 else 0
        if consecutive >= 3:
            try:
                os.write(2, b"[memory] Critical system RAM pressure. Stopping this worker.\n")
            finally:
                os._exit(75)


class MemoryGuard:
    def __init__(self, torch, device):
        self.cuda = torch.cuda if str(device).split(":")[0] == "cuda" else None
        self.limit = None
        self.shared = False
        ram = host_memory()
        if self.cuda:
            self.index = torch.device(device).index
            if self.index is None:
                self.index = self.cuda.current_device()
            props = self.cuda.get_device_properties(self.index)
            self.shared = bool(getattr(props, "is_integrated", False) or "GB10" in props.name)
            if self.shared and not ram:
                stop("Cannot determine available RAM on shared-memory CUDA hardware.")
        # Leave 20% for the desktop on integrated devices (up to 24 GiB).
        self.reserve = min(ram[0] // 5, 24 * GIB) if ram else 0
        if self.cuda and not self.shared:
            self.reserve = min(self.reserve, 4 * GIB)
        if ram:
            self.check()
            report(f"Available RAM {ram[1]/GIB:.2f} GiB, reserve {self.reserve/GIB:.2f} GiB.")
        if self.cuda:
            free, total = self.cuda.mem_get_info(self.index)
            # Keep an additional margin for the CUDA context and non-allocator storage.
            margin = min(total // 20, 4 * GIB)
            limit = free - margin
            if self.shared:
                # On Linux GB10 unified memory, cuMemGetInfo excludes reclaimable page cache;
                # /proc/meminfo MemAvailable (ram[1]) reflects true allocatable unified RAM.
                if sys.platform == "linux" and "GB10" in props.name:
                    limit = ram[1] - margin - self.reserve
                else:
                    limit = min(limit, ram[1] - margin) - self.reserve
            previous = self.cuda.memory.get_per_process_memory_fraction(self.index)
            self.limit = min(limit, int(total * previous))
            if self.limit < 256 * 1024**2:
                stop("Insufficient CUDA headroom after reserving memory.")
            self.cuda.memory.set_per_process_memory_fraction(self.limit / total, self.index)
            report(f"CUDA allocator cap {self.limit/GIB:.2f} GiB (shared RAM: {self.shared}).")
        if self.reserve:
            threading.Thread(target=watch_emergency, args=(self.reserve,), daemon=True).start()

    def check(self, extra_host: int = 0) -> None:
        if not self.reserve:
            return
        ram = host_memory()
        if not ram:
            stop("Lost system memory telemetry.")
        if ram[1] < self.reserve + extra_host:
            if self.cuda and self.shared:
                self.cuda.empty_cache()
                ram = host_memory() or ram
            if ram[1] < self.reserve + extra_host:
                stop(f"Only {ram[1]/GIB:.2f} GiB RAM available, need {(self.reserve+extra_host)/GIB:.2f} GiB.")

    def plan(self, requested: int, fixed: int, per_example: int, *, accumulate=False) -> int:
        """Reduce physical batch size. Accumulating callers must keep the effective batch exact."""
        if requested < 1:
            raise ValueError("Batch size must be positive.")
        self.check()
        ram = host_memory()
        budget = self.limit
        if self.shared and ram:
            # The only additional shared RAM we can spend is what remains
            # above the floor, plus blocks already held by this allocator.
            budget = min(budget, ram[1] - self.reserve + self.cuda.memory_reserved(self.index))
        if budget is None and ram:
            budget = ram[1] - self.reserve + fixed
        if budget is None:
            return requested
        if fixed > budget:
            stop(f"Estimated fixed storage {fixed/GIB:.2f} GiB exceeds {budget/GIB:.2f} GiB budget.")
        # Activations vary with kernels, padding and checkpointing. Try a singleton
        # under the allocator limit when the estimate alone is too conservative.
        batch = min(requested, max(1, (budget - fixed) // max(per_example, 1)))
        if accumulate:
            while requested % batch:
                batch -= 1
        report(f"Estimated peak {(fixed + batch*per_example)/GIB:.2f} GiB. Batch {requested} -> {batch}.")
        return batch

    def model_batch(self, model, requested: int, length: int, *, training=False, accumulate=False,
                    last_token=False, checkpointing=False) -> int:
        config = getattr(model, "config", None) or getattr(getattr(model, "encoder", None), "config", {})
        config = getattr(config, "text_config", None) or config
        cfg = config if isinstance(config, dict) else vars(config)
        width = cfg.get("hidden_size") or cfg.get("width") or 1024
        depth = cfg.get("num_hidden_layers") or cfg.get("depth") or 1
        vocab = cfg.get("vocab_size") or 0
        fixed = sum(p.nbytes for p in model.parameters())
        if self.cuda:
            fixed = max(fixed, self.cuda.memory_allocated(self.index))
        if training:
            # Gradient and two Adam moments, conservatively counted as FP32.
            fixed += sum(12 * p.numel() for p in model.parameters() if p.requires_grad)
        factor = (12 if checkpointing else 64) if training else 6
        activations = length * width * depth * factor
        logits = (1 if last_token else length) * vocab * (12 if training else 8)
        return self.plan(requested, fixed, activations + logits, accumulate=accumulate)
