"""latent_pool.py -- Host-CPU-offloaded KV Memory pool for multi-agent fan-in.

Module-level imports are pure stdlib so importing `latent_pool` when
`HIVE_LATENT=off` incurs zero `torch` or `latent.kv` import overhead.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import gc
import os
from typing import Any


VALID_KV_COMPRESS_MODES = ("drop", "drop_layer", "drop_head", "obf", "obf_layer", "obf_head")


def get_kv_compress_mode() -> str:
    """Return validated HIVE_LATENT_KV_COMPRESS mode ('drop', 'drop_layer', 'drop_head', 'obf', 'obf_layer', 'obf_head')."""
    mode = os.environ.get("HIVE_LATENT_KV_COMPRESS", "drop").strip().lower() or "drop"
    if mode not in VALID_KV_COMPRESS_MODES:
        raise ValueError(
            f"Invalid HIVE_LATENT_KV_COMPRESS={mode!r}; expected one of {VALID_KV_COMPRESS_MODES}"
        )
    return mode


def recommended_hot_gpu_slots() -> int:
    """Return recommended hot GPU slot watermark from env or CUDA device VRAM."""
    raw = os.environ.get("HIVE_LATENT_HOT_GPU_SLOTS")
    if raw is not None and raw.strip():
        val = int(raw.strip())
        if val < 0:
            raise ValueError(
                f"Invalid HIVE_LATENT_HOT_GPU_SLOTS={val}; must be >= 0"
            )
        return val

    import torch

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        total_mem = getattr(props, "total_memory", 0)
        if total_mem >= 36 * (1024**3):
            return 4096
        if total_mem >= 22 * (1024**3):
            return 2048
    return 0


def _bridge():
    import latent_bridge

    return latent_bridge


def _kv():
    return _bridge()._kv()


def _move_memory(mem, layer_devices, pos_device):
    """Return a detached copy of `mem` with each layer moved to `layer_devices[i]`."""
    kv = _kv()
    layers = kv.cache_layers(mem.cache)
    if len(layers) != len(layer_devices):
        raise ValueError(
            f"layer_devices length ({len(layer_devices)}) != cache layers ({len(layers)})"
        )
    pairs = [
        (k.detach().to(dev, copy=True), v.detach().to(dev, copy=True))
        for (k, v), dev in zip(layers, layer_devices)
    ]
    pos = mem.pos.detach().to(pos_device, copy=True)
    return kv.Memory(kv.build_cache(pairs), pos, mem.next_pos)


def _normalize_reader_ids(reader_ids):
    """Normalize list[int] or 1D/2D Tensor to a 2D torch.LongTensor of shape [1, L]."""
    import torch

    if reader_ids is None:
        return torch.empty((1, 0), dtype=torch.long)
    if isinstance(reader_ids, torch.Tensor):
        t = reader_ids.detach().to(dtype=torch.long)
        if t.ndim == 0:
            return t.reshape(1, 1)
        if t.ndim == 1:
            return t.unsqueeze(0)
        if t.ndim == 2:
            if t.shape[0] == 0:
                return torch.empty((1, 0), dtype=torch.long)
            if t.shape[0] != 1:
                raise ValueError(
                    f"Expected batch size 1 for reader_ids, got shape {tuple(t.shape)}"
                )
            return t
        raise ValueError(f"Expected 1D or 2D reader_ids tensor, got {t.ndim}D")

    ids_list = [int(x) for x in reader_ids]
    if not ids_list:
        return torch.empty((1, 0), dtype=torch.long)
    return torch.tensor([ids_list], dtype=torch.long)


@dataclass
class _PoolEntry:
    task_id: str
    parent_id: str | None
    mem: Any
    slots: int
    on_cpu: bool
    layer_devices: list
    pos_device: object


class LatentMemoryPool:
    """Stores child agent KV Memories (with optional CPU offloading) and joins them."""

    def __init__(
        self,
        max_total_slots: int = 16384,
        offload_to_cpu: bool = True,
        hot_gpu_slots: int = 0,
    ):
        self.max_total_slots = int(max_total_slots)
        self.offload_to_cpu = bool(offload_to_cpu)
        self.hot_gpu_slots = int(hot_gpu_slots)
        if self.hot_gpu_slots < 0:
            raise ValueError(
                f"Invalid hot_gpu_slots={self.hot_gpu_slots}; must be >= 0"
            )
        self._entries: OrderedDict[str, _PoolEntry] = OrderedDict()

        self.gpu_slots: int = 0
        self.cpu_slots: int = 0
        self.peak_gpu_slots: int = 0
        self.peak_cpu_slots: int = 0

        self.puts: int = 0
        self.joins_performed: int = 0
        self.compressions_performed: int = 0
        self.oom_retries: int = 0
        self.oom_fallbacks: int = 0
        self.releases: int = 0

    def has(self, task_id: str) -> bool:
        """Return True if `task_id` has a stored Memory in the pool."""
        return task_id in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def put(self, task_id: str, mem, parent_id: str | None = None) -> None:
        """Store `mem` under `task_id`, offloading to CPU when configured or over budget."""
        if mem is None or mem.slots == 0:
            return

        if task_id in self._entries:
            self.release(task_id)

        bridge = _bridge()
        kv = bridge._kv()

        layers = kv.cache_layers(mem.cache)
        layer_devices = [k.device for k, _ in layers]
        pos_device = mem.pos.device
        slots = int(mem.slots)

        eff_hot = max(0, min(self.hot_gpu_slots, self.max_total_slots))
        already_on_cpu = bool(layer_devices) and all(
            d.type == "cpu" for d in layer_devices
        )

        if already_on_cpu:
            stored_mem = _move_memory(mem, ["cpu"] * len(layer_devices), "cpu")
            on_cpu = True
        elif eff_hot > 0:
            if slots > eff_hot:
                stored_mem = _move_memory(mem, ["cpu"] * len(layer_devices), "cpu")
                bridge.AgentMemoryBridge.free(mem, empty_cache=False)
                on_cpu = True
            else:
                for existing in self._entries.values():
                    if self.gpu_slots + slots <= eff_hot:
                        break
                    if existing.on_cpu:
                        continue
                    cpu_mem = _move_memory(
                        existing.mem, ["cpu"] * len(existing.layer_devices), "cpu"
                    )
                    bridge.AgentMemoryBridge.free(existing.mem, empty_cache=False)
                    existing.mem = cpu_mem
                    existing.on_cpu = True
                    self.gpu_slots = max(0, self.gpu_slots - existing.slots)
                    self.cpu_slots += existing.slots
                    if self.cpu_slots > self.peak_cpu_slots:
                        self.peak_cpu_slots = self.cpu_slots

                stored_mem = _move_memory(mem, layer_devices, pos_device)
                on_cpu = False
        elif self.offload_to_cpu or (self.gpu_slots + slots > self.max_total_slots):
            stored_mem = _move_memory(mem, ["cpu"] * len(layer_devices), "cpu")
            bridge.AgentMemoryBridge.free(mem, empty_cache=False)
            on_cpu = True
        else:
            stored_mem = _move_memory(mem, layer_devices, pos_device)
            on_cpu = False

        if on_cpu:
            self.cpu_slots += slots
            if self.cpu_slots > self.peak_cpu_slots:
                self.peak_cpu_slots = self.cpu_slots
        else:
            self.gpu_slots += slots
            if self.gpu_slots > self.peak_gpu_slots:
                self.peak_gpu_slots = self.gpu_slots

        self._entries[task_id] = _PoolEntry(
            task_id=task_id,
            parent_id=parent_id,
            mem=stored_mem,
            slots=slots,
            on_cpu=on_cpu,
            layer_devices=layer_devices,
            pos_device=pos_device,
        )
        self.puts += 1

    def _compress_with_reader(
        self,
        model,
        child_mem,
        reader_tensor,
        *,
        effective_cap: int,
        pool_window: int,
        compress_mode: str = "drop",
    ):
        """Compress `child_mem` using reader attention scores (drop or OBF) with tiered OOM recovery."""
        import torch

        bridge = _bridge()
        kv = bridge._kv()
        keep_body = max(0, effective_cap - kv.SINKS)
        use_detailed = compress_mode != "drop"
        gran_map = {
            "drop_layer": ("layer", 0),
            "drop_head": ("head", 0),
            "obf": ("global", None),
            "obf_layer": ("layer", None),
            "obf_head": ("head", None),
        }
        obf_gran, obf_rank = gran_map.get(compress_mode, ("global", None))

        def _score_and_keep(r_tensor):
            if not use_detailed:
                with torch.no_grad(), bridge._adapter_off_ctx(model):
                    scores = kv.reader_scores(model, child_mem, r_tensor)
                idx = kv.pick_top(scores, keep_body, lo=kv.SINKS, pool=pool_window)
                return kv.keep(child_mem, idx)
            # Detailed/OBF path: pooling strictly OFF, SINKS=4 untouched, restamp per-layer/head contiguously.
            with torch.no_grad(), bridge._adapter_off_ctx(model):
                _, head_s = kv.reader_scores_detailed(model, child_mem, r_tensor)
            return kv.keep_obf(
                child_mem,
                head_s,
                keep_body,
                model=model,
                lo=kv.SINKS,
                granularity=obf_gran,
                pca_rank=obf_rank,
                restamp_slots=(obf_gran != "global"),
            )

        oom1 = False
        try:
            return _score_and_keep(reader_tensor)
        except torch.cuda.OutOfMemoryError:
            oom1 = True

        if oom1:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if reader_tensor.shape[1] > 64:
                self.oom_retries += 1
                retry_reader = reader_tensor[:, -64:]
                try:
                    return _score_and_keep(retry_reader)
                except torch.cuda.OutOfMemoryError:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            self.oom_fallbacks += 1
            idx = kv.pick_last(child_mem, keep_body, lo=kv.SINKS)
            return kv.keep(child_mem, idx)

    def get_joined(
        self,
        model,
        task_ids: list[str],
        reader_ids,
        *,
        max_slots_per_child: int = 256,
        pool_window: int = 0,
        compress_mode: str | None = None,
    ):
        """Restore, optionally compress, and join stored Memories for `task_ids`."""
        seen: set[str] = set()
        found_ids: list[str] = []
        for tid in task_ids:
            if tid not in seen and tid in self._entries:
                seen.add(tid)
                found_ids.append(tid)
        if not found_ids:
            return None

        import torch

        bridge = _bridge()
        kv = bridge._kv()
        reader_tensor = _normalize_reader_ids(reader_ids)

        n_children = len(found_ids)
        effective_cap = min(
            max_slots_per_child,
            max(kv.SINKS + 1, self.max_total_slots // max(n_children, 1)),
        )

        eff_compress_mode = get_kv_compress_mode() if compress_mode is None else compress_mode
        if eff_compress_mode not in VALID_KV_COMPRESS_MODES:
            raise ValueError(
                f"Invalid compress_mode={eff_compress_mode!r}; expected one of {VALID_KV_COMPRESS_MODES}"
            )

        children_mems = []
        child_mem = None
        try:
            for tid in found_ids:
                entry = self._entries[tid]
                # Always copy/restore to a fresh detached Memory so pool entries are never mutated.
                child_mem = _move_memory(entry.mem, entry.layer_devices, entry.pos_device)

                if child_mem.slots > effective_cap:
                    keep_body = max(0, effective_cap - kv.SINKS)
                    if reader_tensor.shape[1] == 0:
                        idx = kv.pick_last(child_mem, keep_body, lo=kv.SINKS)
                        compressed = kv.keep(child_mem, idx)
                    else:
                        compressed = self._compress_with_reader(
                            model,
                            child_mem,
                            reader_tensor,
                            effective_cap=effective_cap,
                            pool_window=pool_window,
                            compress_mode=eff_compress_mode,
                        )
                    bridge.AgentMemoryBridge.free(child_mem, empty_cache=False)
                    child_mem = compressed
                    self.compressions_performed += 1

                children_mems.append(child_mem)
                child_mem = None

                transient_gpu = self.gpu_slots + sum(m.slots for m in children_mems)
                if transient_gpu > self.peak_gpu_slots:
                    self.peak_gpu_slots = transient_gpu

            if len(children_mems) == 1:
                joined = children_mems.pop()
            else:
                with torch.no_grad():
                    joined = kv.join_many(model, children_mems)
                self.joins_performed += len(children_mems) - 1
                transient_gpu = (
                    self.gpu_slots
                    + sum(m.slots for m in children_mems)
                    + (joined.slots if joined is not None else 0)
                )
                if transient_gpu > self.peak_gpu_slots:
                    self.peak_gpu_slots = transient_gpu
            return joined
        finally:
            bridge.AgentMemoryBridge.free(child_mem, empty_cache=False)
            for m in children_mems:
                bridge.AgentMemoryBridge.free(m, empty_cache=False)

    def release(self, task_id: str) -> bool:
        """Remove `task_id` from the pool, freeing its Memory and updating slot counts."""
        entry = self._entries.pop(task_id, None)
        if entry is None:
            return False

        _bridge().AgentMemoryBridge.free(entry.mem, empty_cache=False)
        if entry.on_cpu:
            self.cpu_slots = max(0, self.cpu_slots - entry.slots)
        else:
            self.gpu_slots = max(0, self.gpu_slots - entry.slots)
        self.releases += 1
        return True

    def release_children(self, parent_id: str) -> int:
        """Release all entries whose `parent_id` matches `parent_id`."""
        child_ids = [
            tid for tid, entry in self._entries.items() if entry.parent_id == parent_id
        ]
        released = 0
        for tid in child_ids:
            if self.release(tid):
                released += 1
        return released

    def clear(self) -> int:
        """Release all entries and reset slot counters to zero."""
        task_ids = list(self._entries.keys())
        released = 0
        for tid in task_ids:
            if self.release(tid):
                released += 1
        self.gpu_slots = 0
        self.cpu_slots = 0
        return released

    def stats(self) -> dict:
        """Return pool occupancy and operation counters."""
        return {
            "entries": len(self._entries),
            "gpu_slots": self.gpu_slots,
            "cpu_slots": self.cpu_slots,
            "peak_gpu_slots": self.peak_gpu_slots,
            "peak_cpu_slots": self.peak_cpu_slots,
            "puts": self.puts,
            "joins_performed": self.joins_performed,
            "compressions_performed": self.compressions_performed,
            "oom_retries": self.oom_retries,
            "oom_fallbacks": self.oom_fallbacks,
            "releases": self.releases,
        }
