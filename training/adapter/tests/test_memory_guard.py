import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from memory_guard import GIB, MemoryGuard, host_memory, watch_emergency


def runtime(shared=True, existing=1., free=110, total=120):
    cuda = Mock()
    cuda.current_device.return_value = 0
    cuda.get_device_properties.return_value = SimpleNamespace(is_integrated=shared, name="test")
    cuda.mem_get_info.return_value = (free * GIB, total * GIB)
    cuda.memory.get_per_process_memory_fraction.return_value = existing
    cuda.memory_allocated.return_value = 0
    cuda.memory_reserved.return_value = 0
    return SimpleNamespace(cuda=cuda, device=lambda _: SimpleNamespace(index=None))


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.ram = self.enterContext(patch("memory_guard.host_memory", return_value=(120 * GIB, 100 * GIB)))
        self.enterContext(patch("memory_guard.threading.Thread"))

    def test_unified_memory_uses_tighter_pool_and_leaves_headroom(self):
        torch = runtime()
        guard = MemoryGuard(torch, "cuda")
        self.assertEqual(guard.limit, 72 * GIB)
        torch.cuda.memory.set_per_process_memory_fraction.assert_called_once_with(72/120, 0)
        self.assertEqual(MemoryGuard(runtime(free=69), "cuda").limit, 41 * GIB)
        self.assertEqual(MemoryGuard(runtime(existing=0.25), "cuda").limit, 30 * GIB)

    def test_discrete_memory_not_limited_by_host_capacity(self):
        self.ram.return_value = (16 * GIB, 8 * GIB)
        self.assertEqual(MemoryGuard(runtime(False, free=75, total=80), "cuda").limit, 71 * GIB)

    def test_stop_before_loading_and_recheck_after_releasing_cache(self):
        self.ram.return_value = (120 * GIB, 20 * GIB)
        with self.assertRaisesRegex(SystemExit, "RAM available"):
            MemoryGuard(runtime(), "cuda")
        self.ram.return_value = None
        with self.assertRaisesRegex(SystemExit, "Cannot determine"):
            MemoryGuard(runtime(), "cuda")
        self.ram.return_value = (120 * GIB, 90 * GIB)
        torch = runtime()
        guard = MemoryGuard(torch, "cuda")
        self.ram.side_effect = [(120 * GIB, n * GIB) for n in [20, 27, 25, 25]]
        guard.check()
        torch.cuda.empty_cache.assert_called_once()
        with self.assertRaisesRegex(SystemExit, "RAM available"):
            guard.check(2 * GIB)

    def test_batch_split_preserves_accumulated_update(self):
        guard = MemoryGuard(runtime(), "cuda")
        self.assertEqual(guard.plan(8, 60 * GIB, 4 * GIB), 3)
        self.assertEqual(guard.plan(8, 60 * GIB, 4 * GIB, accumulate=True), 2)
        self.assertEqual(guard.plan(7, 60 * GIB, 4 * GIB, accumulate=True), 1)
        self.assertEqual(guard.plan(2, 60 * GIB, 4 * GIB), 2)
        with self.assertRaisesRegex(SystemExit, "fixed storage"):
            guard.plan(1, 73 * GIB, 1)

    def test_new_pressure_reduces_plan_and_keeps_reusable_blocks(self):
        torch = runtime()
        guard = MemoryGuard(torch, "cuda")
        self.ram.return_value = (120 * GIB, 32 * GIB)
        torch.cuda.memory_reserved.return_value = 40 * GIB
        self.assertEqual(guard.plan(8, 40 * GIB, 4 * GIB), 2)

    def test_no_cuda_calls_for_cpu(self):
        torch = runtime()
        guard = MemoryGuard(torch, "cpu")
        self.assertIsNone(guard.limit)
        self.assertFalse(torch.cuda.mock_calls)

    def test_sustained_emergency_exits_only_worker(self):
        self.ram.side_effect = [(120 * GIB, n * GIB) for n in [2, 14, 2, 2, 2]]
        with patch("memory_guard.time.sleep"), patch("memory_guard.os.write"), \
             patch("memory_guard.os._exit", side_effect=SystemExit) as exit_worker:
            with self.assertRaises(SystemExit):
                watch_emergency(24 * GIB)
        self.assertEqual(self.ram.call_count, 5)
        exit_worker.assert_called_once_with(75)

    def test_linux_uses_reclaimable_ram_and_excludes_swap(self):
        sample = "MemTotal: 1000 kB\nMemFree: 10 kB\nMemAvailable: 200 kB\nSwapFree: 5000 kB\n"
        with patch("memory_guard.sys.platform", "linux"), patch.object(Path, "read_text", return_value=sample):
            self.assertEqual(host_memory(), (1000 * 1024, 200 * 1024))

    def test_gb10_linux_uses_memavailable_when_page_cache_is_warm(self):
        torch = runtime(shared=True, free=2, total=120)
        torch.cuda.get_device_properties.return_value = SimpleNamespace(is_integrated=True, name="NVIDIA GB10")
        self.ram.return_value = (120 * GIB, 88 * GIB)
        with patch("memory_guard.sys.platform", "linux"):
            guard = MemoryGuard(torch, "cuda")
        self.assertEqual(guard.limit, 60 * GIB)
