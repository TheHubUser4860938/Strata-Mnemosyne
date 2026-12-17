import threading
import time
import unittest

from serve import cpu_coordinator as cc


class TestCpuCoordinator(unittest.TestCase):
    def test_clamp_threads(self):
        self.assertLessEqual(cc.clamp_threads(7), 4)
        self.assertGreaterEqual(cc.clamp_threads(0), 1)
        self.assertLessEqual(cc.clamp_threads(None), 4)

    def test_background_waits_while_active(self):
        c = cc.CpuCoordinator(idle_cooldown_sec=0.05)
        acquired = []
        c.mark_active()

        def bg():
            with c.onnx_slot(foreground=False):
                acquired.append(time.monotonic())

        t = threading.Thread(target=bg)
        t.start()
        time.sleep(0.2)
        self.assertEqual(acquired, [])  # blocked: a turn is active
        c.mark_idle()
        time.sleep(0.01)
        self.assertEqual(acquired, [])  # still in the idle cooldown
        t.join(timeout=2)
        self.assertTrue(acquired)

    def test_foreground_does_not_wait_for_active(self):
        c = cc.CpuCoordinator(idle_cooldown_sec=30)
        c.mark_active()
        with c.onnx_slot(foreground=True):
            pass
        c.mark_idle()

    def test_slots_never_overlap(self):
        c = cc.CpuCoordinator(idle_cooldown_sec=0)
        order = []

        def hold(name):
            with c.onnx_slot(foreground=True):
                order.append((name, "in"))
                time.sleep(0.05)
                order.append((name, "out"))

        ts = [threading.Thread(target=hold, args=(n,)) for n in "ab"]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(order[0][1], "in")
        self.assertEqual(order[1][1], "out")
        self.assertEqual(order[2][1], "in")


if __name__ == "__main__":
    unittest.main()
