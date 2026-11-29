"""Deterministic relocalization scheduling tests; no model or GPU required."""
from concurrent.futures import Future
from pathlib import Path
import sys
from unittest import TestCase, main
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from live_hloc import TrackingSession


class RecoveryTests(TestCase):
    def setUp(self):
        self.executor = Mock()
        self.executor.submit.side_effect = lambda *args: Future()
        self.session = TrackingSession(self.executor)
        self.frame = np.zeros((360, 640, 3), dtype=np.uint8)
        self.engine = Mock()

    def update(self):
        return self.session.update(self.frame, self.engine)

    def test_loss_preempts_old_refresh_then_probes_once(self):
        s = self.session
        self.update()
        old = s.pending
        old.set_running_or_notify_cancel()
        token = s.cancelled
        s.active = Mock()
        s.active.advance.return_value = None
        s.last_pose = s.active.pose
        self.assertIsNone(self.update())
        self.assertTrue(token.is_set())
        self.assertEqual(self.executor.submit.call_count, 1)
        old.set_result((s.sequence, Mock()))  # must never publish this stale result
        self.assertIsNone(self.update())
        self.assertEqual(self.executor.submit.call_args.args[-1], 'probe')
        s.pending.set_result(None)
        self.assertIsNone(self.update())
        self.assertEqual(self.executor.submit.call_args.args[-1], 'global')
        self.assertEqual(self.executor.submit.call_args.args[3], s.sequence)
        s.pause()
        self.assertIsNone(self.update())
        self.assertIsNone(self.executor.submit.call_args.args[-1])

    def test_ready_refresh_can_rescue_the_current_frame(self):
        s = self.session
        self.update()
        s.active = Mock()
        s.active.advance.return_value = None
        replacement = Mock()
        replacement.pixels = np.zeros((50, 2))
        candidate = Mock()
        candidate.advance.return_value = replacement
        s.pending.set_result((s.sequence, candidate))
        self.assertIs(self.update(), replacement)
        candidate.advance.assert_called_once()
        self.assertIsNone(self.executor.submit.call_args.args[-1])


if __name__ == '__main__':
    main()
