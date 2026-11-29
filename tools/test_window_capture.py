"""Windows desktop smoke test: an opaque black window covers a white target."""
import ctypes as ct
from ctypes import wintypes as wt
from pathlib import Path
import runpy
import sys
import unittest


@unittest.skipUnless(sys.platform == 'win32', 'requires a Windows desktop')
class CaptureTest(unittest.TestCase):
    def test_covered_client(self):
        import cv2
        import numpy as np

        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root))
        module = runpy.run_path(str(root / 'point_cloud_live.pyw'),
                                init_globals={'cv2': cv2, 'np': np})
        user = module['USER32']
        user.SetProcessDpiAwarenessContext(ct.c_void_p(-4))  # match the viewer's physical pixel coordinates
        user.CreateWindowExW.argtypes = [wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD,
                                         ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                                         wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID]
        user.CreateWindowExW.restype = wt.HWND
        user.DestroyWindow.argtypes = [wt.HWND]
        user.UpdateWindow.argtypes = [wt.HWND]
        user.GetWindow.argtypes = [wt.HWND, wt.UINT]
        user.GetWindow.restype = wt.HWND
        user.GetWindowRect.argtypes = [wt.HWND, ct.POINTER(wt.RECT)]

        def rectangle(style, topmost=False):
            # STATIC SS_WHITERECT / SS_BLACKRECT, visible popup without focus.
            hwnd = user.CreateWindowExW(0x08000080 | (8 if topmost else 0), 'STATIC', '',
                                        0x90000000 | style, 50, 50, 160, 90,
                                        None, None, None, None)
            self.assertTrue(hwnd)
            self.addCleanup(user.DestroyWindow, hwnd)
            user.UpdateWindow(hwnd)
            return hwnd

        target = rectangle(6)
        overlay = rectangle(5, topmost=True)  # SS_GRAYRECT, theme-dependent gray
        bounds = []
        for hwnd in (target, overlay):
            rect = wt.RECT()
            self.assertTrue(user.GetWindowRect(hwnd, ct.byref(rect)))
            bounds.append((rect.left, rect.top, rect.right, rect.bottom))
        self.assertEqual(*bounds)
        above = target
        while above and above != overlay:
            above = user.GetWindow(above, 3)  # GW_HWNDPREV
        self.assertEqual(above, overlay)
        size, status = module['client_size'](target)
        self.assertEqual((size, status), ((160, 90), ''))
        from window_capture import WindowCapture
        capture = WindowCapture()
        self.addCleanup(capture.close)
        frame = capture.grab(target, size)
        self.assertEqual(frame.shape, (90, 160, 3))
        self.assertTrue((frame == 255).all())
        overlay_frame = capture.grab(overlay, size)
        self.assertFalse(np.array_equal(overlay_frame, frame))


if __name__ == '__main__':
    unittest.main()
