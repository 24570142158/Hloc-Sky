"""HWND-scoped Windows Graphics Capture; no desktop pixels or foreground switching."""
import ctypes as ct
from ctypes import wintypes as wt
from threading import Condition

import cv2
from windows_capture import WindowsCapture


user = ct.WinDLL('user32', use_last_error=True)
dwm = ct.WinDLL('dwmapi')
user.GetClientRect.argtypes = [wt.HWND, ct.POINTER(wt.RECT)]
user.ClientToScreen.argtypes = [wt.HWND, ct.POINTER(wt.POINT)]
user.GetWindowRect.argtypes = [wt.HWND, ct.POINTER(wt.RECT)]
dwm.DwmGetWindowAttribute.argtypes = [wt.HWND, wt.DWORD, ct.c_void_p, wt.DWORD]


def client_pixels(hwnd, frame):
    height, width = frame.shape[:2]
    rect, origin = wt.RECT(), wt.POINT()
    if not user.GetClientRect(hwnd, ct.byref(rect)) or not user.ClientToScreen(hwnd, ct.byref(origin)):
        raise RuntimeError('无法读取目标客户区')
    w, h = rect.right, rect.bottom
    if (w, h) == (width, height):
        return frame
    extended, outer = wt.RECT(), wt.RECT()
    # WGC normally excludes invisible resize margins; compare actual texture dimensions.
    for ok, bounds in ((dwm.DwmGetWindowAttribute(hwnd, 9, ct.byref(extended), ct.sizeof(extended)) == 0, extended),
                       (user.GetWindowRect(hwnd, ct.byref(outer)), outer)):
        x, y = origin.x - bounds.left, origin.y - bounds.top
        if (ok and (width, height) == (bounds.right - bounds.left, bounds.bottom - bounds.top)
                and 0 <= x <= width - w and 0 <= y <= height - h and w > 0 and h > 0):
            return frame[y:y+h, x:x+w]
    raise RuntimeError('正在等待与客户区尺寸一致的新帧')


class WindowCapture:
    def __init__(self):
        self.control = None
        self.hwnd = None

    def close(self):
        control, self.control = self.control, None
        self.hwnd = None
        if control is not None and not control.is_finished():
            control.stop()

    def _start(self, hwnd):
        api = WindowsCapture(window_hwnd=hwnd, cursor_capture=False)
        condition = self.condition = Condition()
        self.latest = None
        self.closed = False

        @api.event
        def on_frame_arrived(frame, _control):
            try:
                rgb = cv2.cvtColor(client_pixels(hwnd, frame.frame_buffer), cv2.COLOR_BGRA2RGB)
                result = rgb if rgb.any() else RuntimeError('目标窗口返回黑帧')
            except Exception as exc:
                result = RuntimeError(str(exc))
            with condition:
                self.latest = result
                condition.notify()

        @api.event
        def on_closed():
            with condition:
                self.closed = True
                condition.notify()

        self.control = api.start_free_threaded()
        self.hwnd = hwnd

    def grab(self, hwnd, size):
        if self.hwnd != hwnd:
            self.close()
            self._start(hwnd)
        with self.condition:
            if not self.condition.wait_for(lambda: self.latest is not None or self.closed, timeout=0.5):
                raise RuntimeError('等待目标窗口输出新帧')
            if self.closed:
                raise RuntimeError('目标窗口采集已结束，请重新开始截取')
            frame, self.latest = self.latest, None
        if isinstance(frame, Exception):
            raise frame
        if frame.shape[1::-1] != size:
            raise RuntimeError('正在等待窗口调整大小')
        return frame
