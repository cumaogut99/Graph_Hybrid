"""
Wiring of the frameless window's native frame, with the Windows API faked
(the tests run on any platform; the Windows behaviour itself is not run).
"""

import ctypes
import logging
import time
import types
from ctypes import wintypes

import pytest
from PyQt5.QtWidgets import QMainWindow

import src.ui.frameless_window as fw


class _FakeUser32:
    def __init__(self):
        self.set_window_pos = []
        self.wm_size = []
        self.client_size = None   # None: the same size as Qt's
        self.fix_on_wm_size = False
        self.qt_window = None

    def GetWindowLongW(self, hwnd, index):
        return 0

    def SetWindowLongW(self, hwnd, index, value):
        return 0

    def SetWindowPos(self, hwnd, after, x, y, cx, cy, flags):
        self.set_window_pos.append((flags, cx, cy) if cx else flags)
        return 1

    def _qt_size(self):
        handle = self.qt_window.windowHandle()
        dpr = handle.devicePixelRatio()
        return round(handle.width() * dpr), round(handle.height() * dpr)

    def GetClientRect(self, hwnd, rect_ref):
        rect = rect_ref._obj
        rect.left = rect.top = 0
        rect.right, rect.bottom = self.client_size or self._qt_size()
        return 1

    def GetWindowRect(self, hwnd, rect_ref):
        return self.GetClientRect(hwnd, rect_ref)

    def SendMessageW(self, hwnd, msg, wparam, lparam):
        self.wm_size.append(wparam)
        if self.fix_on_wm_size:
            self.client_size = None  # Qt read the window size again
        return 0


class _Window(fw.FramelessWindowMixin, QMainWindow):
    pass


@pytest.fixture
def fake_windows(monkeypatch):
    user32 = _FakeUser32()
    monkeypatch.setattr(fw, '_user32', user32, raising=False)
    monkeypatch.setattr(fw, '_dwmapi', types.SimpleNamespace(DwmExtendFrameIntoClientArea=lambda *a: 0), raising=False)
    monkeypatch.setattr(fw, '_MARGINS', lambda *a: ctypes.c_int(0), raising=False)
    monkeypatch.setattr(fw, 'wintypes', wintypes, raising=False)
    monkeypatch.setattr(fw, '_GetDpiForWindow', None, raising=False)
    for name, value in dict(GWL_STYLE=-16, WS_CAPTION=0, WS_THICKFRAME=0, WS_MINIMIZEBOX=0,
                            WS_MAXIMIZEBOX=0, WS_SYSMENU=0, SWP_FRAMECHANGED_ONLY=0x37,
                            SWP_RESIZE_ONLY=0x16, WM_SIZE=5, SIZE_RESTORED=0, SIZE_MAXIMIZED=2).items():
        monkeypatch.setattr(fw, name, value, raising=False)
    return user32


@pytest.fixture
def window(qapp, fake_windows):
    win = _Window()
    win._init_frameless()
    win._frameless = True
    fake_windows.qt_window = win
    win.resize(800, 600)
    win.show()
    qapp.processEvents()
    yield win
    win._native_frame_ready = False
    win.close()


def _settle(qapp, seconds=0.4):
    end = time.time() + seconds
    while time.time() < end:
        qapp.processEvents()
        time.sleep(0.01)


def test_screen_change_resends_wm_nccalcsize(qapp, window, fake_windows):
    assert window._native_frame_ready
    # the frame is recalculated once the native styles are set
    assert fake_windows.set_window_pos == [0x37]
    # and again after every screen change, when Qt has recalculated its
    # frame margins from the style
    window.windowHandle().screenChanged.emit(window.screen())
    assert fake_windows.set_window_pos == [0x37, 0x37]


def test_no_native_calls_before_setup(qapp, fake_windows):
    win = _Window()
    win._native_frame_ready = False
    win._refresh_native_frame()
    assert fake_windows.set_window_pos == []


def test_matching_size_after_screen_change_is_left_alone(qapp, window, fake_windows, caplog):
    with caplog.at_level(logging.ERROR):
        window.windowHandle().screenChanged.emit(window.screen())
        _settle(qapp)
    assert fake_windows.wm_size == []
    assert not caplog.records


def test_qt_reads_the_window_size_again_when_it_differs(qapp, window, fake_windows, caplog):
    w, h = fake_windows._qt_size()
    fake_windows.client_size = (w - 200, h - 150)   # Qt draws larger than the window
    fake_windows.fix_on_wm_size = True
    with caplog.at_level(logging.ERROR):
        window.windowHandle().screenChanged.emit(window.screen())
        _settle(qapp)
    assert fake_windows.wm_size == [0]                # WM_SIZE, SIZE_RESTORED
    assert fake_windows.set_window_pos == [0x37, 0x37]  # no resize needed
    assert len(caplog.records) == 1 and 'draws' in caplog.records[0].getMessage()


def test_window_is_resized_when_wm_size_is_not_enough(qapp, window, fake_windows, caplog):
    w, h = fake_windows._qt_size()
    fake_windows.client_size = (w - 200, h - 150)
    with caplog.at_level(logging.ERROR):
        window.windowHandle().screenChanged.emit(window.screen())
        _settle(qapp)
    assert fake_windows.wm_size == [0]
    # one pixel wider, then back
    assert fake_windows.set_window_pos[-2:] == [(0x16, w - 199, h - 150), (0x16, w - 200, h - 150)]
    assert 'still differs' in caplog.records[-1].getMessage()


def test_check_waits_until_the_drag_ends(qapp, window, fake_windows):
    w, h = fake_windows._qt_size()
    fake_windows.client_size = (w - 200, h - 150)
    fake_windows.fix_on_wm_size = True
    window._on_size_move(True)            # WM_ENTERSIZEMOVE
    window.windowHandle().screenChanged.emit(window.screen())
    _settle(qapp)
    assert fake_windows.wm_size == []     # not while the user drags
    window._on_size_move(False)           # WM_EXITSIZEMOVE
    _settle(qapp, 0.1)
    assert fake_windows.wm_size == [0]
