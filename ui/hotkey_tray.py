"""Global hotkeys (pynput) and Windows system tray integration (pystray)."""

from __future__ import annotations

import ctypes
import sys
from typing import Callable

from PIL import Image, ImageDraw
from pynput import keyboard
import pystray


def _create_tray_icon_image() -> Image.Image:
    """Generate a crisp 64x64 head-tracking crosshair icon in memory."""
    img = Image.new("RGBA", (64, 64), (18, 22, 30, 255))
    draw = ImageDraw.Draw(img)
    draw.ellipse((8, 8, 56, 56), outline=(0, 210, 255, 255), width=4)
    draw.ellipse((24, 24, 40, 40), fill=(0, 210, 255, 255))
    draw.line((32, 2, 32, 16), fill=(0, 210, 255, 255), width=3)
    draw.line((32, 48, 32, 62), fill=(0, 210, 255, 255), width=3)
    draw.line((2, 32, 16, 32), fill=(0, 210, 255, 255), width=3)
    draw.line((48, 32, 62, 32), fill=(0, 210, 255, 255), width=3)
    return img


def set_window_visible(window_title: str, visible: bool) -> None:
    """Hide or restore the native Win32 viewport window."""
    if sys.platform != "win32":
        return
    user32 = ctypes.windll.user32
    hwnd = user32.FindWindowW(None, window_title)
    if hwnd:
        if visible:
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
            user32.SetForegroundWindow(hwnd)
        else:
            user32.ShowWindow(hwnd, 0)  # SW_HIDE


class GlobalHotkeyManager:
    """Listens for F9 (calibrate) and F10 (pause/resume) even when unfocused."""

    def __init__(self, on_calibrate: Callable[[], None], on_toggle_pause: Callable[[], None]) -> None:
        self._listener = keyboard.GlobalHotKeys(
            {
                "<f9>": on_calibrate,
                "<f10>": on_toggle_pause,
            }
        )

    def start(self) -> None:
        self._listener.start()

    def stop(self) -> None:
        self._listener.stop()


class SystemTrayManager:
    """Manages the background system tray icon and menu."""

    def __init__(
        self,
        on_show: Callable[[], None],
        on_calibrate: Callable[[], None],
        on_toggle_pause: Callable[[], None],
        on_quit: Callable[[], None],
    ) -> None:
        menu = pystray.Menu(
            pystray.MenuItem("Show Dashboard", lambda _icon, _item: on_show(), default=True),
            pystray.MenuItem("Calibrate (F9)", lambda _icon, _item: on_calibrate()),
            pystray.MenuItem("Pause / Resume (F10)", lambda _icon, _item: on_toggle_pause()),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit", lambda _icon, _item: on_quit()),
        )
        self._icon = pystray.Icon("HeadTrack", _create_tray_icon_image(), "HeadTrack Studio", menu)

    def start(self) -> None:
        self._icon.run_detached()

    def stop(self) -> None:
        try:
            self._icon.stop()
        except Exception:
            pass
