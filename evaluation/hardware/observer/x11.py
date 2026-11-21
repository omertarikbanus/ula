"""Minimal stdlib-only X11 canvas used when Tk is not installed.

The dev image has no ``tkinter`` module (the base image does not install
``python3-tk``), but it ships libX11 with Xvfb for the simulator.  This module
binds the small Xlib surface the observer needs through ``ctypes``, so the GUI
adds no package and no host dependency.  Drawing goes to an offscreen pixmap
first and is copied to the window, which is the same double-buffering pattern
a Tk canvas gives us.

Only a window, drawing primitives and pointer/keyboard events are exposed.
Nothing here reads input devices, opens sockets or talks to a robot.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import select
from typing import List, Optional, Tuple

X11 = ctypes.CDLL(ctypes.util.find_library("X11") or "libX11.so.6")

Window = ctypes.c_ulong
Drawable = ctypes.c_ulong
Pixmap = ctypes.c_ulong
Atom = ctypes.c_ulong
GC = ctypes.c_void_p
Display = ctypes.c_void_p

X11.XOpenDisplay.restype = Display
X11.XOpenDisplay.argtypes = [ctypes.c_char_p]
X11.XDefaultRootWindow.restype = Window
X11.XDefaultRootWindow.argtypes = [Display]
X11.XDefaultDepth.restype = ctypes.c_int
X11.XDefaultDepth.argtypes = [Display, ctypes.c_int]
X11.XDefaultScreen.restype = ctypes.c_int
X11.XDefaultScreen.argtypes = [Display]
X11.XCreateSimpleWindow.restype = Window
X11.XCreateSimpleWindow.argtypes = [
    Display, Window, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint,
    ctypes.c_uint, ctypes.c_ulong, ctypes.c_ulong]
X11.XStoreName.argtypes = [Display, Window, ctypes.c_char_p]
X11.XMapWindow.argtypes = [Display, Window]
X11.XRaiseWindow.argtypes = [Display, Window]
X11.XFlush.argtypes = [Display]
X11.XCreatePixmap.restype = Pixmap
X11.XCreatePixmap.argtypes = [Display, Drawable, ctypes.c_uint, ctypes.c_uint,
                              ctypes.c_uint]
X11.XCreateGC.restype = GC
X11.XCreateGC.argtypes = [Display, Drawable, ctypes.c_ulong, ctypes.c_void_p]
X11.XSetForeground.argtypes = [Display, GC, ctypes.c_ulong]
X11.XSetFont.argtypes = [Display, GC, ctypes.c_ulong]
X11.XFillRectangle.argtypes = [
    Display, Drawable, GC, ctypes.c_int, ctypes.c_int, ctypes.c_uint,
    ctypes.c_uint]
X11.XDrawRectangle.argtypes = [
    Display, Drawable, GC, ctypes.c_int, ctypes.c_int, ctypes.c_uint,
    ctypes.c_uint]
X11.XDrawLine.argtypes = [
    Display, Drawable, GC, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int]
X11.XDrawString.argtypes = [
    Display, Drawable, GC, ctypes.c_int, ctypes.c_int, ctypes.c_char_p,
    ctypes.c_int]
X11.XCopyArea.argtypes = [
    Display, Drawable, Drawable, GC, ctypes.c_int, ctypes.c_int, ctypes.c_uint,
    ctypes.c_uint, ctypes.c_int, ctypes.c_int]
X11.XNextEvent.argtypes = [Display, ctypes.c_void_p]
X11.XPending.restype = ctypes.c_int
X11.XPending.argtypes = [Display]
X11.XConnectionNumber.restype = ctypes.c_int
X11.XConnectionNumber.argtypes = [Display]
X11.XDestroyWindow.argtypes = [Display, Window]
X11.XFreeGC.argtypes = [Display, GC]
X11.XFreePixmap.argtypes = [Display, Pixmap]
X11.XCloseDisplay.argtypes = [Display]
X11.XInternAtom.restype = Atom
X11.XInternAtom.argtypes = [Display, ctypes.c_char_p, ctypes.c_int]
X11.XSetWMProtocols.argtypes = [Display, Window, ctypes.POINTER(Atom),
                                ctypes.c_int]
X11.XSelectInput.argtypes = [Display, Window, ctypes.c_long]
X11.XStringToKeysym.restype = ctypes.c_ulong
X11.XStringToKeysym.argtypes = [ctypes.c_char_p]
X11.XKeysymToKeycode.restype = ctypes.c_ubyte
X11.XKeysymToKeycode.argtypes = [Display, ctypes.c_ulong]
X11.XLoadQueryFont.restype = ctypes.c_void_p
X11.XLoadQueryFont.argtypes = [Display, ctypes.c_char_p]
X11.XTextWidth.restype = ctypes.c_int
X11.XTextWidth.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]


class XFontStruct(ctypes.Structure):
    _fields_ = [
        ("ext_data", ctypes.c_void_p),
        ("fid", ctypes.c_ulong),
        ("direction", ctypes.c_uint),
        ("min_char_or_byte2", ctypes.c_uint),
        ("max_char_or_byte2", ctypes.c_uint),
        ("min_byte1", ctypes.c_uint),
        ("max_byte1", ctypes.c_uint),
        ("all_chars_exist", ctypes.c_uint),
        ("default_char", ctypes.c_uint),
        ("n_properties", ctypes.c_int),
        ("properties", ctypes.c_void_p),
        ("ascent", ctypes.c_int),
        ("descent", ctypes.c_int),
    ]


class XKeyEvent(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int), ("serial", ctypes.c_ulong),
        ("send_event", ctypes.c_int), ("display", Display),
        ("window", Window), ("root", Window), ("subwindow", Window),
        ("time", ctypes.c_ulong), ("x", ctypes.c_int), ("y", ctypes.c_int),
        ("x_root", ctypes.c_int), ("y_root", ctypes.c_int),
        ("state", ctypes.c_uint), ("keycode", ctypes.c_uint),
        ("same_screen", ctypes.c_int),
    ]


class XButtonEvent(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int), ("serial", ctypes.c_ulong),
        ("send_event", ctypes.c_int), ("display", Display),
        ("window", Window), ("root", Window), ("subwindow", Window),
        ("time", ctypes.c_ulong), ("x", ctypes.c_int), ("y", ctypes.c_int),
        ("x_root", ctypes.c_int), ("y_root", ctypes.c_int),
        ("state", ctypes.c_uint), ("button", ctypes.c_uint),
        ("same_screen", ctypes.c_int),
    ]


class XClientMessageEvent(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int), ("serial", ctypes.c_ulong),
        ("send_event", ctypes.c_int), ("display", Display),
        ("window", Window), ("message_type", Atom), ("format", ctypes.c_int),
        ("data", ctypes.c_long * 5),
    ]


class XEvent(ctypes.Union):
    _fields_ = [("type", ctypes.c_int), ("pad", ctypes.c_long * 24)]


KEY_PRESS = 2
BUTTON_PRESS = 4
EXPOSE = 12
CLIENT_MESSAGE = 33

COLORS = {
    "bg": 0x11151C,
    "panel": 0x1A2029,
    "panel2": 0x212A36,
    "line": 0x2E3A48,
    "text": 0xE6EDF3,
    "muted": 0x8B98A8,
    "dim": 0x5B6775,
    "green": 0x3FB950,
    "red": 0xF85149,
    "amber": 0xD29922,
    "blue": 0x58A6FF,
    "cyan": 0x39C5CF,
    "purple": 0xBC8CFF,
    "orange": 0xF0883E,
}

_FONT_NAME = b"6x13"


class X11Canvas:
    """A tiny window + pixmap canvas with rectangle/line/text primitives."""

    def __init__(self, width: int, height: int, title: str):
        self.width, self.height = width, height
        self.display = X11.XOpenDisplay(None)
        if not self.display:
            raise RuntimeError(
                "cannot open X display; set DISPLAY (run under Xvfb in the "
                "container, or forward the host display)")
        self.screen = X11.XDefaultScreen(self.display)
        self.depth = X11.XDefaultDepth(self.display, self.screen)
        root = X11.XDefaultRootWindow(self.display)
        self.window = X11.XCreateSimpleWindow(
            self.display, root, 0, 0, width, height, 0, 0, COLORS["bg"])
        if not self.window:
            raise RuntimeError("XCreateSimpleWindow failed")
        X11.XStoreName(self.display, self.window, title.encode()[:250])
        self.wm_delete = X11.XInternAtom(self.display, b"WM_DELETE_WINDOW", 0)
        atoms = (Atom * 1)(self.wm_delete)
        X11.XSetWMProtocols(self.display, self.window, atoms, 1)
        X11.XSelectInput(self.display, self.window,
                         (1 << 0) | (1 << 2) | (1 << 15) | (1 << 17))
        self.pixmap = X11.XCreatePixmap(
            self.display, self.window, width, height, self.depth)
        self.gc = X11.XCreateGC(self.display, self.pixmap, 0, None)
        self.font = X11.XLoadQueryFont(self.display, _FONT_NAME)
        if not self.font:
            raise RuntimeError(f"X core font {_FONT_NAME!r} unavailable")
        struct = ctypes.cast(self.font, ctypes.POINTER(XFontStruct)).contents
        self.ascent = struct.ascent or 11
        self.descent = struct.descent or 2
        X11.XSetFont(self.display, self.gc, struct.fid)
        self._keys = {name: X11.XKeysymToKeycode(
            self.display, X11.XStringToKeysym(name.encode()))
            for name in ("q", "p", "f", "a", "r", "space", "Escape",
                         "1", "2", "3", "4", "5", "0", "bracketleft",
                         "bracketright")}
        self.closed = False
        self.redraw_needed = True
        X11.XMapWindow(self.display, self.window)
        X11.XRaiseWindow(self.display, self.window)
        X11.XFlush(self.display)

    # ------------------------------------------------------------ drawing
    def clear(self, color: int = COLORS["bg"]) -> None:
        self.rect(0, 0, self.width, self.height, color, fill=True)

    def rect(self, x: float, y: float, w: float, h: float, color: int,
             fill: bool = True, width: int = 1) -> None:
        X11.XSetForeground(self.display, self.gc, color)
        ix, iy = int(round(x)), int(round(y))
        iw, ih = max(0, int(round(w))), max(0, int(round(h)))
        if fill:
            X11.XFillRectangle(self.display, self.pixmap, self.gc,
                               ix, iy, iw, ih)
        else:
            X11.XDrawRectangle(self.display, self.pixmap, self.gc,
                               ix, iy, iw, ih)

    def line(self, x1: float, y1: float, x2: float, y2: float, color: int,
             width: int = 1) -> None:
        X11.XSetForeground(self.display, self.gc, color)
        X11.XDrawLine(self.display, self.pixmap, self.gc,
                      int(round(x1)), int(round(y1)),
                      int(round(x2)), int(round(y2)))
        if width > 1:
            for dx, dy in ((0, 1), (1, 0)):
                X11.XDrawLine(self.display, self.pixmap, self.gc,
                              int(round(x1)) + dx, int(round(y1)) + dy,
                              int(round(x2)) + dx, int(round(y2)) + dy)

    def text(self, x: float, y: float, text: str, color: int,
             bold: bool = False) -> None:
        if not text:
            return
        X11.XSetForeground(self.display, self.gc, color)
        data = text.encode("ascii", "replace")
        baseline = int(round(y)) + self.ascent
        X11.XDrawString(self.display, self.pixmap, self.gc,
                        int(round(x)), baseline, data, len(data))
        if bold:
            X11.XDrawString(self.display, self.pixmap, self.gc,
                            int(round(x)) + 1, baseline, data, len(data))

    def text_width(self, text: str) -> int:
        if not text:
            return 0
        return X11.XTextWidth(self.font, text.encode("ascii", "replace"),
                              len(text))

    def panel(self, x: float, y: float, w: float, h: float, title: str) -> None:
        self.rect(x, y, w, h, COLORS["panel"])
        self.rect(x, y, w, 22, COLORS["panel2"])
        self.text(x + 10, y + 4, title, COLORS["muted"], bold=True)

    def bar(self, x: float, y: float, w: float, h: float, frac: float,
            color: int) -> None:
        self.rect(x, y, w, h, COLORS["line"])
        frac = max(0.0, min(1.0, frac))
        self.rect(x + 1, y + 1, max(0.0, (w - 2) * frac), h - 2, color)

    # -------------------------------------------------------------- events
    def poll_events(self, timeout: float) -> List[Tuple[str, object]]:
        events: List[Tuple[str, object]] = []
        if self.closed:
            return events
        fd = X11.XConnectionNumber(self.display)
        try:
            ready, _, _ = select.select([fd], [], [], timeout)
        except (OSError, ValueError):
            return events
        if not ready and not X11.XPending(self.display):
            return events
        while X11.XPending(self.display):
            event = XEvent()
            X11.XNextEvent(self.display, ctypes.byref(event))
            kind = event.type
            if kind == KEY_PRESS:
                key = ctypes.cast(ctypes.byref(event),
                                  ctypes.POINTER(XKeyEvent)).contents
                events.append(("key", key.keycode))
            elif kind == BUTTON_PRESS:
                button = ctypes.cast(
                    ctypes.byref(event),
                    ctypes.POINTER(XButtonEvent)).contents
                events.append(("click", (button.x, button.y)))
            elif kind == EXPOSE:
                self.redraw_needed = True
            elif kind == CLIENT_MESSAGE:
                message = ctypes.cast(
                    ctypes.byref(event),
                    ctypes.POINTER(XClientMessageEvent)).contents
                if message.message_type == self.wm_delete:
                    events.append(("close", None))
        return events

    def key(self, name: str) -> int:
        return self._keys.get(name, 0)

    def present(self) -> None:
        X11.XCopyArea(self.display, self.pixmap, self.window, self.gc,
                      0, 0, self.width, self.height, 0, 0)
        X11.XFlush(self.display)
        self.redraw_needed = False

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            X11.XFreeGC(self.display, self.gc)
            X11.XFreePixmap(self.display, self.pixmap)
            X11.XDestroyWindow(self.display, self.window)
            X11.XCloseDisplay(self.display)
        except Exception:  # noqa: BLE001 - teardown must never mask exit
            pass


def tkinter_available() -> bool:
    try:
        import tkinter  # noqa: F401
    except Exception:  # noqa: BLE001 - any import failure means unavailable
        return False
    return True
