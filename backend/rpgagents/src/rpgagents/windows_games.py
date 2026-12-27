"""Read visible desktop window owners. No window titles, input, hooks or screen capture."""
import ctypes as ct
from ctypes import wintypes as wt
from pathlib import Path


_kernel = ct.WinDLL("kernel32", use_last_error=True)
_user = ct.WinDLL("user32", use_last_error=True)
_callback = ct.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)


def _bind(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.argtypes = args
    fn.restype = result
    return fn


_foreground = _bind(_user, "GetForegroundWindow", wt.HWND)
_enumerate = _bind(_user, "EnumWindows", wt.BOOL, _callback, wt.LPARAM)
_visible = _bind(_user, "IsWindowVisible", wt.BOOL, wt.HWND)
_owner = _bind(_user, "GetWindowThreadProcessId", wt.DWORD, wt.HWND, wt.LPDWORD)
_open = _bind(_kernel, "OpenProcess", wt.HANDLE, wt.DWORD, wt.BOOL, wt.DWORD)
_image = _bind(_kernel, "QueryFullProcessImageNameW", wt.BOOL, wt.HANDLE, wt.DWORD, wt.LPWSTR, wt.LPDWORD)
_close = _bind(_kernel, "CloseHandle", wt.BOOL, wt.HANDLE)
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def process_image(pid: int) -> Path | None:
    handle = _open(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return None  # A protected or already-closed window is normal.
    try:
        size = wt.DWORD(32768)
        buffer = ct.create_unicode_buffer(size.value)
        if _image(handle, 0, buffer, ct.byref(size)):
            return Path(buffer.value)
        return None
    finally:
        _close(handle)


def visible_windows() -> list[tuple[Path, bool]]:
    foreground = _foreground()
    owners = {}

    @_callback
    def visit(hwnd, _):
        if _visible(hwnd):
            pid = wt.DWORD()
            if _owner(hwnd, ct.byref(pid)) and pid.value:
                owners[pid.value] = hwnd == foreground or owners.get(pid.value, False)
        return True

    if not _enumerate(visit, 0):
        raise ct.WinError(ct.get_last_error())
    return [(path, focused) for pid, focused in owners.items() if (path := process_image(pid))]
