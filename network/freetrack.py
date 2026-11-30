"""Direct FreeTrack 2.0 / TrackIR Windows Shared Memory output client (no OpenTrack needed)."""

from __future__ import annotations

import ctypes
import math
import mmap
import os
import sys
from pathlib import Path
from typing import Dict, Optional

if sys.platform == "win32":
    import winreg


class _FTData(ctypes.Structure):
    """Standard FreeTrack 2.0 FTData layout mapped at offset 0 of FT_SharedMem."""

    _fields_ = [
        ("DataID", ctypes.c_uint32),
        ("CamWidth", ctypes.c_int32),
        ("CamHeight", ctypes.c_int32),
        ("Yaw", ctypes.c_float),
        ("Pitch", ctypes.c_float),
        ("Roll", ctypes.c_float),
        ("X", ctypes.c_float),
        ("Y", ctypes.c_float),
        ("Z", ctypes.c_float),
        ("RawYaw", ctypes.c_float),
        ("RawPitch", ctypes.c_float),
        ("RawRoll", ctypes.c_float),
        ("RawX", ctypes.c_float),
        ("RawY", ctypes.c_float),
        ("RawZ", ctypes.c_float),
        ("X1", ctypes.c_float),
        ("Y1", ctypes.c_float),
        ("X2", ctypes.c_float),
        ("Y2", ctypes.c_float),
        ("X3", ctypes.c_float),
        ("Y3", ctypes.c_float),
        ("X4", ctypes.c_float),
        ("Y4", ctypes.c_float),
    ]


def find_npclient_dir() -> Optional[Path]:
    """Locate a directory containing NPClient64.dll or NPClient.dll on Windows."""
    candidates = [
        Path.cwd(),
        Path.cwd() / "libs",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "opentrack" / "modules",
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "opentrack" / "modules",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "opentrack",
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "opentrack",
        Path(os.environ.get("LOCALAPPDATA", "")) / "opentrack" / "modules",
    ]

    for folder in candidates:
        if (folder / "NPClient64.dll").is_file() or (folder / "NPClient.dll").is_file():
            return folder

    if sys.platform == "win32":
        for subkey in (
            r"Software\NaturalPoint\NATURALPOINT\NPClient Location",
            r"Software\Freetrack\FreetrackClient",
        ):
            try:
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, subkey) as key:
                    val, _ = winreg.QueryValueEx(key, "Path")
                    p = Path(str(val).strip('"'))
                    if (p / "NPClient64.dll").is_file() or (p / "NPClient.dll").is_file():
                        return p
            except OSError:
                continue
    return None


def ensure_npclient_registry(dll_dir: Path) -> bool:
    """Point TrackIR / FreeTrack registry keys to dll_dir so games load NPClient64.dll."""
    if sys.platform != "win32":
        return False
    path_str = str(dll_dir.resolve()) + "\\"
    ok = True
    for subkey in (
        r"Software\NaturalPoint\NATURALPOINT\NPClient Location",
        r"Software\Freetrack\FreetrackClient",
    ):
        try:
            with winreg.CreateKey(winreg.HKEY_CURRENT_USER, subkey) as key:
                winreg.SetValueEx(key, "Path", 0, winreg.REG_SZ, path_str)
        except OSError:
            ok = False
    return ok


class FreeTrackClient:
    """Writes 6-DoF head pose directly to Windows FT_SharedMem."""

    SHM_NAME = "FT_SharedMem"
    SHM_SIZE = 4096

    def __init__(self, cam_width: int = 640, cam_height: int = 480) -> None:
        self.cam_width = int(cam_width)
        self.cam_height = int(cam_height)
        self._data_id = 0
        self.packets_sent = 0
        self.last_error: str | None = None
        self.dll_dir: Optional[Path] = find_npclient_dir()
        if self.dll_dir is not None:
            ensure_npclient_registry(self.dll_dir)

        self._shm: Optional[mmap.mmap] = None
        try:
            self._shm = mmap.mmap(-1, self.SHM_SIZE, tagname=self.SHM_NAME, access=mmap.ACCESS_WRITE)
        except OSError as exc:
            self.last_error = f"SharedMem error: {exc}"

    @staticmethod
    def pack_pose(pose: Dict[str, float], data_id: int = 1, cam_w: int = 640, cam_h: int = 480) -> bytes:
        """Pack pose (degrees, cm) into FreeTrack FTData bytes (radians, mm)."""
        struct_data = _FTData(
            DataID=data_id,
            CamWidth=cam_w,
            CamHeight=cam_h,
            Yaw=math.radians(float(pose.get("yaw", 0.0))),
            Pitch=math.radians(float(pose.get("pitch", 0.0))),
            Roll=math.radians(float(pose.get("roll", 0.0))),
            X=float(pose.get("x", 0.0)) * 10.0,
            Y=float(pose.get("y", 0.0)) * 10.0,
            Z=float(pose.get("z", 0.0)) * 10.0,
        )
        return bytes(struct_data)

    def send(self, pose: Dict[str, float]) -> bool:
        if self._shm is None:
            return False
        try:
            self._data_id = (self._data_id + 1) & 0xFFFFFFFF
            payload = self.pack_pose(pose, self._data_id, self.cam_width, self.cam_height)
            self._shm.seek(0)
            self._shm.write(payload)
            self.packets_sent += 1
            self.last_error = None
            return True
        except OSError as exc:
            self.last_error = str(exc)
            return False

    def close(self) -> None:
        if self._shm is not None:
            try:
                self._shm.close()
            except OSError:
                pass
            self._shm = None
