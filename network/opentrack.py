"""OpenTrack UDP protocol client (6-DoF 48-byte little-endian doubles)."""

from __future__ import annotations

import socket
import struct
from typing import Dict


class OpenTrackClient:
    """Streams 6-DoF head pose telemetry over UDP to OpenTrack."""

    def __init__(self, ip: str = "127.0.0.1", port: int = 4242) -> None:
        self.ip = ip
        self.port = int(port)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.packets_sent = 0
        self.last_error: str | None = None

    def reconfigure(self, ip: str, port: int) -> None:
        self.ip = ip.strip() or "127.0.0.1"
        self.port = int(port)

    @staticmethod
    def pack_pose(pose: Dict[str, float]) -> bytes:
        return struct.pack(
            "<6d",
            float(pose.get("yaw", 0.0)),
            float(pose.get("pitch", 0.0)),
            float(pose.get("roll", 0.0)),
            float(pose.get("x", 0.0)),
            float(pose.get("y", 0.0)),
            float(pose.get("z", 0.0)),
        )

    def send(self, pose: Dict[str, float]) -> bool:
        try:
            packet = self.pack_pose(pose)
            self._sock.sendto(packet, (self.ip, self.port))
            self.packets_sent += 1
            self.last_error = None
            return True
        except OSError as exc:
            self.last_error = str(exc)
            return False

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass
