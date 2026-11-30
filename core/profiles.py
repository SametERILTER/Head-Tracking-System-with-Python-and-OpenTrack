"""JSON-backed game profile management."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass
class TrackingProfile:
    name: str = "Default"
    min_cutoff: float = 1.0
    beta: float = 0.05
    d_cutoff: float = 1.0
    use_response_curve: bool = True
    deadzone: float = 0.8
    yaw_limit: float = 10.0
    max_yaw_angle: float = 80.0
    curve_exponent: float = 1.6
    yaw_sensitivity: float = 3.5
    eye_gaze_enabled: bool = True
    eye_gaze_max_angle: float = 15.0
    eye_gaze_deadzone: float = 0.12
    output_mode: str = "freetrack"
    opentrack_ip: str = "127.0.0.1"
    opentrack_port: int = 4242
    show_landmarks: bool = True
    show_axes: bool = True
    axes_enabled: Dict[str, bool] = field(
        default_factory=lambda: {
            "yaw": True,
            "pitch": False,
            "roll": False,
            "x": False,
            "y": False,
            "z": False,
        }
    )
    axes_inverted: Dict[str, bool] = field(
        default_factory=lambda: {
            "yaw": True,
            "pitch": False,
            "roll": False,
            "x": True,
            "y": False,
            "z": False,
        }
    )

    @classmethod
    def from_dict(cls, data: dict) -> "TrackingProfile":
        base = cls()
        for key, val in data.items():
            if hasattr(base, key):
                if isinstance(getattr(base, key), dict) and isinstance(val, dict):
                    merged = dict(getattr(base, key))
                    merged.update(val)
                    setattr(base, key, merged)
                else:
                    setattr(base, key, val)
        return base


BUILTIN_PROFILES: Dict[str, TrackingProfile] = {
    "Default": TrackingProfile(name="Default"),
    "F1 2020": TrackingProfile(
        name="F1 2020",
        min_cutoff=0.75,
        beta=0.04,
        deadzone=1.0,
        yaw_limit=14.0,
        max_yaw_angle=75.0,
        curve_exponent=1.5,
    ),
    "Assetto Corsa": TrackingProfile(
        name="Assetto Corsa",
        min_cutoff=1.0,
        beta=0.07,
        deadzone=0.7,
        yaw_limit=10.0,
        max_yaw_angle=90.0,
        curve_exponent=1.5,
        axes_enabled={"yaw": True, "pitch": True, "roll": False, "x": False, "y": False, "z": False},
    ),
    "Flight Sim (6-DoF)": TrackingProfile(
        name="Flight Sim (6-DoF)",
        min_cutoff=0.8,
        beta=0.05,
        use_response_curve=False,
        yaw_sensitivity=2.5,
        axes_enabled={"yaw": True, "pitch": True, "roll": True, "x": True, "y": True, "z": True},
    ),
}


class ProfileManager:
    """Loads and saves TrackingProfile JSON files in a profiles directory."""

    def __init__(self, profiles_dir: str | Path = "profiles") -> None:
        self.profiles_dir = Path(profiles_dir)
        self.profiles_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_builtins()

    def _profile_path(self, name: str) -> Path:
        safe = "".join(c if c.isalnum() or c in ("-", "_", " ") else "_" for c in name).strip()
        return self.profiles_dir / f"{safe}.json"

    def _ensure_builtins(self) -> None:
        for name, profile in BUILTIN_PROFILES.items():
            path = self._profile_path(name)
            if not path.exists():
                self.save(profile)

    def list_profiles(self) -> List[str]:
        names: List[str] = []
        for path in sorted(self.profiles_dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                names.append(data.get("name", path.stem))
            except (OSError, json.JSONDecodeError):
                names.append(path.stem)
        return names or ["Default"]

    def load(self, name: str) -> TrackingProfile:
        path = self._profile_path(name)
        if not path.exists():
            return BUILTIN_PROFILES.get(name, TrackingProfile(name=name))
        data = json.loads(path.read_text(encoding="utf-8"))
        return TrackingProfile.from_dict(data)

    def save(self, profile: TrackingProfile) -> Path:
        path = self._profile_path(profile.name)
        path.write_text(json.dumps(asdict(profile), indent=2), encoding="utf-8")
        return path
