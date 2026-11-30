"""Unit tests for HeadTrack core filters, profiles, latency profiler, and UDP protocol."""

import socket
import struct

from core.filters import AXES, OneEuroFilter, PoseFilterBank, ResponseCurve
from core.gaze import (
    EyeGazeEstimator,
    LEFT_EYE_BOTTOM,
    LEFT_EYE_INNER,
    LEFT_EYE_OUTER,
    LEFT_EYE_TOP,
    LEFT_IRIS_CENTER,
    RIGHT_EYE_BOTTOM,
    RIGHT_EYE_INNER,
    RIGHT_EYE_OUTER,
    RIGHT_EYE_TOP,
    RIGHT_IRIS_CENTER,
)
from core.profiles import ProfileManager, TrackingProfile
from core.tracker import HeadTracker, LatencyProfiler
from network.freetrack import FreeTrackClient, _FTData
from network.opentrack import OpenTrackClient


def test_one_euro_jitter_and_responsiveness():
    flt = OneEuroFilter(min_cutoff=1.0, beta=0.05, d_cutoff=1.0)
    assert flt(10.0, 0.0) == 10.0

    # Stationary +/-0.5 jitter should be attenuated
    vals = [flt(10.0 + (0.5 if i % 2 == 0 else -0.5), i / 60.0) for i in range(1, 31)]
    assert max(abs(v - 10.0) for v in vals[-5:]) < 0.15

    # Fast ramp at 180 deg/s should track with low lag
    flt_fast = OneEuroFilter(min_cutoff=1.0, beta=0.05, d_cutoff=1.0)
    flt_fast(0.0, 0.0)
    out = 0.0
    for i in range(1, 31):
        out = flt_fast(i * 3.0, i / 60.0)
    assert abs(out - 90.0) < 3.0


def test_pose_filter_bank_updates_and_resets():
    bank = PoseFilterBank(min_cutoff=1.0, beta=0.05)
    raw = {axis: float(idx) for idx, axis in enumerate(AXES)}
    out = bank.filter_pose(raw, 0.0)
    assert out == raw

    bank.update_params(2.0, 0.1, 1.5)
    bank.reset()
    out2 = bank.filter_pose({axis: 5.0 for axis in AXES}, 1.0)
    assert all(val == 5.0 for val in out2.values())


def test_response_curve_deadzone_and_nonlinearity():
    curve = ResponseCurve(deadzone=1.0, limit=11.0, max_output=80.0, exponent=2.0)
    assert curve.map_value(0.0) == 0.0
    assert curve.map_value(0.99) == 0.0
    assert curve.map_value(-1.0) == 0.0

    # Halfway between deadzone (1) and limit (11) is 6.0 -> norm=0.5 -> 0.25 * 80 = 20.0
    assert abs(curve.map_value(6.0) - 20.0) < 1e-6
    assert abs(curve.map_value(-6.0) + 20.0) < 1e-6

    # Clamped at limit
    assert abs(curve.map_value(25.0) - 80.0) < 1e-6
    xs, ys = curve.sample_curve(21)
    assert len(xs) == 21 and len(ys) == 21
    assert xs[0] == -11.0 and xs[-1] == 11.0


def test_profile_manager_roundtrip(tmp_path):
    pm = ProfileManager(tmp_path)
    names = pm.list_profiles()
    assert "Default" in names
    assert "F1 2020" in names

    custom = TrackingProfile(name="Custom Sim", deadzone=1.4, curve_exponent=2.1)
    pm.save(custom)
    loaded = pm.load("Custom Sim")
    assert loaded.deadzone == 1.4
    assert loaded.curve_exponent == 2.1


def test_opentrack_udp_packet_loopback():
    recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    recv_sock.bind(("127.0.0.1", 0))
    recv_sock.settimeout(1.0)
    _, port = recv_sock.getsockname()

    client = OpenTrackClient("127.0.0.1", port)
    try:
        pose = {"yaw": 12.5, "pitch": -3.25, "roll": 1.0, "x": 0.5, "y": -0.5, "z": 2.0}
        assert client.send(pose) is True
        data, _ = recv_sock.recvfrom(1024)
        assert len(data) == 48
        unpacked = struct.unpack("<6d", data)
        assert unpacked == (12.5, -3.25, 1.0, 0.5, -0.5, 2.0)
    finally:
        client.close()


def test_eye_gaze_estimator_deadzone_direction_and_blink_freeze():
    class Pt:
        def __init__(self, x, y):
            self.x = x
            self.y = y

    def make_landmarks(iris_shift_x, eye_height=0.04):
        lms = [Pt(0.5, 0.5)] * 478
        # Left eye (right side of unflipped image: outer=0.6, inner=0.4)
        lms[LEFT_EYE_OUTER] = Pt(0.6, 0.5)
        lms[LEFT_EYE_INNER] = Pt(0.4, 0.5)
        lms[LEFT_EYE_TOP] = Pt(0.5, 0.5 - eye_height / 2)
        lms[LEFT_EYE_BOTTOM] = Pt(0.5, 0.5 + eye_height / 2)
        lms[LEFT_IRIS_CENTER] = Pt(0.5 + iris_shift_x, 0.5)
        # Right eye (left side of unflipped image: outer=0.2, inner=0.4)
        lms[RIGHT_EYE_OUTER] = Pt(0.2, 0.5)
        lms[RIGHT_EYE_INNER] = Pt(0.4, 0.5)
        lms[RIGHT_EYE_TOP] = Pt(0.3, 0.5 - eye_height / 2)
        lms[RIGHT_EYE_BOTTOM] = Pt(0.3, 0.5 + eye_height / 2)
        lms[RIGHT_IRIS_CENTER] = Pt(0.3 + iris_shift_x, 0.5)
        return lms

    gaze = EyeGazeEstimator(max_angle=15.0, deadzone=0.2, blink_ear_threshold=0.12)
    # Center gaze -> inside deadzone -> 0.0 (shift=0.002 -> ratio=0.11 < 0.2)
    ang_center, blink0 = gaze.estimate_yaw_offset(make_landmarks(0.002), 0.0, invert_yaw=True)
    assert ang_center == 0.0 and not blink0

    # Look right for a few frames (physical right = negative image x shift) -> positive yaw
    for i in range(1, 6):
        ang_right, blink1 = gaze.estimate_yaw_offset(make_landmarks(-0.04), i / 30.0, invert_yaw=True)
    assert ang_right > 0.0 and not blink1

    # Blinking (eye_height=0.01 -> EAR=0.05 < 0.12) freezes last valid ratio even if iris shifts wildly
    ang_blink, blink2 = gaze.estimate_yaw_offset(make_landmarks(0.09, eye_height=0.01), 0.25, invert_yaw=True)
    assert blink2 is True and abs(ang_blink - ang_right) < 1e-6


def test_compute_output_pose_enables_other_axes_with_response_curve():
    profile = TrackingProfile(
        use_response_curve=True,
        deadzone=0.5,
        yaw_limit=10.0,
        max_yaw_angle=80.0,
        curve_exponent=1.0,
        axes_enabled={"yaw": True, "pitch": True, "roll": True, "x": False, "y": False, "z": False},
        axes_inverted={"yaw": False, "pitch": False, "roll": False, "x": False, "y": False, "z": False},
    )
    tracker = HeadTracker(profile)
    try:
        curve = ResponseCurve(profile.deadzone, profile.yaw_limit, profile.max_yaw_angle, profile.curve_exponent)
        cal_pose = {"yaw": 5.25, "pitch": 12.0, "roll": -4.0, "x": 3.0, "y": 1.0, "z": 2.0}
        _pin, pout = tracker._compute_output_pose(cal_pose, profile, curve)
        assert pout["yaw"] > 0.0
        assert pout["pitch"] == 12.0
        assert pout["roll"] == -4.0
        assert pout["x"] == 0.0
    finally:
        tracker._client.close()
        if tracker._freetrack is not None:
            tracker._freetrack.close()
        recv_sock.close()


def test_latency_profiler_ema():
    lp = LatencyProfiler(alpha=0.5)
    lp.update(10.0, 2.0, 14.0)
    assert lp.metrics == {"inference_ms": 10.0, "pnp_udp_ms": 2.0, "total_ms": 14.0}
    lp.update(20.0, 4.0, 24.0)
    assert lp.metrics == {"inference_ms": 15.0, "pnp_udp_ms": 3.0, "total_ms": 19.0}


def test_freetrack_shared_memory_pack_and_write():
    import ctypes
    import math
    import mmap

    client = FreeTrackClient(640, 480)
    try:
        pose = {"yaw": 45.0, "pitch": -15.0, "roll": 0.0, "x": 2.0, "y": -1.0, "z": 5.0}
        assert client.send(pose) is True
        assert client.packets_sent == 1

        reader = mmap.mmap(-1, ctypes.sizeof(_FTData), tagname=FreeTrackClient.SHM_NAME, access=mmap.ACCESS_READ)
        try:
            raw = reader.read(ctypes.sizeof(_FTData))
            ft = _FTData.from_buffer_copy(raw)
            assert ft.DataID == 1
            assert abs(ft.Yaw - math.radians(45.0)) < 1e-5
            assert abs(ft.Pitch - math.radians(-15.0)) < 1e-5
            assert abs(ft.X - 20.0) < 1e-4
            assert abs(ft.Z - 50.0) < 1e-4
        finally:
            reader.close()
    finally:
        client.close()


def test_eye_gaze_estimator_deadzone_direction_and_blink_freeze():
    class Pt:
        def __init__(self, x, y):
            self.x = x
            self.y = y

    def make_landmarks(iris_shift_x, eye_height=0.04):
        lms = [Pt(0.5, 0.5)] * 478
        # Left eye (right side of unflipped image: outer=0.6, inner=0.4)
        lms[LEFT_EYE_OUTER] = Pt(0.6, 0.5)
        lms[LEFT_EYE_INNER] = Pt(0.4, 0.5)
        lms[LEFT_EYE_TOP] = Pt(0.5, 0.5 - eye_height / 2)
        lms[LEFT_EYE_BOTTOM] = Pt(0.5, 0.5 + eye_height / 2)
        lms[LEFT_IRIS_CENTER] = Pt(0.5 + iris_shift_x, 0.5)
        # Right eye (left side of unflipped image: outer=0.2, inner=0.4)
        lms[RIGHT_EYE_OUTER] = Pt(0.2, 0.5)
        lms[RIGHT_EYE_INNER] = Pt(0.4, 0.5)
        lms[RIGHT_EYE_TOP] = Pt(0.3, 0.5 - eye_height / 2)
        lms[RIGHT_EYE_BOTTOM] = Pt(0.3, 0.5 + eye_height / 2)
        lms[RIGHT_IRIS_CENTER] = Pt(0.3 + iris_shift_x, 0.5)
        return lms

    gaze = EyeGazeEstimator(max_angle=15.0, deadzone=0.2, blink_ear_threshold=0.12)
    # Center gaze -> inside deadzone -> 0.0 (shift=0.002 -> ratio=0.11 < 0.2)
    ang_center, blink0 = gaze.estimate_yaw_offset(make_landmarks(0.002), 0.0, invert_yaw=True)
    assert ang_center == 0.0 and not blink0

    # Look right for a few frames (physical right = negative image x shift) -> positive yaw
    for i in range(1, 6):
        ang_right, blink1 = gaze.estimate_yaw_offset(make_landmarks(-0.04), i / 30.0, invert_yaw=True)
    assert ang_right > 0.0 and not blink1

    # Blinking (eye_height=0.01 -> EAR=0.05 < 0.12) freezes last valid ratio even if iris shifts wildly
    ang_blink, blink2 = gaze.estimate_yaw_offset(make_landmarks(0.09, eye_height=0.01), 0.25, invert_yaw=True)
    assert blink2 is True and abs(ang_blink - ang_right) < 1e-6


def test_compute_output_pose_enables_other_axes_with_response_curve():
    profile = TrackingProfile(
        use_response_curve=True,
        deadzone=0.5,
        yaw_limit=10.0,
        max_yaw_angle=80.0,
        curve_exponent=1.0,
        axes_enabled={"yaw": True, "pitch": True, "roll": True, "x": False, "y": False, "z": False},
        axes_inverted={"yaw": False, "pitch": False, "roll": False, "x": False, "y": False, "z": False},
    )
    tracker = HeadTracker(profile)
    try:
        curve = ResponseCurve(profile.deadzone, profile.yaw_limit, profile.max_yaw_angle, profile.curve_exponent)
        cal_pose = {"yaw": 5.25, "pitch": 12.0, "roll": -4.0, "x": 3.0, "y": 1.0, "z": 2.0}
        _pin, pout = tracker._compute_output_pose(cal_pose, profile, curve)
        assert pout["yaw"] > 0.0
        assert pout["pitch"] == 12.0
        assert pout["roll"] == -4.0
        assert pout["x"] == 0.0
    finally:
        tracker._client.close()
        if tracker._freetrack is not None:
            tracker._freetrack.close()
