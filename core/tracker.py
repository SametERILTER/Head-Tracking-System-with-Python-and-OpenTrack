"""Multi-threaded 6-DoF vision head tracker with AR overlay and latency profiling."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
import math
from typing import Dict, Tuple

import cv2
import mediapipe as mp
import numpy as np

from core.filters import AXES, PoseFilterBank, ResponseCurve
from core.gaze import EyeGazeEstimator, LEFT_IRIS_CENTER, RIGHT_IRIS_CENTER
from core.profiles import TrackingProfile
from network.freetrack import FreeTrackClient
from network.opentrack import OpenTrackClient

PREVIEW_WIDTH = 640
PREVIEW_HEIGHT = 480

# Generic 3D face model points (cm) corresponding to LANDMARK_INDICES
MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),      # Nose tip
        (0.0, 11.0, -3.0),    # Chin
        (4.5, -4.5, -6.0),    # Left eye outer corner
        (-4.5, -4.5, -6.0),   # Right eye outer corner
        (3.0, 5.0, -5.0),     # Left mouth corner
        (-3.0, 5.0, -5.0),    # Right mouth corner
    ],
    dtype=np.float64,
)
LANDMARK_INDICES = (4, 152, 33, 263, 61, 291)
AXIS_3D = np.array([(8.0, 0.0, 0.0), (0.0, 8.0, 0.0), (0.0, 0.0, 8.0)], dtype=np.float64)


class CameraStream:
    """Dedicated capture thread keeping only the latest frame to minimize lag."""

    def __init__(self, src: int = 0) -> None:
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._frame: np.ndarray | None = None
        self._timestamp: float = 0.0
        self._seq: int = 0
        self._stopped: bool = False
        self._failed: bool = False
        self._thread = threading.Thread(target=self._reader, daemon=True)

    def start(self) -> "CameraStream":
        self._thread.start()
        return self

    def _reader(self) -> None:
        while not self._stopped:
            success, frame = self.cap.read()
            ts = time.perf_counter()
            with self._cond:
                if not success:
                    self._failed = True
                    self._cond.notify_all()
                    break
                self._frame = frame
                self._timestamp = ts
                self._seq += 1
                self._cond.notify_all()

    def read_latest(self, last_seq: int, timeout: float = 1.0) -> Tuple[np.ndarray, float, int] | None:
        with self._cond:
            if self._seq == last_seq and not self._stopped and not self._failed:
                self._cond.wait(timeout=timeout)
            if self._stopped or self._failed or self._frame is None:
                return None
            return self._frame.copy(), self._timestamp, self._seq

    def stop(self) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self.cap.release()


class LatencyProfiler:
    """Tracks EMA-smoothed per-stage pipeline latency in milliseconds."""

    def __init__(self, alpha: float = 0.15) -> None:
        self.alpha = alpha
        self.metrics: Dict[str, float] = {
            "inference_ms": 0.0,
            "pnp_udp_ms": 0.0,
            "total_ms": 0.0,
        }
        self._initialized = False

    def update(self, inference_ms: float, pnp_udp_ms: float, total_ms: float) -> None:
        sample = {
            "inference_ms": inference_ms,
            "pnp_udp_ms": pnp_udp_ms,
            "total_ms": total_ms,
        }
        if not self._initialized:
            self.metrics = sample
            self._initialized = True
            return
        a = self.alpha
        for key, val in sample.items():
            self.metrics[key] = a * val + (1.0 - a) * self.metrics[key]


@dataclass
class TrackingSnapshot:
    frame_rgba: np.ndarray | None = None
    tracking_active: bool = False
    paused: bool = False
    camera_error: bool = False
    fps: float = 0.0
    pose_in: Dict[str, float] = field(default_factory=lambda: {a: 0.0 for a in AXES})
    pose_out: Dict[str, float] = field(default_factory=lambda: {a: 0.0 for a in AXES})
    latency: Dict[str, float] = field(
        default_factory=lambda: {"inference_ms": 0.0, "pnp_udp_ms": 0.0, "total_ms": 0.0}
    )
    packets_sent: int = 0
    udp_error: str | None = None
    output_mode: str = "freetrack"
    freetrack_dll_found: bool = False


class HeadTracker:
    """Background 6-DoF head tracking engine feeding the DearPyGui dashboard and OpenTrack."""

    def __init__(self, profile: TrackingProfile, camera_index: int = 0) -> None:
        self._lock = threading.Lock()
        self._profile = profile
        self._camera_index = camera_index

        self._filter_bank = PoseFilterBank(
            min_cutoff=profile.min_cutoff,
            beta=profile.beta,
            d_cutoff=profile.d_cutoff,
        )
        self._curve = ResponseCurve(
            deadzone=profile.deadzone,
            limit=profile.yaw_limit,
            max_output=profile.max_yaw_angle,
            exponent=profile.curve_exponent,
        )
        self._gaze = EyeGazeEstimator(
            max_angle=profile.eye_gaze_max_angle,
            deadzone=profile.eye_gaze_deadzone,
        )
        self._client = OpenTrackClient(profile.opentrack_ip, profile.opentrack_port)
        self._freetrack: FreeTrackClient | None = (
            FreeTrackClient(PREVIEW_WIDTH, PREVIEW_HEIGHT) if profile.output_mode == "freetrack" else None
        )

        self._offsets: Dict[str, float] = {axis: 0.0 for axis in AXES}
        self._calibrate_requested = False
        self._paused = False
        self._running = False
        self._snapshot = TrackingSnapshot()

        self._camera: CameraStream | None = None
        self._worker_thread: threading.Thread | None = None
        self._output_thread: threading.Thread | None = None
        self._target_pose: Dict[str, float] = {axis: 0.0 for axis in AXES}
        self._has_target_pose = False

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._camera = CameraStream(self._camera_index).start()
        self._worker_thread = threading.Thread(target=self._run_loop, daemon=True)
        self._output_thread = threading.Thread(target=self._output_loop, daemon=True)
        self._worker_thread.start()
        self._output_thread.start()

    def stop(self) -> None:
        self._running = False
        if self._camera is not None:
            self._camera.stop()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.5)
        if self._output_thread is not None and self._output_thread.is_alive():
            self._output_thread.join(timeout=1.0)
        self._client.close()
        if self._freetrack is not None:
            self._freetrack.close()

    def request_calibrate(self) -> None:
        with self._lock:
            self._calibrate_requested = True

    def toggle_pause(self) -> bool:
        with self._lock:
            self._paused = not self._paused
            return self._paused

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = bool(paused)

    def apply_profile(self, profile: TrackingProfile) -> None:
        with self._lock:
            self._profile = profile
            self._filter_bank.update_params(profile.min_cutoff, profile.beta, profile.d_cutoff)
            self._curve = ResponseCurve(
                deadzone=profile.deadzone,
                limit=profile.yaw_limit,
                max_output=profile.max_yaw_angle,
                exponent=profile.curve_exponent,
            )
            self._gaze.update_params(profile.eye_gaze_max_angle, profile.eye_gaze_deadzone)
            self._client.reconfigure(profile.opentrack_ip, profile.opentrack_port)
            if profile.output_mode == "freetrack":
                if self._freetrack is None:
                    self._freetrack = FreeTrackClient(PREVIEW_WIDTH, PREVIEW_HEIGHT)
            elif self._freetrack is not None:
                self._freetrack.close()
                self._freetrack = None

    def get_snapshot(self) -> TrackingSnapshot:
        with self._lock:
            return self._snapshot

    def _compute_output_pose(self, cal_pose: Dict[str, float], profile: TrackingProfile, curve: ResponseCurve) -> Tuple[Dict[str, float], Dict[str, float]]:
        final_in: Dict[str, float] = {}
        for axis in AXES:
            val = -cal_pose[axis] if profile.axes_inverted.get(axis, False) else cal_pose[axis]
            if axis == "yaw" and not profile.use_response_curve:
                val *= profile.yaw_sensitivity
            final_in[axis] = val

        out: Dict[str, float] = {}
        for axis in AXES:
            if not profile.axes_enabled.get(axis, False):
                out[axis] = 0.0
            elif axis == "yaw" and profile.use_response_curve:
                out[axis] = curve.map_value(final_in["yaw"])
            else:
                out[axis] = final_in[axis]

        return final_in, out

    def _draw_ar_overlay(
        self,
        frame: np.ndarray,
        face_landmarks,
        face_2d: np.ndarray,
        rvec: np.ndarray,
        tvec: np.ndarray,
        cam_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
        show_landmarks: bool,
        show_axes: bool,
    ) -> None:
        img_h, img_w = frame.shape[:2]
        if show_landmarks:
            # Draw subtle AR face contour dots + PnP anchor points
            for lm in face_landmarks.landmark[::4]:
                px, py = int(lm.x * img_w), int(lm.y * img_h)
                cv2.circle(frame, (px, py), 1, (180, 220, 80), -1)
            for pt in face_2d:
                cv2.circle(frame, (int(pt[0]), int(pt[1])), 4, (0, 255, 255), -1)

        if show_axes:
            img_pts, _ = cv2.projectPoints(AXIS_3D, rvec, tvec, cam_matrix, dist_coeffs)
            nose = (int(face_2d[0][0]), int(face_2d[0][1]))
            cv2.line(frame, nose, tuple(img_pts[0].ravel().astype(int)), (0, 0, 255), 3)
            cv2.line(frame, nose, tuple(img_pts[1].ravel().astype(int)), (0, 255, 0), 3)
            cv2.line(frame, nose, tuple(img_pts[2].ravel().astype(int)), (255, 0, 0), 3)

    def _run_loop(self) -> None:
        mp_face_mesh = mp.solutions.face_mesh
        face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        mp_drawing = mp.solutions.drawing_utils
        mp_drawing_styles = mp.solutions.drawing_styles
        profiler = LatencyProfiler()

        last_seq = 0
        prev_time = 0.0
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)
        prev_rvec: np.ndarray | None = None
        prev_tvec: np.ndarray | None = None
        prev_angles: Dict[str, float] | None = None
        last_valid_t = 0.0

        try:
            while self._running and self._camera is not None:
                latest = self._camera.read_latest(last_seq, timeout=0.5)
                if latest is None:
                    with self._lock:
                        if not self._running:
                            break
                        self._snapshot = TrackingSnapshot(camera_error=True)
                    time.sleep(0.05)
                    continue

                frame, t_capture, last_seq = latest

                with self._lock:
                    profile = self._profile
                    curve = self._curve
                    paused = self._paused

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                t_inf_start = time.perf_counter()
                rgb_frame.flags.writeable = False
                results = face_mesh.process(rgb_frame)
                rgb_frame.flags.writeable = True
                t_inf_end = time.perf_counter()

                inference_ms = (t_inf_end - t_inf_start) * 1000.0
                pnp_udp_ms = 0.0
                total_ms = (t_inf_end - t_capture) * 1000.0

                img_h, img_w = frame.shape[:2]
                focal_length = float(img_w)
                cam_matrix = np.array(
                    [
                        [focal_length, 0.0, img_w / 2.0],
                        [0.0, focal_length, img_h / 2.0],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=np.float64,
                )

                tracking_active = False
                pose_in = {a: 0.0 for a in AXES}
                pose_out = {a: 0.0 for a in AXES}

                if results.multi_face_landmarks:
                    face_landmarks = results.multi_face_landmarks[0]
                    face_2d = np.array(
                        [
                            (int(face_landmarks.landmark[idx].x * img_w), int(face_landmarks.landmark[idx].y * img_h))
                            for idx in LANDMARK_INDICES
                        ],
                        dtype=np.float64,
                    )

                    t_pnp_start = time.perf_counter()
                    use_guess = prev_rvec is not None and prev_tvec is not None and (t_pnp_start - last_valid_t) < 0.5
                    if use_guess:
                        rvec_in, tvec_in = prev_rvec.copy(), prev_tvec.copy()
                        success_pnp, rvec, tvec = cv2.solvePnP(
                            MODEL_POINTS,
                            face_2d,
                            cam_matrix,
                            dist_coeffs,
                            rvec=rvec_in,
                            tvec=tvec_in,
                            useExtrinsicGuess=True,
                            flags=cv2.SOLVEPNP_ITERATIVE,
                        )
                    else:
                        success_pnp, rvec, tvec = cv2.solvePnP(
                            MODEL_POINTS,
                            face_2d,
                            cam_matrix,
                            dist_coeffs,
                            flags=cv2.SOLVEPNP_ITERATIVE,
                        )

                    if success_pnp and float(tvec[2][0]) > 5.0:
                        rmat, _ = cv2.Rodrigues(rvec)
                        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

                        raw_pose = {
                            "pitch": float(angles[0]),
                            "yaw": float(angles[1]),
                            "roll": float(angles[2]),
                            "x": float(tvec[0][0]),
                            "y": float(-tvec[1][0]),
                            "z": float(tvec[2][0]),
                        }

                        now = time.perf_counter()
                        # Reject single-frame PnP mirror-flip / outlier spikes (>35 deg jump in <100ms)
                        is_spike = (
                            prev_angles is not None
                            and (now - last_valid_t) < 0.15
                            and abs(raw_pose["yaw"] - prev_angles["yaw"]) > 35.0
                        )
                        if not is_spike:
                            prev_rvec, prev_tvec = rvec.copy(), tvec.copy()
                            prev_angles = {"yaw": raw_pose["yaw"], "pitch": raw_pose["pitch"], "roll": raw_pose["roll"]}
                            last_valid_t = now
                            smoothed = self._filter_bank.filter_pose(raw_pose, now)
                        else:
                            smoothed = self._filter_bank.filter_pose(
                                {**raw_pose, **prev_angles}, now
                            )

                        with self._lock:
                            if self._calibrate_requested:
                                self._offsets = dict(smoothed)
                                self._gaze.calibrate()
                                self._calibrate_requested = False
                            cal_pose = {axis: smoothed[axis] - self._offsets[axis] for axis in AXES}

                        pose_in, pose_out = self._compute_output_pose(cal_pose, profile, curve)

                        if profile.eye_gaze_enabled and profile.axes_enabled.get("yaw", False):
                            gaze_yaw, _blinking = self._gaze.estimate_yaw_offset(
                                face_landmarks.landmark,
                                now,
                                invert_yaw=profile.axes_inverted.get("yaw", True),
                            )
                            pose_out["yaw"] += gaze_yaw

                        if not paused:
                            if profile.output_mode == "freetrack":
                                with self._lock:
                                    self._target_pose = dict(pose_out)
                                    self._has_target_pose = True
                            else:
                                self._client.send(pose_out)

                        t_udp_done = time.perf_counter()
                        pnp_udp_ms = (t_udp_done - t_pnp_start) * 1000.0
                        total_ms = (t_udp_done - t_capture) * 1000.0

                        if profile.show_landmarks:
                            mp_drawing.draw_landmarks(
                                image=frame,
                                landmark_list=face_landmarks,
                                connections=mp_face_mesh.FACEMESH_TESSELATION,
                                landmark_drawing_spec=None,
                                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style(),
                            )
                            if profile.eye_gaze_enabled and len(face_landmarks.landmark) > RIGHT_IRIS_CENTER:
                                for iris_idx in (LEFT_IRIS_CENTER, RIGHT_IRIS_CENTER):
                                    ilm = face_landmarks.landmark[iris_idx]
                                    cv2.circle(frame, (int(ilm.x * img_w), int(ilm.y * img_h)), 3, (255, 160, 50), -1)

                        self._draw_ar_overlay(
                            frame,
                            face_landmarks,
                            face_2d,
                            rvec,
                            tvec,
                            cam_matrix,
                            dist_coeffs,
                            show_landmarks=profile.show_landmarks,
                            show_axes=profile.show_axes,
                        )
                        tracking_active = True

                profiler.update(inference_ms, pnp_udp_ms, total_ms)

                mirrored = cv2.flip(frame, 1)
                if mirrored.shape[1] != PREVIEW_WIDTH or mirrored.shape[0] != PREVIEW_HEIGHT:
                    mirrored = cv2.resize(mirrored, (PREVIEW_WIDTH, PREVIEW_HEIGHT), interpolation=cv2.INTER_LINEAR)

                rgba = cv2.cvtColor(mirrored, cv2.COLOR_BGR2RGBA)
                rgba_float = (rgba.astype(np.float32) * (1.0 / 255.0)).ravel()

                curr_time = time.perf_counter()
                fps = 1.0 / (curr_time - prev_time) if (prev_time > 0.0 and curr_time > prev_time) else 0.0
                prev_time = curr_time

                active_client = (
                    self._freetrack
                    if (profile.output_mode == "freetrack" and self._freetrack is not None)
                    else self._client
                )
                with self._lock:
                    self._snapshot = TrackingSnapshot(
                        frame_rgba=rgba_float,
                        tracking_active=tracking_active,
                        paused=paused,
                        camera_error=False,
                        fps=fps,
                        pose_in=pose_in,
                        pose_out=pose_out,
                        latency=dict(profiler.metrics),
                        packets_sent=active_client.packets_sent,
                        udp_error=active_client.last_error,
                        output_mode=profile.output_mode,
                        freetrack_dll_found=self._freetrack is not None and self._freetrack.dll_dir is not None,
                    )
        finally:
            face_mesh.close()

    def _output_loop(self) -> None:
        """120 Hz interpolator for Direct FreeTrack so 30 FPS camera feels silky smooth in 60-144 Hz games."""
        interp_pose: Dict[str, float] = {axis: 0.0 for axis in AXES}
        initialized = False
        last_t = time.perf_counter()
        tick_s = 1.0 / 120.0
        tau_s = 0.045

        while self._running:
            now = time.perf_counter()
            dt = max(now - last_t, 1e-4)
            last_t = now

            with self._lock:
                mode = self._profile.output_mode
                paused = self._paused
                has_target = self._has_target_pose
                target = dict(self._target_pose) if has_target else None
                ft_client = self._freetrack

            if mode == "freetrack" and ft_client is not None and not paused and target is not None:
                if not initialized:
                    interp_pose = dict(target)
                    initialized = True
                else:
                    alpha = 1.0 - math.exp(-dt / tau_s)
                    for axis in AXES:
                        interp_pose[axis] += alpha * (target[axis] - interp_pose[axis])
                ft_client.send(interp_pose)

            elapsed = time.perf_counter() - now
            sleep_for = tick_s - elapsed
            if sleep_for > 0.0:
                time.sleep(sleep_for)
