import math
import socket
import struct
import threading
import time

import cv2
import mediapipe as mp
import numpy as np

# OpenTrack UDP settings
OPENTRACK_IP = "127.0.0.1"
OPENTRACK_PORT = 4242

# One-Euro Filter parameters (adaptive jitter vs. latency smoothing)
# Lower min_cutoff -> less jitter at rest; higher beta -> less lag on fast turns
ONE_EURO_MIN_CUTOFF = 1.0
ONE_EURO_BETA = 0.05
ONE_EURO_D_CUTOFF = 1.0

YAW_SENSITIVITY = 3.5

INVERT_YAW = True     
INVERT_PITCH = False  
INVERT_ROLL = False   
INVERT_X = True     
INVERT_Y = False      
INVERT_Z = False      

USE_YAW = True      
USE_PITCH = False   
USE_ROLL = False    
USE_X = False       
USE_Y = False      
USE_Z = False      
MAP_YAW_SENSITIVE = True         
YAW_LIMIT = 8.0                 
MAX_YAW_ANGLE = 80.0


sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
dest_addr = (OPENTRACK_IP, OPENTRACK_PORT)

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

model_points = np.array([
    (0.0, 0.0, 0.0),            
    (0.0, 11.0, -3.0),          
    (4.5, -4.5, -6.0),          
    (-4.5, -4.5, -6.0),         
    (3.0, 5.0, -5.0),           
    (-3.0, 5.0, -5.0)          
], dtype=np.float64)
LANDMARK_INDICES = [4, 152, 33, 263, 61, 291]

class OneEuroFilter:
    """Adaptive speed-based low-pass filter (Casiez et al., CHI 2012)."""

    def __init__(self, min_cutoff=1.0, beta=0.05, d_cutoff=1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    @staticmethod
    def _smoothing_factor(dt, cutoff):
        r = 2.0 * math.pi * cutoff * dt
        return r / (r + 1.0)

    def __call__(self, x, t):
        if self._t_prev is None:
            self._x_prev = float(x)
            self._dx_prev = 0.0
            self._t_prev = float(t)
            return self._x_prev

        dt = max(float(t) - self._t_prev, 1e-6)
        self._t_prev = float(t)

        # Estimate and smooth velocity (derivative)
        dx = (float(x) - self._x_prev) / dt
        a_d = self._smoothing_factor(dt, self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        # Adapt cutoff frequency based on current speed
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._smoothing_factor(dt, cutoff)
        x_hat = a * float(x) + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat


class CameraStream:
    """Dedicated capture thread keeping only the latest frame to minimize lag."""

    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._frame = None
        self._timestamp = 0.0
        self._seq = 0
        self._stopped = False
        self._failed = False
        self._thread = threading.Thread(target=self._reader, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def _reader(self):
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

    def read_latest(self, last_seq, timeout=1.0):
        """Wait for a frame newer than last_seq; returns (frame, ts, seq) or None."""
        with self._cond:
            if self._seq == last_seq and not self._stopped and not self._failed:
                self._cond.wait(timeout=timeout)
            if self._stopped or self._failed or self._frame is None:
                return None
            return self._frame.copy(), self._timestamp, self._seq

    def stop(self):
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self.cap.release()


class LatencyProfiler:
    """Tracks smoothed per-stage pipeline latency in milliseconds."""

    def __init__(self, alpha=0.15):
        self.alpha = alpha
        self.metrics = {
            "inference_ms": 0.0,
            "pnp_udp_ms": 0.0,
            "total_ms": 0.0,
        }
        self._initialized = False

    def update(self, inference_ms, pnp_udp_ms, total_ms):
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
        for k, v in sample.items():
            self.metrics[k] = a * v + (1.0 - a) * self.metrics[k]


AXES = ("yaw", "pitch", "roll", "x", "y", "z")
pose_filters = {
    axis: OneEuroFilter(
        min_cutoff=ONE_EURO_MIN_CUTOFF,
        beta=ONE_EURO_BETA,
        d_cutoff=ONE_EURO_D_CUTOFF,
    )
    for axis in AXES
}
offsets = {axis: 0.0 for axis in AXES}
should_calibrate = False

camera = CameraStream(0).start()
profiler = LatencyProfiler()

prev_time = 0.0
fps = 0.0
last_seq = 0

print("Head Tracking System")
print(f"-> Data sent via UDP: {OPENTRACK_IP}:{OPENTRACK_PORT}")
print("-> Press 'C' to calibrate (Reset Head Position).")
print("-> Press 'Q' or 'ESC' to exit.")

try:
    while True:
        latest = camera.read_latest(last_seq, timeout=1.0)
        if latest is None:
            print("Camera image error")
            break
        frame, t_capture, last_seq = latest

        tracking_active = False

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        t_inf_start = time.perf_counter()
        rgb_frame.flags.writeable = False
        results = face_mesh.process(rgb_frame)
        rgb_frame.flags.writeable = True
        t_inf_end = time.perf_counter()
        inference_ms = (t_inf_end - t_inf_start) * 1000.0
        pnp_udp_ms = 0.0
        total_ms = (t_inf_end - t_capture) * 1000.0

        img_h, img_w, img_c = frame.shape

        focal_length = img_w
        cam_matrix = np.array([
            [focal_length, 0, img_w / 2],
            [0, focal_length, img_h / 2],
            [0, 0, 1]
        ], dtype=np.float64)

        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]

            face_2d = []
            for idx in LANDMARK_INDICES:
                lm = face_landmarks.landmark[idx]
                x, y = int(lm.x * img_w), int(lm.y * img_h)
                face_2d.append((x, y))

                cv2.circle(frame, (x, y), 4, (0, 255, 255), -1)

            face_2d = np.array(face_2d, dtype=np.float64)

            t_pnp_start = time.perf_counter()
            success_pnp, rvec, tvec = cv2.solvePnP(model_points, face_2d, cam_matrix, dist_coeffs)

            if success_pnp:
                rmat, _ = cv2.Rodrigues(rvec)

                angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

                raw_pose = {
                    "pitch": angles[0],
                    "yaw": angles[1],
                    "roll": angles[2],
                    "x": tvec[0][0],
                    "y": -tvec[1][0],
                    "z": tvec[2][0],
                }

                now = time.perf_counter()
                smoothed = {
                    axis: pose_filters[axis](raw_pose[axis], now)
                    for axis in AXES
                }

                if should_calibrate:
                    offsets = dict(smoothed)
                    should_calibrate = False
                    print("Head position reset!")

                cal_yaw = smoothed["yaw"] - offsets["yaw"]
                cal_pitch = smoothed["pitch"] - offsets["pitch"]
                cal_roll = smoothed["roll"] - offsets["roll"]
                cal_x = smoothed["x"] - offsets["x"]
                cal_y = smoothed["y"] - offsets["y"]
                cal_z = smoothed["z"] - offsets["z"]

                final_yaw = -cal_yaw if INVERT_YAW else cal_yaw
                if not MAP_YAW_SENSITIVE:
                    final_yaw = final_yaw * YAW_SENSITIVITY

                final_pitch = -cal_pitch if INVERT_PITCH else cal_pitch
                final_roll = -cal_roll if INVERT_ROLL else cal_roll
                final_x = -cal_x if INVERT_X else cal_x
                final_y = -cal_y if INVERT_Y else cal_y
                final_z = -cal_z if INVERT_Z else cal_z

                if MAP_YAW_SENSITIVE and USE_YAW:
                    clamped_yaw = max(-YAW_LIMIT, min(YAW_LIMIT, final_yaw))
                    out_yaw = (clamped_yaw / YAW_LIMIT) * MAX_YAW_ANGLE

                    out_pitch = 0.0
                    out_roll = 0.0
                    out_x = 0.0
                    out_y = 0.0
                    out_z = 0.0
                else:
                    out_yaw = final_yaw if USE_YAW else 0.0
                    out_pitch = final_pitch if USE_PITCH else 0.0
                    out_roll = final_roll if USE_ROLL else 0.0
                    out_x = final_x if USE_X else 0.0
                    out_y = final_y if USE_Y else 0.0
                    out_z = final_z if USE_Z else 0.0

                try:
                    packet = struct.pack('dddddd', out_yaw, out_pitch, out_roll, out_x, out_y, out_z)
                    sock.sendto(packet, dest_addr)
                except Exception as e:
                    print(f"UDP Send Error: {e}")

                t_udp_done = time.perf_counter()
                pnp_udp_ms = (t_udp_done - t_pnp_start) * 1000.0
                total_ms = (t_udp_done - t_capture) * 1000.0

                axis_3d = np.array([
                    (8.0, 0.0, 0.0),
                    (0.0, 8.0, 0.0),
                    (0.0, 0.0, 8.0)
                ], dtype=np.float64)

                img_pts, _ = cv2.projectPoints(axis_3d, rvec, tvec, cam_matrix, dist_coeffs)

                nose_pixel = (int(face_2d[0][0]), int(face_2d[0][1]))

                cv2.line(frame, nose_pixel, tuple(img_pts[0].ravel().astype(int)), (0, 0, 255), 3)
                cv2.line(frame, nose_pixel, tuple(img_pts[1].ravel().astype(int)), (0, 255, 0), 3)
                cv2.line(frame, nose_pixel, tuple(img_pts[2].ravel().astype(int)), (255, 0, 0), 3)

                tracking_active = True

        profiler.update(inference_ms, pnp_udp_ms, total_ms)

        mirrored_frame = cv2.flip(frame, 1)

        if tracking_active:
            cv2.putText(mirrored_frame, f"Yaw: {final_yaw:.2f}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(mirrored_frame, f"Pitch: {final_pitch:.2f}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(mirrored_frame, f"Roll: {final_roll:.2f}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(mirrored_frame, f"X: {final_x:.2f} cm", (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.putText(mirrored_frame, f"Y: {final_y:.2f} cm", (20, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.putText(mirrored_frame, f"Z: {final_z:.2f} cm", (20, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        curr_time = time.perf_counter()
        time_diff = curr_time - prev_time
        fps = 1.0 / time_diff if (prev_time > 0 and time_diff > 0) else 0.0
        prev_time = curr_time

        m = profiler.metrics
        cv2.putText(mirrored_frame, f"FPS: {int(fps)}", (img_w - 190, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(mirrored_frame, f"Latency: {m['total_ms']:.1f} ms", (img_w - 190, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.putText(mirrored_frame, f"MP:{m['inference_ms']:.1f} PnP:{m['pnp_udp_ms']:.1f}", (img_w - 190, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        cv2.putText(mirrored_frame, "C: Calibrate | Q: Quit", (20, img_h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow('Kafa Takip Sistemi (Head Tracker)', mirrored_frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('c'):
            should_calibrate = True
finally:
    camera.stop()
    cv2.destroyAllWindows()
    sock.close()
    print("Head Tracking System Closed.")
