import cv2
import mediapipe as mp
import numpy as np
import socket
import struct
import time

# OpenTrack UDP settings
OPENTRACK_IP = "127.0.0.1"
OPENTRACK_PORT = 4242


SMOOTHING = 0.20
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

smoothed_yaw = 0.0
smoothed_pitch = 0.0
smoothed_roll = 0.0
smoothed_x = 0.0
smoothed_y = 0.0
smoothed_z = 0.0
first_frame = True

offset_yaw = 0.0
offset_pitch = 0.0
offset_roll = 0.0
offset_x = 0.0
offset_y = 0.0
offset_z = 0.0
should_calibrate = False

cap = cv2.VideoCapture(0)

prev_time = 0
fps = 0

print("Head Tracking System")
print(f"-> Data sent via UDP: {OPENTRACK_IP}:{OPENTRACK_PORT}")
print("-> Press 'C' to calibrate (Reset Head Position).")
print("-> Press 'Q' or 'ESC' to exit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Camera image error")
        break

    tracking_active = False

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    rgb_frame.flags.writeable = False
    results = face_mesh.process(rgb_frame)
    rgb_frame.flags.writeable = True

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

        
        success_pnp, rvec, tvec = cv2.solvePnP(model_points, face_2d, cam_matrix, dist_coeffs)

        if success_pnp:
            rmat, _ = cv2.Rodrigues(rvec)

            angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

            raw_pitch = angles[0]
            raw_yaw = angles[1]
            raw_roll = angles[2]

            raw_x = tvec[0][0]
            raw_y = -tvec[1][0]  
            raw_z = tvec[2][0]
            if first_frame:
                smoothed_yaw = raw_yaw
                smoothed_pitch = raw_pitch
                smoothed_roll = raw_roll
                smoothed_x = raw_x
                smoothed_y = raw_y
                smoothed_z = raw_z
                first_frame = False
            else:
                smoothed_yaw = SMOOTHING * raw_yaw + (1 - SMOOTHING) * smoothed_yaw
                smoothed_pitch = SMOOTHING * raw_pitch + (1 - SMOOTHING) * smoothed_pitch
                smoothed_roll = SMOOTHING * raw_roll + (1 - SMOOTHING) * smoothed_roll
                smoothed_x = SMOOTHING * raw_x + (1 - SMOOTHING) * smoothed_x
                smoothed_y = SMOOTHING * raw_y + (1 - SMOOTHING) * smoothed_y
                smoothed_z = SMOOTHING * raw_z + (1 - SMOOTHING) * smoothed_z

            if should_calibrate:
                offset_yaw = smoothed_yaw
                offset_pitch = smoothed_pitch
                offset_roll = smoothed_roll
                offset_x = smoothed_x
                offset_y = smoothed_y
                offset_z = smoothed_z
                should_calibrate = False
                print("Head position reset!")

            cal_yaw = smoothed_yaw - offset_yaw
            cal_pitch = smoothed_pitch - offset_pitch
            cal_roll = smoothed_roll - offset_roll
            cal_x = smoothed_x - offset_x
            cal_y = smoothed_y - offset_y
            cal_z = smoothed_z - offset_z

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

    mirrored_frame = cv2.flip(frame, 1)

    if tracking_active:
        cv2.putText(mirrored_frame, f"Yaw: {final_yaw:.2f}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(mirrored_frame, f"Pitch: {final_pitch:.2f}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(mirrored_frame, f"Roll: {final_roll:.2f}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(mirrored_frame, f"X: {final_x:.2f} cm", (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(mirrored_frame, f"Y: {final_y:.2f} cm", (20, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(mirrored_frame, f"Z: {final_z:.2f} cm", (20, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    curr_time = time.time()
    time_diff = curr_time - prev_time
    fps = 1.0 / time_diff if (prev_time > 0 and time_diff > 0) else 0.0
    prev_time = curr_time
    cv2.putText(mirrored_frame, f"FPS: {int(fps)}", (img_w - 120, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.putText(mirrored_frame, "C: Calibrate | Q: Quit", (20, img_h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow('Kafa Takip Sistemi (Head Tracker)', mirrored_frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break
    elif key == ord('c'):
        should_calibrate = True

cap.release()
cv2.destroyAllWindows()
sock.close()
print("Head Tracking System Closed.")
