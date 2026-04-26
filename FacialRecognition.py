import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import argparse
import math

# ----------------------------
# Helper Functions
# ----------------------------

def euclidean(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def eye_aspect_ratio(eye):
    p1,p2,p3,p4,p5,p6 = eye
    return (euclidean(p2,p6)+euclidean(p3,p5))/(2*euclidean(p1,p4)+1e-6)

def get_head_pose(image_size, lm):
    h, w = image_size
    idx = [1, 152, 33, 263, 61, 291]

    image_points = np.array([(lm[i].x*w, lm[i].y*h) for i in idx], dtype=np.float64)

    model_points = np.array([
        (0,0,0),(0,-63.6,-12.5),
        (-43.3,32.7,-26),(43.3,32.7,-26),
        (-28.9,-28.9,-24.1),(28.9,-28.9,-24.1)
    ])

    focal = w
    cam_matrix = np.array([[focal,0,w/2],[0,focal,h/2],[0,0,1]])
    dist = np.zeros((4,1))

    success, rot_vec, _ = cv2.solvePnP(model_points, image_points, cam_matrix, dist)

    if not success:
        return 0,0,0

    rmat,_ = cv2.Rodrigues(rot_vec)
    sy = math.sqrt(rmat[0,0]**2 + rmat[1,0]**2)

    if sy < 1e-6:
        pitch = math.atan2(-rmat[1,2], rmat[1,1])
        yaw = math.atan2(-rmat[2,0], sy)
        roll = 0
    else:
        pitch = math.atan2(rmat[2,1], rmat[2,2])
        yaw = math.atan2(-rmat[2,0], sy)
        roll = math.atan2(rmat[1,0], rmat[0,0])

    return np.degrees(yaw), np.degrees(pitch), np.degrees(roll)

# ----------------------------
# MAIN
# ----------------------------

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="my_face.mp4")
    parser.add_argument("--csv", type=str, default="out.csv")
    parser.add_argument("--annotated", type=str, default="out_annotated.mp4")
    parser.add_argument("--save_video", action="store_true")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.input)

    if not cap.isOpened():
        print("❌ ERROR: Cannot open video")
        return

    width = int(cap.get(3))
    height = int(cap.get(4))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    writer = None
    if args.save_video:
        writer = cv2.VideoWriter(args.annotated,
                                 cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (width, height))

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

    LEFT_EYE = [33,160,158,133,153,144]
    RIGHT_EYE = [362,385,387,263,373,380]

    # ---- BLINK VARIABLES ----
    blink_state = False
    blink_count = 0
    blink_times = []
    closed_frames = 0

    results = []
    frame_idx = 0
    smooth_yaw = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        t_sec = frame_idx / fps

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(rgb)

        if result.multi_face_landmarks:
            lm = result.multi_face_landmarks[0].landmark

            left_eye = [(lm[i].x*width, lm[i].y*height) for i in LEFT_EYE]
            right_eye = [(lm[i].x*width, lm[i].y*height) for i in RIGHT_EYE]

            ear = (eye_aspect_ratio(left_eye)+eye_aspect_ratio(right_eye))/2
            yaw, pitch, roll = get_head_pose((height,width), lm)

            # ---- SMOOTH YAW ----
            smooth_yaw = 0.8*yaw + 0.2*smooth_yaw
            yaw = smooth_yaw

            # ---- BLINK LOGIC ----
            if ear < 0.23:
                closed_frames += 1
                if not blink_state:
                    blink_state = True
            else:
                if blink_state and closed_frames >= 2:
                    blink_count += 1
                    blink_times.append(t_sec)
                blink_state = False
                closed_frames = 0

            blink_times = [b for b in blink_times if (t_sec - b) <= 60]
            blink_rate = len(blink_times)

            eyes_closed_warn = closed_frames >= 5

            # ---- HEAD DIRECTION ----
            if pitch > 10:
                vertical = "DOWN"
            elif pitch < -10:
                vertical = "UP"
            else:
                vertical = "STRAIGHT"

            if yaw > 20:
                horizontal = "LEFT"
            elif yaw < -20:
                horizontal = "RIGHT"
            else:
                horizontal = "CENTER"

            head_pose_label = f"{vertical}-{horizontal}"

            # ---- STATUS ----
            if eyes_closed_warn:
                status = "DROWSY"
                color = (0,0,255)
            elif abs(yaw) > 25 or abs(pitch) > 15:
                status = "DISTRACTED"
                color = (0,165,255)
            else:
                status = "FOCUSED"
                color = (0,255,0)

            # ---- ATTENTION ----
            attention = 100 - (abs(yaw)*1.2 + abs(pitch)*1.0 +
                               max(0,0.25-ear)*250 +
                               max(0, blink_rate-20))
            attention = max(0, min(100, attention))

            # ---- DISPLAY ----
            cv2.putText(frame, f"EAR: {ear:.2f}", (20,40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0),2)

            cv2.putText(frame, f"Yaw: {yaw:.1f}", (20,70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0),2)

            cv2.putText(frame, f"Pitch: {pitch:.1f}", (20,100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0),2)

            cv2.putText(frame, f"Status: {status}", (20,130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            cv2.putText(frame, f"Attention: {int(attention)}%", (20,160),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

            cv2.putText(frame, f"Head: {head_pose_label}", (20,190),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            cv2.putText(frame, f"Blinks: {blink_count}", (20,220),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            cv2.putText(frame, f"Blink Rate: {blink_rate}/min", (20,250),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            if status == "DROWSY":
                cv2.putText(frame, "⚠ WARNING!", (20,280),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)

            # ---- SAVE DATA ----
            results.append([
                frame_idx, ear, yaw, pitch, roll,
                status, attention, blink_count, blink_rate, head_pose_label
            ])

        cv2.imshow("Driver Monitoring System", frame)

        if writer:
            writer.write(frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    df = pd.DataFrame(results, columns=[
        "frame","EAR","yaw","pitch","roll",
        "status","attention","blink_count","blink_rate","head_pose"
    ])

    df.to_csv(args.csv, index=False)
    print("✅ DONE - CSV & Video Saved")

if __name__ == "__main__":
    main()