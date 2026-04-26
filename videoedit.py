import cv2
import numpy as np
import mediapipe as mp

# -------- NEW API --------
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# -------- LOAD FACE LANDMARK MODEL --------
BaseOptions = python.BaseOptions
FaceLandmarker = vision.FaceLandmarker
FaceLandmarkerOptions = vision.FaceLandmarkerOptions
VisionRunningMode = vision.RunningMode

# 🔥 Download model once:
# https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=VisionRunningMode.VIDEO,
    num_faces=1
)

landmarker = FaceLandmarker.create_from_options(options)

# -------- FUNCTIONS --------
def euclidean(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def eye_aspect_ratio(eye):
    p1, p2, p3, p4, p5, p6 = eye
    return (euclidean(p2, p6) + euclidean(p3, p5)) / (2 * euclidean(p1, p4) + 1e-6)

# -------- EYE INDEXES --------
LEFT_EYE = [33,160,158,133,153,144]
RIGHT_EYE = [362,385,387,263,373,380]

# -------- VIDEO --------
cap = cv2.VideoCapture(0)

frame_idx = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_idx += 1
    h, w = frame.shape[:2]

    # Convert to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = landmarker.detect_for_video(mp_image, frame_idx)

    eye_state = "Open"
    alert = "SAFE"

    if result.face_landmarks:
        lm = result.face_landmarks[0]

        left_eye = [(lm[i].x*w, lm[i].y*h) for i in LEFT_EYE]
        right_eye = [(lm[i].x*w, lm[i].y*h) for i in RIGHT_EYE]

        ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2

        if ear < 0.23:
            eye_state = "Closed"
            alert = "DROWSY!"

        # Display
        cv2.putText(frame, f"Eye: {eye_state}", (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0),2)

        cv2.putText(frame, f"ALERT: {alert}", (20,80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0,0,255) if alert!="SAFE" else (0,255,0),3)

    cv2.imshow("DMS New System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()