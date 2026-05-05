import cv2
import mediapipe as mp
import numpy as np
import time
import winsound

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=1)

cap = cv2.VideoCapture(0)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

EAR_THRESHOLD = 0.22
MOUTH_THRESHOLD = 0.045
yawn_reset_time = 10

EYE_CLOSED_TIME = 2.0
YAWN_TIME = 1.5
YAWN_LIMIT = 3

eye_closed_start = None
yawn_start = None
yawn_count = 0
last_yawn_time = 0

# NEW (control spam)
last_beep_time = 0
last_log_time = 0

def eye_aspect_ratio(landmarks, eye):
    pts = np.array([(landmarks[i].x, landmarks[i].y) for i in eye])
    A = np.linalg.norm(pts[1] - pts[5])
    B = np.linalg.norm(pts[2] - pts[4])
    C = np.linalg.norm(pts[0] - pts[3])
    return (A + B) / (2.0 * C)

def mouth_open(landmarks):
    return abs(landmarks[13].y - landmarks[14].y)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # flip FIRST

    # HEADER
    cv2.rectangle(frame, (0, 0), (640, 40), (0, 0, 0), -1)
    cv2.putText(frame, "Driver Fatigue Monitoring System",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    fatigue = False

    if result.multi_face_landmarks:
        for face_landmarks in result.multi_face_landmarks:

            lm = face_landmarks.landmark

            # -------- EYE --------
            ear = (eye_aspect_ratio(lm, LEFT_EYE) +
                   eye_aspect_ratio(lm, RIGHT_EYE)) / 2

            if ear < EAR_THRESHOLD:
                if eye_closed_start is None:
                    eye_closed_start = time.time()
                elif time.time() - eye_closed_start > EYE_CLOSED_TIME:
                    fatigue = True
                    cv2.putText(frame, "DROWSY (EYES CLOSED)", (30, 70),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            else:
                eye_closed_start = None

            # -------- MOUTH --------
            mouth_dist = mouth_open(lm)

            if mouth_dist > MOUTH_THRESHOLD:
                if yawn_start is None:
                    yawn_start = time.time()
                elif time.time() - yawn_start > YAWN_TIME:
                    if time.time() - last_yawn_time > 2:
                        yawn_count += 1
                        last_yawn_time = time.time()
            else:
                yawn_start = None

            # Reset yawns after inactivity
            if time.time() - last_yawn_time > yawn_reset_time:
                yawn_count = 0

            # -------- DISPLAY --------
            cv2.putText(frame, f"Yawns: {yawn_count}", (30, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            cv2.putText(frame, f"EAR: {round(ear, 2)}", (30, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            if yawn_count >= YAWN_LIMIT:
                fatigue = True

    else:
        cv2.putText(frame, "NO FACE DETECTED", (30, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # -------- STATUS --------
    status = "ALERT" if fatigue else "NORMAL"
    cv2.putText(frame, f"Status: {status}", (30, 190),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 0, 255) if fatigue else (0, 255, 0), 2)

    # -------- ALERT --------
    if fatigue:
        cv2.putText(frame, "FATIGUE ALERT!", (30, 230),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

        # Controlled beep (every 2 sec)
        if time.time() - last_beep_time > 0.2:
            winsound.Beep(1000, 300)
            last_beep_time = time.time()

        # Controlled logging (every 3 sec)
        if time.time() - last_log_time > 3:
            with open("logs/fatigue_log.txt", "a") as f:
                f.write(f"{time.strftime('%H:%M:%S')} - FATIGUE DETECTED\n")
            last_log_time = time.time()

    cv2.imshow("Fatigue Detection", frame)

    if cv2.waitKey(1) & 0xFF in [ord('q'), 27]:
        break

cap.release()
cv2.destroyAllWindows()