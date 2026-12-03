"""
Simple real-time face and hand gesture detector using MediaPipe and OpenCV.

Dependencies:
    pip install mediapipe opencv-python

Run:
    python3 detect_face_hand_gestures.py
Press 'q' to quit.
"""

import cv2
import mediapipe as mp
from collections import namedtuple

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_detection

Gesture = namedtuple("Gesture", ["name", "fingers"])

FINGER_TIPS = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky


def count_fingers(hand_landmarks, handedness_label):
    """
    Returns number of extended fingers and a quick-guess gesture name.
    hand_landmarks: list of 21 normalized landmarks
    handedness_label: 'Left' or 'Right' from MediaPipe
    """
    lm = hand_landmarks.landmark
    fingers = []

    # Thumb: compare tip and IP/MCP x-coordinates depending on handedness
    # For camera coordinates (origin top-left): Rule below works well in practice.
    if handedness_label == "Right":
        fingers.append(1 if lm[4].x < lm[3].x else 0)
    else:
        fingers.append(1 if lm[4].x > lm[3].x else 0)

    # Other fingers: tip above PIP joint => finger is up
    for tip_idx, pip_idx in ((8, 6), (12, 10), (16, 14), (20, 18)):
        fingers.append(1 if lm[tip_idx].y < lm[pip_idx].y else 0)

    count = sum(fingers)

    # simple gesture heuristics
    if count == 0:
        name = "Fist"
    elif count == 5:
        name = "Open"
    elif count == 1 and fingers[1] == 1:
        name = "Point"
    elif count == 1 and fingers[0] == 1:
        name = "Thumbs"
    else:
        name = f"{count} fingers"

    return Gesture(name=name, fingers=count)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    # MediaPipe models
    hands = mp_hands.Hands(static_image_mode=False,
                           max_num_hands=2,
                           min_detection_confidence=0.6,
                           min_tracking_confidence=0.6)
    face = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.6)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Optional: flip for selfie view
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Face detection
        face_results = face.process(rgb)
        if face_results.detections:
            for det in face_results.detections:
                bbox = det.location_data.relative_bounding_box
                x1 = int(bbox.xmin * w)
                y1 = int(bbox.ymin * h)
                x2 = x1 + int(bbox.width * w)
                y2 = y1 + int(bbox.height * h)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                score = int(det.score[0] * 100)
                cv2.putText(frame, f"Face {score}%", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Hand detection & gesture recognition
        hand_results = hands.process(rgb)
        if hand_results.multi_hand_landmarks and hand_results.multi_handedness:
            for hand_landmarks, handedness in zip(hand_results.multi_hand_landmarks,
                                                  hand_results.multi_handedness):
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                label = handedness.classification[0].label  # 'Left' or 'Right'
                gesture = count_fingers(hand_landmarks, label)

                # bounding box for hand
                xs = [lm.x for lm in hand_landmarks.landmark]
                ys = [lm.y for lm in hand_landmarks.landmark]
                x_min = int(min(xs) * w) - 10
                x_max = int(max(xs) * w) + 10
                y_min = int(min(ys) * h) - 10
                y_max = int(max(ys) * h) + 10
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)

                cv2.putText(frame, f"{label} {gesture.name}", (x_min, y_min - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        cv2.imshow("Face & Hand Gesture Detector", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()