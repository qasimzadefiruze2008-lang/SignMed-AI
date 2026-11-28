import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization

hand_detector = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path='hand_landmarker.task'),
        num_hands=2,
        min_hand_detection_confidence=0.4
    )
)
pose_detector = vision.PoseLandmarker.create_from_options(
    vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path='pose_landmarker_lite.task'),
        min_pose_detection_confidence=0.4
    )
)

model = Sequential([
    LSTM(64, return_sequences=True, activation='tanh', input_shape=(30, 258)),
    BatchNormalization(),
    Dropout(0.3),
    LSTM(64, return_sequences=False, activation='tanh'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dense(3, activation='softmax')
])
model.load_weights('sign_model.h5')

ACTIONS = ('SALAM', 'MEN', 'AGRIMAQ')

def normalize_landmarks(pose, lh, rh):
    if np.any(pose):
        p_reshaped = pose.reshape(33, 4)
        center_x = (p_reshaped[11, 0] + p_reshaped[12, 0]) / 2.0
        center_y = (p_reshaped[11, 1] + p_reshaped[12, 1]) / 2.0
        shoulder_dist = np.linalg.norm(p_reshaped[11, :2] - p_reshaped[12, :2]) + 1e-6
        
        p_reshaped[:, 0] = (p_reshaped[:, 0] - center_x) / shoulder_dist
        p_reshaped[:, 1] = (p_reshaped[:, 1] - center_y) / shoulder_dist
        pose = p_reshaped.flatten()
        
        for hand in (lh, rh):
            if np.any(hand):
                h_reshaped = hand.reshape(21, 3)
                h_reshaped[:, 0] = (h_reshaped[:, 0] - center_x) / shoulder_dist
                h_reshaped[:, 1] = (h_reshaped[:, 1] - center_y) / shoulder_dist
    return np.concatenate((pose, lh, rh))

def extract_keypoints_and_draw(frame, rgb_frame):
    h, w, _ = frame.shape
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    
    pose_res = pose_detector.detect(mp_image)
    pose = np.array([[lm.x, lm.y, lm.z, lm.visibility] for lm in pose_res.pose_landmarks[0]]).flatten() if pose_res.pose_landmarks else np.zeros(33 * 4)
        
    hand_res = hand_detector.detect(mp_image)
    lh, rh = np.zeros(21 * 3), np.zeros(21 * 3)
    hand_detected = False
    
    if hand_res.hand_landmarks and hand_res.handedness:
        hand_detected = True
        for idx, handedness in enumerate(hand_res.handedness):
            label = handedness[0].category_name
            landmarks = hand_res.hand_landmarks[idx]
            coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks]).flatten()
            if label == 'Left': lh = coords
            elif label == 'Right': rh = coords
            for lm in landmarks:
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (0, 255, 120), -1)
                
    combined = lh if np.any(lh) else rh
    return normalize_landmarks(pose, combined, combined), hand_detected

def build_sentence(words):
    word_set = set(words)
    if {'SALAM', 'MEN', 'AGRIMAQ'}.issubset(word_set):
        return "Salam, menim agrim var."
    elif {'MEN', 'AGRIMAQ'}.issubset(word_set):
        return "Menim agrim var."
    return " -> ".join(words)

sequence = []
sentence = []
probs = np.zeros(3)
threshold = 0.70

cap = cv2.VideoCapture(0)
while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
        
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    keypoints, hand_detected = extract_keypoints_and_draw(frame, rgb_frame)
    
    if not hand_detected:
        sequence = []
        probs = np.zeros(3)
    else:
        sequence.append(keypoints)
        sequence = sequence[-30:]
        
        if len(sequence) == 30:
            res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)
            probs = res[0]
            best_idx = np.argmax(probs)
            if probs[best_idx] > threshold:
                word = ACTIONS[best_idx]
                if not sentence or word != sentence[-1]:
                    sentence.append(word)
                sentence = sentence[-3:]

    h, w, _ = frame.shape
    cv2.rectangle(frame, (0, 0), (w, 60), (182, 119, 0), -1)
    display_text = build_sentence(sentence) if sentence else "Jest gosterin..."
    cv2.putText(frame, display_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
    
    for i, action in enumerate(ACTIONS):
        prob = probs[i]
        y_pos = 95 + i * 35
        cv2.rectangle(frame, (15, y_pos - 20), (15 + int(prob * 200), y_pos + 5), (0, 200, 100), -1)
        cv2.putText(frame, f"{action}: {prob*100:.0f}%", (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    
    cv2.imshow('SignMed AI - Canli Prototip', frame)
    key = cv2.waitKey(10) & 0xFF
    if key == ord('c'): sentence = []
    elif key == ord('q'): break

cap.release()
cv2.destroyAllWindows()
