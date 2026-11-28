import os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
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

def extract_active_keypoints(rgb_frame):
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    hand_res = hand_detector.detect(mp_image)
    
    if not (hand_res.hand_landmarks and hand_res.handedness):
        return None
        
    pose_res = pose_detector.detect(mp_image)
    pose = np.array([[lm.x, lm.y, lm.z, lm.visibility] for lm in pose_res.pose_landmarks[0]]).flatten() if pose_res.pose_landmarks else np.zeros(33 * 4)
        
    lh, rh = np.zeros(21 * 3), np.zeros(21 * 3)
    for idx, handedness in enumerate(hand_res.handedness):
        label = handedness[0].category_name
        coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_res.hand_landmarks[idx]]).flatten()
        if label == 'Left':
            lh = coords
        elif label == 'Right':
            rh = coords
    combined = lh if np.any(lh) else rh
    return normalize_landmarks(pose, combined, combined)

def augment_sequence(seq):
    seq_arr = np.array(seq)
    augmented = [seq_arr]
    for scale in (0.92, 1.08):
        augmented.append(seq_arr * scale)
    for noise_lvl in (0.01, 0.02):
        augmented.append(seq_arr + np.random.normal(0, noise_lvl, seq_arr.shape))
    return augmented

DATA_PATH = 'my_videos'
ACTIONS = ('SALAM', 'MEN', 'AGRIMAQ')
SEQUENCE_LENGTH = 30

sequences = []
labels = []

for idx, action in enumerate(ACTIONS):
    action_dir = os.path.join(DATA_PATH, action)
    files = [f for f in os.listdir(action_dir) if f.lower().endswith(('.mp4', '.mov', '.avi', '.mkv'))]
    print(f"Emal edilir: {action} -> {len(files)} video")
    
    for video_name in files:
        cap = cv2.VideoCapture(os.path.join(action_dir, video_name))
        frames_kp = []
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            kp = extract_active_keypoints(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if kp is not None:
                frames_kp.append(kp)
        cap.release()
        
        if len(frames_kp) < 5:
            continue
            
        if len(frames_kp) >= SEQUENCE_LENGTH:
            indices = np.linspace(0, len(frames_kp) - 1, SEQUENCE_LENGTH, dtype=int)
            seq = [frames_kp[i] for i in indices]
        else:
            seq = frames_kp + [np.zeros(258) for _ in range(SEQUENCE_LENGTH - len(frames_kp))]
            
        for aug_seq in augment_sequence(seq):
            sequences.append(aug_seq)
            labels.append(idx)

print(f"\nCəmi yaradılan təlim nümunəsi: {len(sequences)}")

X = np.array(sequences)
y = to_categorical(labels, num_classes=3).astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=labels)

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

model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])
model.fit(X_train, y_train, epochs=50, validation_data=(X_test, y_test), verbose=1)

model.save_weights('sign_model.h5')
print("\n✅ SİZİN VİDEOLARLA MODEL HAZIRDIR!")
