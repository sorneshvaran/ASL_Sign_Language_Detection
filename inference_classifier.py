import pickle
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']

base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    running_mode=vision.RunningMode.IMAGE
)
detector = vision.HandLandmarker.create_from_options(options)

# Hand landmark connections (same as MediaPipe HAND_CONNECTIONS)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),       # Index
    (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),# Ring
    (0, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (5, 9), (9, 13), (13, 17),            # Palm
]

def draw_hand_landmarks(image, landmarks, connections):
    """Draw hand landmarks and connections on the image."""
    h, w, _ = image.shape
    # Convert normalized landmarks to pixel coordinates
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    # Draw connections
    for start_idx, end_idx in connections:
        cv2.line(image, points[start_idx], points[end_idx], (0, 255, 0), 2)

    # Draw landmark points
    for point in points:
        cv2.circle(image, point, 5, (0, 0, 255), -1)
        cv2.circle(image, point, 5, (255, 255, 255), 1)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    H, W, _ = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

    results = detector.detect(mp_image)

    data_aux = []
    x_ = []
    y_ = []

    if results.hand_landmarks:
        hand_landmarks = results.hand_landmarks[0]

        # Draw landmarks manually
        draw_hand_landmarks(frame, hand_landmarks, HAND_CONNECTIONS)

        x_ = []
        y_ = []
        z_ = []
        for landmark in hand_landmarks:
            x_.append(landmark.x)
            y_.append(landmark.y)
            z_.append(landmark.z)

        # --- ADVANCED NORMALIZATION (Translation + Scale) ---
        data_aux = []
        for landmark in hand_landmarks:
            data_aux.append(landmark.x - min(x_))
            data_aux.append(landmark.y - min(y_))
            data_aux.append(landmark.z - min(z_))

        max_value = max(data_aux)
        if max_value > 0:
            data_aux = [val / max_value for val in data_aux]
        # --- END NORMALIZATION ---

        x1 = int(min(x_) * W) - 10
        y1 = int(min(y_) * H) - 10
        x2 = int(max(x_) * W) + 10
        y2 = int(max(y_) * H) + 10

        prediction = model.predict([np.asarray(data_aux)])
        predicted_character = prediction[0]

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
        cv2.putText(frame, predicted_character, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3, cv2.LINE_AA)

    cv2.imshow('ASL Detector', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()