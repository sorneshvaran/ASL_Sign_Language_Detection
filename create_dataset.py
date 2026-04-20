import os
import pickle
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 1. Configure the MediaPipe Tasks API
MODEL_PATH = 'hand_landmarker.task'
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    running_mode=vision.RunningMode.IMAGE
)
detector = vision.HandLandmarker.create_from_options(options)

import random
random.seed(42) # For reproducibility

DATA_DIR = './asl_alphabet_train' 
MAX_IMAGES = 800 # Sample up to 800 diverse images per class

data = []
labels = []

print("Extracting NORMALIZED landmarks. This may take a few minutes...")

for dir_ in os.listdir(DATA_DIR):
    folder_path = os.path.join(DATA_DIR, dir_)
    if not os.path.isdir(folder_path):
        continue
        
    print(f"Processing class: {dir_}")
    
    # Get all valid images
    all_images = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    # Randomly select highly varied frames to prevent memorisation of similar sequential images
    if len(all_images) > MAX_IMAGES:
        sampled_images = random.sample(all_images, MAX_IMAGES)
    else:
        sampled_images = all_images
        
    for img_path in sampled_images:
            
        img = cv2.imread(os.path.join(folder_path, img_path))
        if img is None:
            continue
            
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        
        results = detector.detect(mp_image)
        
        if results.hand_landmarks:
            hand_landmarks = results.hand_landmarks[0]
            
            # --- ADVANCED NORMALIZATION (Translation + Scale) ---
            x_coords = [landmark.x for landmark in hand_landmarks]
            y_coords = [landmark.y for landmark in hand_landmarks]
            z_coords = [landmark.z for landmark in hand_landmarks]
            
            data_aux = []
            # 1. Translation: Shift coordinates so the minimum is 0
            for landmark in hand_landmarks:
                data_aux.append(landmark.x - min(x_coords))
                data_aux.append(landmark.y - min(y_coords))
                data_aux.append(landmark.z - min(z_coords))
                
            # 2. Scale: Divide all values by the maximum value to lock them between 0 and 1
            max_value = max(data_aux)
            if max_value > 0: # Prevent division by zero
                data_aux = [val / max_value for val in data_aux]
            # --- END NORMALIZATION ---

            data.append(data_aux)
            labels.append(dir_)

with open('data.pickle', 'wb') as f:
    pickle.dump({'data': data, 'labels': labels}, f)
    
print("Dataset created successfully! You can now train the classifier.")