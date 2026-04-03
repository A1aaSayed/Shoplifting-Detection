import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

def preprocess_video(video_path):
    MAX_FRAMES = 20
    IMG_SIZE = 128
    
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    step = max(total_frames // MAX_FRAMES, 1)
    
    frames = []
    for i in range(MAX_FRAMES):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * step)
        ret, frame = cap.read()
        
        if not ret:
            break
            
        frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
        
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        frames.append(frame)
        
    cap.release()

    frames = np.array(frames, dtype=np.float32)

    if len(frames) < MAX_FRAMES:
        padding_shape = (MAX_FRAMES - len(frames), IMG_SIZE, IMG_SIZE, 3)
        padding = np.zeros(padding_shape, dtype=np.float32)
        frames = np.concatenate([frames, padding], axis=0)

    frames = preprocess_input(frames)
    
    return np.expand_dims(frames, axis=0)