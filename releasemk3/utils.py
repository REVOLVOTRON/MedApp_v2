import os
import cv2
import torch
import numpy as np
from config import IMG_SIZE, DEVICE

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.',1)[1].lower() in {'png','jpg','jpeg'}

def load_image_array(file_path):
    return cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)

def prepare_tensor(img):
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_norm = img_resized / 255.0
    img_norm = (img_norm - img_norm.mean()) / (img_norm.std() + 1e-8)
    tensor = torch.tensor(img_norm).unsqueeze(0).unsqueeze(0).float().to(DEVICE)
    return tensor

def extract_keypoints(heatmaps, orig_shape):
    keypoints = []
    for hm in heatmaps:
        y, x = np.unravel_index(np.argmax(hm), hm.shape)
        if 1 < x < hm.shape[1]-1 and 1 < y < hm.shape[0]-1:
            dx = hm[y, x+1] - hm[y, x-1]
            dy = hm[y+1, x] - hm[y-1, x]
            x += np.sign(dx)*0.25
            y += np.sign(dy)*0.25
        keypoints.append([x, y])
    keypoints = np.array(keypoints)
    keypoints[:,0] *= orig_shape[1]/IMG_SIZE
    keypoints[:,1] *= orig_shape[0]/IMG_SIZE
    return keypoints