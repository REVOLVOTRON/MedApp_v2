import torch

MODEL_PATH = "hip_model.pth"
IMG_SIZE = 256
NUM_KEYPOINTS = 8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")