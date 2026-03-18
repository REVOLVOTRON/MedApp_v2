import torch
import torch.nn as nn
from config import MODEL_PATH, NUM_KEYPOINTS, DEVICE

def conv_block(in_c, out_c):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, 3, padding=1),
        nn.BatchNorm2d(out_c),
        nn.ReLU(),
        nn.Conv2d(out_c, out_c, 3, padding=1),
        nn.BatchNorm2d(out_c),
        nn.ReLU(),
    )

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = conv_block(1, 64)
        self.c2 = conv_block(64, 128)
        self.c3 = conv_block(128, 256)
        self.c4 = conv_block(256, 512)
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.u1 = conv_block(512+256, 256)
        self.u2 = conv_block(256+128, 128)
        self.u3 = conv_block(128+64, 64)
        self.out = nn.Conv2d(64, NUM_KEYPOINTS, 1)

    def forward(self, x):
        c1 = self.c1(x)
        c2 = self.c2(self.pool(c1))
        c3 = self.c3(self.pool(c2))
        c4 = self.c4(self.pool(c3))
        u1 = self.up(c4)
        u1 = torch.cat([u1, c3], dim=1)
        u1 = self.u1(u1)
        u2 = self.up(u1)
        u2 = torch.cat([u2, c2], dim=1)
        u2 = self.u2(u2)
        u3 = self.up(u2)
        u3 = torch.cat([u3, c1], dim=1)
        u3 = self.u3(u3)
        return torch.sigmoid(self.out(u3))

# Загрузка модели
def load_model():
    model = UNet().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    return model