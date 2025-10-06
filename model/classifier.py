import torch
import torch.nn as nn
from torchvision import models

def build_resnet(num_classes: int = 5):
    """
    Membuat model ResNet50 untuk klasifikasi sampah.
    """
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    # Ganti layer terakhir (FC) sesuai jumlah kelas
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
