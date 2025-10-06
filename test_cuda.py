import torch
import torchvision
import cv2
import numpy as np

def test_cuda():
    """Test CUDA availability and GPU info"""
    print("🔥 Testing CUDA Support...")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        
        # Test tensor on GPU
        x = torch.rand(5, 3).cuda()
        print(f"Test tensor on GPU: {x.device}")
        print("✅ CUDA is working!")
    else:
        print("❌ CUDA not available")
    
    print(f"\nOpenCV version: {cv2.__version__}")
    print("✅ All dependencies loaded successfully!")

if __name__ == "__main__":
    test_cuda()
