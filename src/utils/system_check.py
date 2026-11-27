"""
System Check Utility
Verifies GPU availability and estimates training feasibility
"""

import torch
import psutil
import platform
from pathlib import Path


def check_system():
    """Check system specifications and GPU availability"""
    
    print("=" * 70)
    print("SYSTEM CHECK - JASMINE FLOWER DETECTION")
    print("=" * 70)
    print()
    
    # Operating System
    print("Operating System:")
    print(f"  Platform: {platform.system()} {platform.release()}")
    print(f"  Processor: {platform.processor()}")
    print()
    
    # CPU
    print("CPU:")
    print(f"  Physical cores: {psutil.cpu_count(logical=False)}")
    print(f"  Logical cores: {psutil.cpu_count(logical=True)}")
    print()
    
    # RAM
    ram = psutil.virtual_memory()
    print("RAM:")
    print(f"  Total: {ram.total / (1024**3):.2f} GB")
    print(f"  Available: {ram.available / (1024**3):.2f} GB")
    print(f"  Used: {ram.used / (1024**3):.2f} GB ({ram.percent}%)")
    print()
    
    # PyTorch
    print("PyTorch:")
    print(f"  Version: {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    print()
    
    # GPU
    if torch.cuda.is_available():
        print("GPU Information:")
        print(f"  Device count: {torch.cuda.device_count()}")
        
        for i in range(torch.cuda.device_count()):
            print(f"\n  GPU {i}: {torch.cuda.get_device_name(i)}")
            props = torch.cuda.get_device_properties(i)
            print(f"    Total memory: {props.total_memory / (1024**3):.2f} GB")
            print(f"    CUDA capability: {props.major}.{props.minor}")
            
            # Current memory usage
            allocated = torch.cuda.memory_allocated(i) / (1024**3)
            reserved = torch.cuda.memory_reserved(i) / (1024**3)
            print(f"    Memory allocated: {allocated:.2f} GB")
            print(f"    Memory reserved: {reserved:.2f} GB")
        
        print()
        
        # Test GPU with dummy tensor
        print("Testing GPU with dummy computation...")
        try:
            device = torch.device('cuda:0')
            x = torch.randn(1000, 1000, device=device)
            y = torch.randn(1000, 1000, device=device)
            z = torch.matmul(x, y)
            torch.cuda.synchronize()
            print("  ✓ GPU test successful!")
        except Exception as e:
            print(f"  ✗ GPU test failed: {e}")
        
        print()
    else:
        print("⚠ WARNING: CUDA is not available!")
        print("  Training will run on CPU (much slower)")
        print()
        print("Possible reasons:")
        print("  1. No NVIDIA GPU detected")
        print("  2. CUDA drivers not installed")
        print("  3. PyTorch installed without CUDA support")
        print()
        print("To install PyTorch with CUDA support:")
        print("  Visit: https://pytorch.org/get-started/locally/")
        print()
    
    # Dataset check
    print("Dataset Check:")
    data_root = Path("D:/jasmine-flower-detection/dataset/cleaned")
    
    if data_root.exists():
        train_images = len(list((data_root / "train" / "images").glob("*.jpg")))
        val_images = len(list((data_root / "valid" / "images").glob("*.jpg")))
        test_images = len(list((data_root / "test" / "images").glob("*.jpg")))
        
        print(f"  Dataset root: {data_root}")
        print(f"  Train images: {train_images}")
        print(f"  Validation images: {val_images}")
        print(f"  Test images: {test_images}")
        print(f"  Total: {train_images + val_images + test_images}")
    else:
        print(f"  ✗ Dataset not found at: {data_root}")
    
    print()
    
    # Training recommendations
    print("=" * 70)
    print("TRAINING RECOMMENDATIONS")
    print("=" * 70)
    print()
    
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        
        print("Based on your system:")
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {gpu_memory:.2f} GB")
        print()
        
        if gpu_memory >= 8:
            print("Recommended settings:")
            print("  Batch size: 16 (should fit comfortably)")
            print("  Image size: 416×416")
            print("  Estimated time per epoch: 3-5 minutes")
            print("  Total training time (100 epochs): 5-8 hours")
        elif gpu_memory >= 6:
            print("Recommended settings:")
            print("  Batch size: 8-12")
            print("  Image size: 416×416")
            print("  Reduce batch size if OOM (Out of Memory) errors occur")
        else:
            print("Recommended settings:")
            print("  Batch size: 4-8")
            print("  Image size: 320×320 or 416×416")
            print("  Consider training on a system with more VRAM")
    else:
        print("⚠ CPU Training (Not Recommended):")
        print("  Batch size: 4-8")
        print("  Training will be extremely slow")
        print("  Consider using Google Colab or other cloud GPU services")
    
    print()
    print("=" * 70)


if __name__ == "__main__":
    check_system()
