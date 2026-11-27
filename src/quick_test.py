"""
Quick Test - Verify training pipeline works
Runs 2 epochs on a small subset to test everything
"""

import torch
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from train import Trainer


def quick_test():
    """Run a quick test of the training pipeline"""
    
    print("=" * 70)
    print("QUICK TEST - TRAINING PIPELINE VERIFICATION")
    print("=" * 70)
    print()
    print("This will run 2 epochs to verify everything works correctly.")
    print("Full training will be launched separately.")
    print()
    
    # Test configuration - reduced settings
    CONFIG = {
        'data_root': 'D:/jasmine-flower-detection/dataset/cleaned',
        'output_dir': 'D:/jasmine-flower-detection/runs/test_run',
        'batch_size': 8,  # Smaller batch for testing
        'num_epochs': 2,  # Only 2 epochs for quick test
        'learning_rate': 0.001,
        'image_size': 416,
        'grid_size': 13,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'num_workers': 2,  # Reduced workers for testing
    }
    
    print("Test configuration:")
    for key, value in CONFIG.items():
        print(f"  {key}: {value}")
    print()
    
    # Create trainer
    trainer = Trainer(**CONFIG)
    
    # Run test
    trainer.train()
    
    print()
    print("=" * 70)
    print("QUICK TEST COMPLETE")
    print("=" * 70)
    print()
    print("If no errors occurred, you're ready for full training!")
    print()


if __name__ == "__main__":
    quick_test()
