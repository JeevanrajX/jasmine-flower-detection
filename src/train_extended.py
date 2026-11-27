"""
Extended Training Script - Resume from Epoch 107 to 200
Fresh script to avoid caching issues
"""

import os
import time
import torch
import torch.optim as optim
from pathlib import Path
from tqdm import tqdm
import sys

sys.path.append(str(Path(__file__).parent))

from models.jasmine_detector import build_model
from models.loss import DetectionLoss
from data.dataset import create_dataloaders


def main():
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("=" * 70)
    print("EXTENDED TRAINING - EPOCH 107 TO 200")
    print("=" * 70)
    print()
    
    # Find checkpoint
    checkpoint_path = Path("D:/jasmine-flower-detection/runs/train/20261126_185640/checkpoints/latest.pth")
    
    if not checkpoint_path.exists():
        print(f"ERROR: Checkpoint not found at {checkpoint_path}")
        return
    
    print(f"Loading checkpoint: {checkpoint_path.name}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    start_epoch = checkpoint['epoch'] + 1
    best_val_loss = checkpoint['best_val_loss']
    train_losses = checkpoint['train_losses']
    val_losses = checkpoint['val_losses']
    
    print(f"Starting epoch: {start_epoch}")
    print(f"Best val loss: {best_val_loss:.2f}")
    print(f"Target epoch: 200")
    print(f"Remaining: {200 - start_epoch} epochs")
    print()
    
    # Output directory
    output_dir = checkpoint_path.parent.parent
    checkpoint_dir = output_dir / "checkpoints"
    
    # Build model
    print("Building model...")
    model = build_model(grid_size=13, num_classes=1, device=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print("[OK] Model loaded successfully")
    print()
    
    # Create dataloaders - CORRECT PATH
    print("Loading dataset...")
    train_loader, val_loader, test_loader = create_dataloaders(
        data_root="D:/jasmine-flower-detection/dataset",
        batch_size=16,
        num_workers=4,
        image_size=416,
        grid_size=13
    )
    print(f"[OK] Train: {len(train_loader.dataset)} samples")
    print(f"[OK] Val: {len(val_loader.dataset)} samples")
    print()
    
    # Loss function - IMPROVED WEIGHTS
    criterion = DetectionLoss(
        lambda_coord=10.0,
        lambda_size=10.0,
        lambda_obj=2.0,
        lambda_noobj=0.5
    )
    print("Loss weights: coord=10.0, size=10.0, obj=2.0")
    print()
    
    # Optimizer - LOWER LEARNING RATE
    optimizer = optim.Adam(
        model.parameters(),
        lr=0.0003,
        weight_decay=0.0005
    )
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    # Adjust LR
    for param_group in optimizer.param_groups:
        param_group['lr'] = 0.0003
    
    print("Learning rate: 0.0003")
    print()
    
    # Scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=10,
        verbose=True,
        min_lr=1e-6
    )
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    print("=" * 70)
    print("STARTING TRAINING")
    print("=" * 70)
    print()
    
    start_time = time.time()
    
    try:
        for epoch in range(start_epoch, 200):
            epoch_start = time.time()
            
            # TRAIN
            model.train()
            train_loss = 0.0
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/200 [Train]")
            for images, targets in pbar:
                images = images.to(device)
                targets = targets.to(device)
                
                predictions = model(images)
                loss, loss_dict = criterion(predictions, targets)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                train_loss += loss_dict['total']
                pbar.set_postfix({'loss': f"{loss_dict['total']:.2f}"})
            
            train_loss /= len(train_loader)
            train_losses.append(train_loss)
            
            # VALIDATE
            model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                pbar = tqdm(val_loader, desc=f"Epoch {epoch + 1}/200 [Val]  ")
                for images, targets in pbar:
                    images = images.to(device)
                    targets = targets.to(device)
                    
                    predictions = model(images)
                    loss, loss_dict = criterion(predictions, targets)
                    
                    val_loss += loss_dict['total']
                    pbar.set_postfix({'loss': f"{loss_dict['total']:.2f}"})
            
            val_loss /= len(val_loader)
            val_losses.append(val_loss)
            
            # Scheduler step
            scheduler.step(val_loss)
            current_lr = optimizer.param_groups[0]['lr']
            
            # Summary
            epoch_time = time.time() - epoch_start
            print(f"\nEpoch {epoch + 1}/200:")
            print(f"  Time: {epoch_time:.1f}s")
            print(f"  LR: {current_lr:.6f}")
            print(f"  Train Loss: {train_loss:.2f}")
            print(f"  Val Loss: {val_loss:.2f}")
            
            # Save checkpoint
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
                print(f"  [BEST] New best model! Val loss: {best_val_loss:.2f}")
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_loss': best_val_loss,
                'train_losses': train_losses,
                'val_losses': val_losses,
            }
            
            torch.save(checkpoint, checkpoint_dir / "latest.pth")
            
            if is_best:
                torch.save(checkpoint, checkpoint_dir / "best.pth")
            
            if (epoch + 1) % 10 == 0:
                torch.save(checkpoint, checkpoint_dir / f"epoch_{epoch + 1:03d}.pth")
            
            print()
    
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user!")
    
    finally:
        total_time = time.time() - start_time
        print("=" * 70)
        print("TRAINING COMPLETE")
        print("=" * 70)
        print(f"Total time: {total_time / 3600:.2f} hours")
        print(f"Best val loss: {best_val_loss:.2f}")
        print(f"Final epoch: {len(train_losses)}")
        print()


if __name__ == "__main__":
    main()
