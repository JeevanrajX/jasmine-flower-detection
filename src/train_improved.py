"""
Improved Training Script - Resume from Epoch 100 to 200
With better hyperparameters for more accurate detection
"""

import os
import time
import torch
import torch.optim as optim
from pathlib import Path
from tqdm import tqdm
import json
from datetime import datetime
import sys

sys.path.append(str(Path(__file__).parent))

from models.jasmine_detector import build_model
from models.loss import DetectionLoss
from data.dataset import create_dataloaders


class ImprovedTrainer:
    """Resume training with improved settings"""
    
    def __init__(self):
        # Find existing checkpoint
        checkpoint_pattern = "D:/jasmine-flower-detection/runs/train/*/checkpoints/latest.pth"
        from glob import glob
        checkpoints = glob(checkpoint_pattern)
        
        if len(checkpoints) == 0:
            raise FileNotFoundError("No checkpoint found!")
        
        self.checkpoint_path = Path(sorted(checkpoints)[-1])
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print("=" * 70)
        print("IMPROVED TRAINING - RESUME FROM EPOCH 100 TO 200")
        print("=" * 70)
        print(f"Loading from: {self.checkpoint_path}")
        print()
        
        # Load checkpoint
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        self.start_epoch = checkpoint['epoch'] + 1
        self.best_val_loss = checkpoint['best_val_loss']
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']
        
        print(f"Starting from: Epoch {self.start_epoch}")
        print(f"Best val loss so far: {self.best_val_loss:.2f}")
        print(f"Target: Epoch 200")
        print(f"Remaining: {200 - self.start_epoch} epochs")
        print()
        
        # Setup output directory
        self.output_dir = self.checkpoint_path.parent.parent
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.logs_dir = self.output_dir / "logs"
        
        # Build model
        print("Building model...")
        self.model = build_model(grid_size=13, num_classes=1, device=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print("Model loaded")
        print()
        
        # Create dataloaders
        print("Creating dataloaders...")
        self.train_loader, self.val_loader, self.test_loader = create_dataloaders(
            data_root="D:/jasmine-flower-detection/dataset",
            batch_size=16,
            num_workers=4,
            image_size=416,
            grid_size=13
        )
        print(f"Train: {len(self.train_loader.dataset)} samples")
        print(f"Val: {len(self.val_loader.dataset)} samples")
        print()
        
        # IMPROVED Loss function with stronger weights
        self.criterion = DetectionLoss(
            lambda_coord=10.0,  # Increased from 5.0
            lambda_size=10.0,   # Increased from 5.0
            lambda_obj=2.0,     # Increased from 1.0
            lambda_noobj=0.5
        )
        print("Using IMPROVED loss weights:")
        print(f"  Coordinate: 10.0 (was 5.0)")
        print(f"  Size: 10.0 (was 5.0)")
        print(f"  Objectness: 2.0 (was 1.0)")
        print()
        
        # Optimizer with LOWER learning rate
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=0.0003,  # Reduced from 0.001
            weight_decay=0.0005
        )
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # Adjust learning rate
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = 0.0003
        
        print("Using LOWER learning rate: 0.0003 (was 0.001)")
        print()
        
        # Scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=10,  # Increased patience
            verbose=True,
            min_lr=1e-6
        )
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        print("=" * 70)
        print()
    
    def train_epoch(self, epoch):
        """Train one epoch"""
        self.model.train()
        epoch_loss = 0.0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/200 [Train]")
        for images, targets in pbar:
            images = images.to(self.device)
            targets = targets.to(self.device)
            
            predictions = self.model(images)
            loss, loss_dict = self.criterion(predictions, targets)
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            epoch_loss += loss_dict['total']
            pbar.set_postfix({'loss': f"{loss_dict['total']:.2f}"})
        
        return epoch_loss / len(self.train_loader)
    
    @torch.no_grad()
    def validate_epoch(self, epoch):
        """Validate one epoch"""
        self.model.eval()
        epoch_loss = 0.0
        
        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch}/200 [Val]  ")
        for images, targets in pbar:
            images = images.to(self.device)
            targets = targets.to(self.device)
            
            predictions = self.model(images)
            loss, loss_dict = self.criterion(predictions, targets)
            
            epoch_loss += loss_dict['total']
            pbar.set_postfix({'loss': f"{loss_dict['total']:.2f}"})
        
        return epoch_loss / len(self.val_loader)
    
    def save_checkpoint(self, epoch, is_best=False):
        """Save checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
        }
        
        torch.save(checkpoint, self.checkpoint_dir / "latest.pth")
        
        if is_best:
            torch.save(checkpoint, self.checkpoint_dir / "best.pth")
            print(f"[BEST] New best model! Val loss: {self.best_val_loss:.2f}")
        
        if (epoch + 1) % 10 == 0:
            torch.save(checkpoint, self.checkpoint_dir / f"epoch_{epoch + 1:03d}.pth")
    
    def train(self):
        """Main training loop"""
        print("STARTING IMPROVED TRAINING")
        print("=" * 70)
        print()
        
        start_time = time.time()
        
        try:
            for epoch in range(self.start_epoch, 200):
                epoch_start = time.time()
                
                # Train
                train_loss = self.train_epoch(epoch + 1)
                self.train_losses.append(train_loss)
                
                # Validate
                val_loss = self.validate_epoch(epoch + 1)
                self.val_losses.append(val_loss)
                
                # Scheduler
                self.scheduler.step(val_loss)
                current_lr = self.optimizer.param_groups[0]['lr']
                
                # Summary
                epoch_time = time.time() - epoch_start
                print(f"\nEpoch {epoch + 1}/200:")
                print(f"  Time: {epoch_time:.1f}s")
                print(f"  LR: {current_lr:.6f}")
                print(f"  Train Loss: {train_loss:.2f}")
                print(f"  Val Loss: {val_loss:.2f}")
                
                # Save
                is_best = val_loss < self.best_val_loss
                if is_best:
                    self.best_val_loss = val_loss
                
                self.save_checkpoint(epoch, is_best=is_best)
                print()
        
        except KeyboardInterrupt:
            print("\n\nTraining interrupted!")
        
        finally:
            total_time = time.time() - start_time
            print("=" * 70)
            print("TRAINING COMPLETE")
            print("=" * 70)
            print(f"Total time: {total_time / 3600:.2f} hours")
            print(f"Best val loss: {self.best_val_loss:.2f}")
            print(f"Final epoch: {len(self.train_losses)}/200")
            print()


if __name__ == "__main__":
    trainer = ImprovedTrainer()
    trainer.train()
