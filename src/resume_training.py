"""
Resume Training Script for Jasmine Flower Detection Model
Continues training from the latest checkpoint
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from tqdm import tqdm
import json
from datetime import datetime

# Import custom modules
import sys
sys.path.append(str(Path(__file__).parent))

from models.jasmine_detector import build_model
from models.loss import DetectionLoss
from data.dataset import create_dataloaders


class TrainingResumer:
    """
    Resume training from checkpoint
    """
    
    def __init__(
        self,
        checkpoint_path,
        num_epochs=100,
        device='cuda',
        num_workers=4
    ):
        """
        Initialize training resumer
        
        Args:
            checkpoint_path: Path to checkpoint to resume from
            num_epochs: Total target epochs (will train from current to this)
            device: Device to train on
            num_workers: Number of dataloader workers
        """
        self.checkpoint_path = Path(checkpoint_path)
        self.num_epochs = num_epochs
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.num_workers = num_workers
        
        print("=" * 70)
        print("JASMINE FLOWER DETECTION - RESUME TRAINING")
        print("=" * 70)
        print()
        
        # Load checkpoint
        print(f"Loading checkpoint from: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        self.start_epoch = checkpoint['epoch'] + 1
        self.best_val_loss = checkpoint['best_val_loss']
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']
        
        print(f"✓ Checkpoint loaded")
        print(f"  Resuming from epoch: {self.start_epoch}")
        print(f"  Best validation loss: {self.best_val_loss:.4f}")
        print(f"  Remaining epochs: {num_epochs - self.start_epoch}")
        print()
        
        # Get original output directory
        self.output_dir = self.checkpoint_path.parent.parent
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.logs_dir = self.output_dir / "logs"
        
        print(f"Device: {self.device}")
        print(f"Output directory: {self.output_dir}")
        print()
        
        # Build model
        print("Building model...")
        self.model = build_model(grid_size=13, num_classes=1, device=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        total_params, trainable_params = self.model.count_parameters()
        print(f"Model parameters: {total_params:,}")
        print()
        
        # Create dataloaders (same as original training)
        print("Creating dataloaders...")
        data_root = Path("D:/jasmine-flower-detection/dataset/cleaned")
        batch_size = 16
        
        self.train_loader, self.val_loader, self.test_loader = create_dataloaders(
            data_root=data_root,
            batch_size=batch_size,
            num_workers=num_workers,
            image_size=416,
            grid_size=13
        )
        
        print(f"Train samples: {len(self.train_loader.dataset)}")
        print(f"Val samples: {len(self.val_loader.dataset)}")
        print(f"Train batches: {len(self.train_loader)}")
        print(f"Val batches: {len(self.val_loader)}")
        print()
        
        # Loss function
        self.criterion = DetectionLoss(
            lambda_coord=5.0,
            lambda_size=5.0,
            lambda_obj=1.0,
            lambda_noobj=0.5
        )
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=0.001,
            weight_decay=0.0005
        )
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True,
            min_lr=1e-6
        )
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        print("Setup complete!")
        print("=" * 70)
        print()
    
    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()
        
        epoch_loss = 0.0
        epoch_metrics = {
            'obj': 0.0,
            'noobj': 0.0,
            'xy': 0.0,
            'wh': 0.0,
            'num_objects': 0
        }
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.num_epochs} [Train]")
        
        for batch_idx, (images, targets) in enumerate(pbar):
            # Move to device
            images = images.to(self.device)
            targets = targets.to(self.device)
            
            # Forward pass
            predictions = self.model(images)
            loss, loss_dict = self.criterion(predictions, targets)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Update metrics
            epoch_loss += loss_dict['total']
            for key in epoch_metrics:
                if key in loss_dict:
                    epoch_metrics[key] += loss_dict[key]
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss_dict['total']:.4f}",
                'obj': f"{loss_dict['obj']:.4f}",
                'xy': f"{loss_dict['xy']:.4f}"
            })
        
        # Average metrics
        num_batches = len(self.train_loader)
        avg_loss = epoch_loss / num_batches
        for key in epoch_metrics:
            epoch_metrics[key] /= num_batches
        
        return avg_loss, epoch_metrics
    
    @torch.no_grad()
    def validate_epoch(self, epoch):
        """Validate for one epoch"""
        self.model.eval()
        
        epoch_loss = 0.0
        epoch_metrics = {
            'obj': 0.0,
            'noobj': 0.0,
            'xy': 0.0,
            'wh': 0.0,
            'num_objects': 0
        }
        
        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch}/{self.num_epochs} [Val]  ")
        
        for batch_idx, (images, targets) in enumerate(pbar):
            # Move to device
            images = images.to(self.device)
            targets = targets.to(self.device)
            
            # Forward pass
            predictions = self.model(images)
            loss, loss_dict = self.criterion(predictions, targets)
            
            # Update metrics
            epoch_loss += loss_dict['total']
            for key in epoch_metrics:
                if key in loss_dict:
                    epoch_metrics[key] += loss_dict[key]
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss_dict['total']:.4f}",
                'obj': f"{loss_dict['obj']:.4f}",
                'xy': f"{loss_dict['xy']:.4f}"
            })
        
        # Average metrics
        num_batches = len(self.val_loader)
        avg_loss = epoch_loss / num_batches
        for key in epoch_metrics:
            epoch_metrics[key] /= num_batches
        
        return avg_loss, epoch_metrics
    
    def save_checkpoint(self, epoch, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
        }
        
        # Save latest checkpoint
        checkpoint_path = self.checkpoint_dir / "latest.pth"
        torch.save(checkpoint, checkpoint_path)
        
        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / "best.pth"
            torch.save(checkpoint, best_path)
            print(f"✓ Saved best model (val_loss: {self.best_val_loss:.4f})")
        
        # Save epoch checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            epoch_path = self.checkpoint_dir / f"epoch_{epoch + 1:03d}.pth"
            torch.save(checkpoint, epoch_path)
    
    def save_training_log(self):
        """Save training log as JSON"""
        log_data = {
            'config': {
                'batch_size': 16,
                'num_epochs': self.num_epochs,
                'learning_rate': 0.001,
                'image_size': 416,
                'grid_size': 13,
                'resumed_from_epoch': self.start_epoch - 1,
            },
            'training': {
                'train_losses': self.train_losses,
                'val_losses': self.val_losses,
                'best_val_loss': self.best_val_loss,
                'final_epoch': len(self.train_losses),
            }
        }
        
        log_path = self.logs_dir / f"training_log_resumed_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(log_path, 'w') as f:
            json.dump(log_data, f, indent=2)
    
    def resume(self):
        """Main training loop"""
        print("\n" + "=" * 70)
        print(f"RESUMING TRAINING FROM EPOCH {self.start_epoch}")
        print("=" * 70)
        print()
        
        start_time = time.time()
        
        try:
            for epoch in range(self.start_epoch, self.num_epochs):
                epoch_start = time.time()
                
                # Train
                train_loss, train_metrics = self.train_epoch(epoch + 1)
                self.train_losses.append(train_loss)
                
                # Validate
                val_loss, val_metrics = self.validate_epoch(epoch + 1)
                self.val_losses.append(val_loss)
                
                # Learning rate scheduling
                self.scheduler.step(val_loss)
                current_lr = self.optimizer.param_groups[0]['lr']
                
                # Epoch summary
                epoch_time = time.time() - epoch_start
                print(f"\nEpoch {epoch + 1}/{self.num_epochs} Summary:")
                print(f"  Time: {epoch_time:.2f}s")
                print(f"  LR: {current_lr:.6f}")
                print(f"  Train Loss: {train_loss:.4f}")
                print(f"  Val Loss:   {val_loss:.4f}")
                print(f"  Train Objects/batch: {train_metrics['num_objects']:.1f}")
                print(f"  Val Objects/batch:   {val_metrics['num_objects']:.1f}")
                
                # Save checkpoint
                is_best = val_loss < self.best_val_loss
                if is_best:
                    self.best_val_loss = val_loss
                
                self.save_checkpoint(epoch, is_best=is_best)
                print()
        
        except KeyboardInterrupt:
            print("\n\nTraining interrupted by user!")
        
        finally:
            # Training complete
            total_time = time.time() - start_time
            
            print("=" * 70)
            print("TRAINING COMPLETE")
            print("=" * 70)
            print(f"\nTotal training time: {total_time / 3600:.2f} hours")
            print(f"Best validation loss: {self.best_val_loss:.4f}")
            print(f"Final epoch: {len(self.train_losses)}/{self.num_epochs}")
            print(f"\nCheckpoints saved in: {self.checkpoint_dir}")
            print(f"Logs saved in: {self.logs_dir}")
            
            # Save final log
            self.save_training_log()
            print("\n✓ Training log saved")
            print()


def main():
    """Main function to resume training"""
    
    # Find the latest checkpoint
    checkpoint_pattern = "D:/jasmine-flower-detection/runs/train/*/checkpoints/latest.pth"
    from glob import glob
    checkpoints = glob(checkpoint_pattern)
    
    if len(checkpoints) == 0:
        print("❌ No checkpoint found to resume from!")
        print("Please run initial training first: python src/train.py")
        return
    
    # Use the most recent checkpoint
    checkpoint_path = sorted(checkpoints)[-1]
    
    print(f"Found checkpoint: {checkpoint_path}")
    print()
    
    # Create training resumer
    resumer = TrainingResumer(
        checkpoint_path=checkpoint_path,
        num_epochs=100,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        num_workers=4
    )
    
    # Resume training
    resumer.resume()


if __name__ == "__main__":
    main()
