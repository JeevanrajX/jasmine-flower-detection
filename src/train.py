"""
Training Script for Jasmine Flower Detection Model

Trains custom CNN object detection model from scratch
Monitors training/validation metrics and saves checkpoints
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


class Trainer:
    """
    Trainer class for Jasmine Flower Detection
    """
    
    def __init__(
        self,
        data_root,
        output_dir,
        batch_size=16,
        num_epochs=100,
        learning_rate=0.001,
        image_size=416,
        grid_size=13,
        device='cuda',
        num_workers=4
    ):
        """
        Initialize trainer
        
        Args:
            data_root: Path to dataset root (cleaned)
            output_dir: Path to save checkpoints and logs
            batch_size: Batch size for training
            num_epochs: Number of training epochs
            learning_rate: Initial learning rate
            image_size: Input image size
            grid_size: Detection grid size
            device: Device to train on
            num_workers: Number of dataloader workers
        """
        self.data_root = Path(data_root)
        self.output_dir = Path(output_dir)
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.learning_rate = learning_rate
        self.image_size = image_size
        self.grid_size = grid_size
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.num_workers = num_workers
        
        # Create output directories
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.logs_dir = self.output_dir / "logs"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
        
        print("=" * 70)
        print("JASMINE FLOWER DETECTION - TRAINING SETUP")
        print("=" * 70)
        print(f"\nDevice: {self.device}")
        print(f"Batch size: {batch_size}")
        print(f"Number of epochs: {num_epochs}")
        print(f"Learning rate: {learning_rate}")
        print(f"Image size: {image_size}")
        print(f"Grid size: {grid_size}")
        print(f"Output directory: {self.output_dir}")
        print()
        
        # Build model
        print("Building model...")
        self.model = build_model(
            grid_size=grid_size,
            num_classes=1,
            device=self.device
        )
        
        total_params, trainable_params = self.model.count_parameters()
        print(f"Model parameters: {total_params:,}")
        print(f"Model size: ~{total_params * 4 / 1024 / 1024:.2f} MB")
        print()
        
        # Create dataloaders
        print("Creating dataloaders...")
        self.train_loader, self.val_loader, self.test_loader = create_dataloaders(
            data_root=self.data_root,
            batch_size=batch_size,
            num_workers=num_workers,
            image_size=image_size,
            grid_size=grid_size
        )
        
        print(f"Train samples: {len(self.train_loader.dataset)}")
        print(f"Val samples: {len(self.val_loader.dataset)}")
        print(f"Test samples: {len(self.test_loader.dataset)}")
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
            lr=learning_rate,
            weight_decay=0.0005
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True,
            min_lr=1e-6
        )
        
        print("Setup complete!")
        print("=" * 70)
        print()
    
    def train_epoch(self):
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
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}/{self.num_epochs} [Train]")
        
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
    def validate_epoch(self):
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
        
        pbar = tqdm(self.val_loader, desc=f"Epoch {self.current_epoch + 1}/{self.num_epochs} [Val]  ")
        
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
    
    def save_checkpoint(self, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.current_epoch,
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
        if (self.current_epoch + 1) % 10 == 0:
            epoch_path = self.checkpoint_dir / f"epoch_{self.current_epoch + 1:03d}.pth"
            torch.save(checkpoint, epoch_path)
    
    def load_checkpoint(self, checkpoint_path):
        """Load checkpoint to resume training"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']
        
        print(f"Loaded checkpoint from epoch {self.current_epoch}")
    
    def save_training_log(self):
        """Save training log as JSON"""
        log_data = {
            'config': {
                'batch_size': self.batch_size,
                'num_epochs': self.num_epochs,
                'learning_rate': self.learning_rate,
                'image_size': self.image_size,
                'grid_size': self.grid_size,
            },
            'training': {
                'train_losses': self.train_losses,
                'val_losses': self.val_losses,
                'best_val_loss': self.best_val_loss,
                'final_epoch': self.current_epoch,
            }
        }
        
        log_path = self.logs_dir / f"training_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(log_path, 'w') as f:
            json.dump(log_data, f, indent=2)
    
    def train(self):
        """Main training loop"""
        print("\n" + "=" * 70)
        print("STARTING TRAINING")
        print("=" * 70)
        print()
        
        start_time = time.time()
        
        try:
            for epoch in range(self.current_epoch, self.num_epochs):
                self.current_epoch = epoch
                epoch_start = time.time()
                
                # Train
                train_loss, train_metrics = self.train_epoch()
                self.train_losses.append(train_loss)
                
                # Validate
                val_loss, val_metrics = self.validate_epoch()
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
                
                self.save_checkpoint(is_best=is_best)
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
            print(f"Final epoch: {self.current_epoch + 1}/{self.num_epochs}")
            print(f"\nCheckpoints saved in: {self.checkpoint_dir}")
            print(f"Logs saved in: {self.logs_dir}")
            
            # Save final log
            self.save_training_log()
            print("\n✓ Training log saved")
            print()


def main():
    """Main training function"""
    
    # Configuration
    CONFIG = {
        'data_root': 'D:/jasmine-flower-detection/dataset/cleaned',
        'output_dir': 'D:/jasmine-flower-detection/runs/train',
        'batch_size': 16,  # Adjust based on VRAM (16 should fit in 8GB)
        'num_epochs': 100,
        'learning_rate': 0.001,
        'image_size': 416,
        'grid_size': 13,
        'device': 'cuda',  # Will fall back to CPU if CUDA unavailable
        'num_workers': 4,  # Adjust based on CPU cores
    }
    
    # Create timestamp for this run
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    CONFIG['output_dir'] = str(Path(CONFIG['output_dir']) / timestamp)
    
    # Create trainer
    trainer = Trainer(**CONFIG)
    
    # Start training
    trainer.train()


if __name__ == "__main__":
    main()
