"""
PyTorch Dataset for Jasmine Flower Detection

Loads images and YOLO annotations, converts to grid-based targets
"""

import os
import cv2
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset


class JasmineDataset(Dataset):
    """
    Dataset for Jasmine Flower Detection
    
    Loads images and YOLO format labels, converts to grid-based detection format
    """
    
    def __init__(
        self, 
        images_dir, 
        labels_dir, 
        image_size=416, 
        grid_size=13,
        transform=None,
        augment=False
    ):
        """
        Args:
            images_dir: Path to images directory
            labels_dir: Path to labels directory
            image_size: Input image size (default: 416)
            grid_size: Grid size for detection (default: 13)
            transform: Custom transforms (optional)
            augment: Apply data augmentation (default: False)
        """
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.image_size = image_size
        self.grid_size = grid_size
        
        # Get all image files
        self.image_files = sorted(list(self.images_dir.glob("*.jpg")) + 
                                 list(self.images_dir.glob("*.jpeg")) + 
                                 list(self.images_dir.glob("*.png")))
        
        if len(self.image_files) == 0:
            raise ValueError(f"No images found in {images_dir}")
        
        # Setup transforms
        if transform is not None:
            self.transform = transform
        else:
            self.transform = self.get_default_transform(augment=augment)
    
    def get_default_transform(self, augment=False):
        """Get default image transforms"""
        self.augment = augment
        return None  # We'll handle transforms in __getitem__
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        """
        Get image and target
        
        Returns:
            image: Tensor (3, image_size, image_size)
            target: Tensor (grid_size, grid_size, 5)
        """
        # Load image
        img_path = self.image_files[idx]
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load labels
        label_path = self.labels_dir / (img_path.stem + ".txt")
        bboxes, class_labels = self.load_labels(label_path)
        
        # Resize image
        image = cv2.resize(image, (self.image_size, self.image_size))
        
        # Apply augmentation if enabled
        if hasattr(self, 'augment') and self.augment:
            # Horizontal flip
            if np.random.rand() < 0.5:
                image = cv2.flip(image, 1)
                # Flip bboxes
                bboxes = [[1.0 - x, y, w, h] for x, y, w, h in bboxes]
            
            # Random brightness and contrast
            if np.random.rand() < 0.3:
                alpha = 1.0 + np.random.uniform(-0.2, 0.2)  # Contrast
                beta = np.random.uniform(-20, 20)  # Brightness
                image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
        
        # Normalize
        image = image.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = (image - mean) / std
        
        # Convert to tensor (H, W, C) -> (C, H, W)
        image = torch.from_numpy(image).permute(2, 0, 1).float()
        
        # Convert bboxes to grid-based target format
        target = self.encode_target(bboxes)
        
        return image, target
    
    def load_labels(self, label_path):
        """
        Load YOLO format labels
        
        Returns:
            bboxes: List of [x_center, y_center, width, height] (normalized)
            class_labels: List of class IDs
        """
        bboxes = []
        class_labels = []
        
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f:
                    if line.strip():
                        parts = line.strip().split()
                        class_id = int(parts[0])
                        x = float(parts[1])
                        y = float(parts[2])
                        w = float(parts[3])
                        h = float(parts[4])
                        
                        bboxes.append([x, y, w, h])
                        class_labels.append(class_id)
        
        return bboxes, class_labels
    
    def encode_target(self, bboxes):
        """
        Encode bounding boxes into grid-based target format
        
        Args:
            bboxes: List of [x_center, y_center, width, height] (normalized 0-1)
        
        Returns:
            target: Tensor (grid_size, grid_size, 5)
                [:, :, 0]: objectness (1 if object center in cell, 0 otherwise)
                [:, :, 1]: x offset within cell (0-1)
                [:, :, 2]: y offset within cell (0-1)
                [:, :, 3]: width (relative to image)
                [:, :, 4]: height (relative to image)
        """
        target = torch.zeros(self.grid_size, self.grid_size, 5)
        
        for bbox in bboxes:
            x_center, y_center, width, height = bbox
            
            # Determine which grid cell contains the object center
            grid_x = int(x_center * self.grid_size)
            grid_y = int(y_center * self.grid_size)
            
            # Clip to grid bounds
            grid_x = min(grid_x, self.grid_size - 1)
            grid_y = min(grid_y, self.grid_size - 1)
            
            # Calculate offset within the cell (0 to 1)
            x_offset = (x_center * self.grid_size) - grid_x
            y_offset = (y_center * self.grid_size) - grid_y
            
            # Only assign if cell is not already occupied
            # (In case multiple objects map to same cell, keep first one)
            if target[grid_y, grid_x, 0] == 0:
                target[grid_y, grid_x, 0] = 1.0          # Objectness
                target[grid_y, grid_x, 1] = x_offset     # X offset in cell
                target[grid_y, grid_x, 2] = y_offset     # Y offset in cell
                target[grid_y, grid_x, 3] = width        # Width
                target[grid_y, grid_x, 4] = height       # Height
        
        return target


def create_dataloaders(
    data_root,
    batch_size=16,
    num_workers=4,
    image_size=416,
    grid_size=13
):
    """
    Create train, validation, and test dataloaders
    
    Args:
        data_root: Root directory containing train/valid/test folders
        batch_size: Batch size
        num_workers: Number of worker processes
        image_size: Input image size
        grid_size: Detection grid size
    
    Returns:
        train_loader, val_loader, test_loader
    """
    data_root = Path(data_root)
    
    # Create datasets
    train_dataset = JasmineDataset(
        images_dir=data_root / "train" / "images",
        labels_dir=data_root / "train" / "labels",
        image_size=image_size,
        grid_size=grid_size,
        augment=True  # Enable augmentation for training
    )
    
    val_dataset = JasmineDataset(
        images_dir=data_root / "valid" / "images",
        labels_dir=data_root / "valid" / "labels",
        image_size=image_size,
        grid_size=grid_size,
        augment=False  # No augmentation for validation
    )
    
    test_dataset = JasmineDataset(
        images_dir=data_root / "test" / "images",
        labels_dir=data_root / "test" / "labels",
        image_size=image_size,
        grid_size=grid_size,
        augment=False  # No augmentation for testing
    )
    
    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


def test_dataset():
    """Test dataset loading"""
    print("=" * 60)
    print("JASMINE DATASET - LOADING TEST")
    print("=" * 60)
    print()
    
    data_root = Path("D:/jasmine-flower-detection/dataset/cleaned")
    
    # Create dataset
    dataset = JasmineDataset(
        images_dir=data_root / "train" / "images",
        labels_dir=data_root / "train" / "labels",
        image_size=416,
        grid_size=13,
        augment=False
    )
    
    print(f"Dataset size: {len(dataset)} images")
    print()
    
    # Load first sample
    print("Loading first sample...")
    image, target = dataset[0]
    
    print(f"Image shape: {image.shape}")
    print(f"Target shape: {target.shape}")
    print()
    
    # Count objects in target
    num_objects = (target[:, :, 0] == 1).sum().item()
    print(f"Number of objects in target: {num_objects}")
    
    if num_objects > 0:
        print("\nObject details:")
        for i in range(target.shape[0]):
            for j in range(target.shape[1]):
                if target[i, j, 0] == 1:
                    print(f"  Cell ({i}, {j}):")
                    print(f"    X offset: {target[i, j, 1]:.3f}")
                    print(f"    Y offset: {target[i, j, 2]:.3f}")
                    print(f"    Width:    {target[i, j, 3]:.3f}")
                    print(f"    Height:   {target[i, j, 4]:.3f}")
    
    print()
    print("Dataset test successful!")
    print("=" * 60)


if __name__ == "__main__":
    test_dataset()
