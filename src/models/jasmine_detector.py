"""
Custom CNN Object Detection Model for Jasmine Flower Detection
Built from scratch without pretrained weights

Architecture: Simplified YOLO-style single-shot detector
- Custom CNN backbone for feature extraction
- Grid-based detection head
- Single-class detection (Jasmine flowers)

Author: Student Project
Date: November 2026
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """
    Basic convolutional block: Conv2d -> BatchNorm -> LeakyReLU
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(ConvBlock, self).__init__()
        
        self.conv = nn.Conv2d(
            in_channels, 
            out_channels, 
            kernel_size, 
            stride, 
            padding, 
            bias=False  # BatchNorm makes bias unnecessary
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.activation = nn.LeakyReLU(0.1, inplace=True)
    
    def forward(self, x):
        return self.activation(self.bn(self.conv(x)))


class JasmineDetector(nn.Module):
    """
    Custom Object Detection Model for Jasmine Flowers
    
    Input: RGB image (3, 416, 416)
    Output: Grid predictions (S, S, 5)
        S = grid size (13x13)
        5 = [objectness, x_center, y_center, width, height]
    
    Architecture:
    - Backbone: 5 convolutional blocks with max pooling
    - Neck: 3 refinement layers
    - Head: Detection prediction layer
    """
    
    def __init__(self, grid_size=13, num_classes=1):
        super(JasmineDetector, self).__init__()
        
        self.grid_size = grid_size
        self.num_classes = num_classes
        
        # Output per grid cell: objectness (1) + bbox coords (4) + class probs (num_classes)
        # For single class: 1 + 4 + 1 = 6, but we can simplify to 5 (objectness acts as class prob)
        self.output_channels = 5  # [objectness, x, y, w, h]
        
        # ============================================
        # BACKBONE - Feature Extraction
        # ============================================
        
        # Block 1: 416x416 -> 208x208
        self.conv1 = ConvBlock(3, 32, kernel_size=3, stride=1, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Block 2: 208x208 -> 104x104
        self.conv2 = ConvBlock(32, 64, kernel_size=3, stride=1, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Block 3: 104x104 -> 52x52
        self.conv3_1 = ConvBlock(64, 128, kernel_size=3, stride=1, padding=1)
        self.conv3_2 = ConvBlock(128, 128, kernel_size=3, stride=1, padding=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Block 4: 52x52 -> 26x26
        self.conv4_1 = ConvBlock(128, 256, kernel_size=3, stride=1, padding=1)
        self.conv4_2 = ConvBlock(256, 256, kernel_size=3, stride=1, padding=1)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Block 5: 26x26 -> 13x13
        self.conv5_1 = ConvBlock(256, 512, kernel_size=3, stride=1, padding=1)
        self.conv5_2 = ConvBlock(512, 512, kernel_size=3, stride=1, padding=1)
        self.pool5 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # ============================================
        # NECK - Feature Refinement
        # ============================================
        
        self.conv6 = ConvBlock(512, 512, kernel_size=3, stride=1, padding=1)
        self.conv7 = ConvBlock(512, 512, kernel_size=3, stride=1, padding=1)
        self.conv8 = ConvBlock(512, 256, kernel_size=1, stride=1, padding=0)
        
        # ============================================
        # HEAD - Detection Predictions
        # ============================================
        
        # Final prediction layer
        # Output: (batch, grid_size, grid_size, 5)
        self.detection_head = nn.Conv2d(
            256, 
            self.output_channels, 
            kernel_size=1, 
            stride=1, 
            padding=0
        )
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor (batch, 3, 416, 416)
        
        Returns:
            predictions: Tensor (batch, grid_size, grid_size, 5)
                [:, :, :, 0] = objectness score (sigmoid)
                [:, :, :, 1:3] = bbox center (x, y) - sigmoid
                [:, :, :, 3:5] = bbox size (w, h) - exponential
        """
        
        # Backbone
        x = self.conv1(x)
        x = self.pool1(x)
        
        x = self.conv2(x)
        x = self.pool2(x)
        
        x = self.conv3_1(x)
        x = self.conv3_2(x)
        x = self.pool3(x)
        
        x = self.conv4_1(x)
        x = self.conv4_2(x)
        x = self.pool4(x)
        
        x = self.conv5_1(x)
        x = self.conv5_2(x)
        x = self.pool5(x)
        
        # Neck
        x = self.conv6(x)
        x = self.conv7(x)
        x = self.conv8(x)
        
        # Detection Head
        x = self.detection_head(x)
        
        # Reshape from (batch, 5, grid_size, grid_size) to (batch, grid_size, grid_size, 5)
        x = x.permute(0, 2, 3, 1)
        
        # Apply activations
        # objectness: sigmoid (0 to 1)
        # x, y: sigmoid (relative to grid cell, 0 to 1)
        # w, h: exponential (can be > 1)
        
        predictions = torch.zeros_like(x)
        predictions[..., 0] = torch.sigmoid(x[..., 0])  # objectness
        predictions[..., 1:3] = torch.sigmoid(x[..., 1:3])  # x, y
        predictions[..., 3:5] = torch.exp(x[..., 3:5])  # w, h
        
        return predictions
    
    def count_parameters(self):
        """Count total and trainable parameters"""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


def build_model(grid_size=13, num_classes=1, device='cuda'):
    """
    Build and initialize the detection model
    
    Args:
        grid_size: Grid size for detection (13x13 default)
        num_classes: Number of object classes (1 for jasmine)
        device: Device to load model on ('cuda' or 'cpu')
    
    Returns:
        model: Initialized JasmineDetector model
    """
    model = JasmineDetector(grid_size=grid_size, num_classes=num_classes)
    model = model.to(device)
    
    # Initialize weights using Kaiming initialization
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
    
    return model


def test_model():
    """Test model with dummy input"""
    print("=" * 60)
    print("JASMINE DETECTOR - MODEL ARCHITECTURE TEST")
    print("=" * 60)
    print()
    
    # Create model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    print()
    
    model = build_model(grid_size=13, num_classes=1, device=device)
    
    # Model summary
    total_params, trainable_params = model.count_parameters()
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Model size: ~{total_params * 4 / 1024 / 1024:.2f} MB (fp32)")
    print()
    
    # Test forward pass
    print("Testing forward pass...")
    batch_size = 4
    dummy_input = torch.randn(batch_size, 3, 416, 416).to(device)
    
    with torch.no_grad():
        output = model(dummy_input)
    
    print(f"Input shape:  {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print()
    
    print("Output interpretation:")
    print(f"  Grid size: {output.shape[1]} x {output.shape[2]}")
    print(f"  Predictions per cell: {output.shape[3]}")
    print(f"    [0]: Objectness score (0 to 1)")
    print(f"    [1]: X center (0 to 1, relative to cell)")
    print(f"    [2]: Y center (0 to 1, relative to cell)")
    print(f"    [3]: Width (> 0, relative to image)")
    print(f"    [4]: Height (> 0, relative to image)")
    print()
    
    # Sample predictions from one cell
    print("Sample predictions from first grid cell:")
    sample = output[0, 0, 0, :]
    print(f"  Objectness: {sample[0].item():.4f}")
    print(f"  X: {sample[1].item():.4f}")
    print(f"  Y: {sample[2].item():.4f}")
    print(f"  W: {sample[3].item():.4f}")
    print(f"  H: {sample[4].item():.4f}")
    print()
    
    print("=" * 60)
    print("MODEL TEST COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    test_model()
