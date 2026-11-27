"""
Custom Loss Function for Jasmine Flower Detection

Combines:
1. Objectness loss (BCE) - Is there a flower in this cell?
2. Coordinate loss (MSE) - Where is the flower?
3. Size loss (MSE) - How big is the flower?

Based on YOLO loss but simplified for single-class detection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DetectionLoss(nn.Module):
    """
    Detection Loss for Jasmine Flower Detector
    
    Loss components:
    1. Objectness loss: Binary cross-entropy for object presence
    2. Coordinate loss: MSE for bounding box center (x, y)
    3. Size loss: MSE for bounding box size (w, h)
    
    Weight balancing inspired by YOLO:
    - Coordinate and size losses weighted higher (more important)
    - No-object loss weighted lower (most cells have no object)
    """
    
    def __init__(
        self, 
        lambda_coord=5.0,      # Weight for coordinate loss
        lambda_size=5.0,       # Weight for size loss
        lambda_obj=1.0,        # Weight for objectness loss (with object)
        lambda_noobj=0.5       # Weight for objectness loss (no object)
    ):
        super(DetectionLoss, self).__init__()
        
        self.lambda_coord = lambda_coord
        self.lambda_size = lambda_size
        self.lambda_obj = lambda_obj
        self.lambda_noobj = lambda_noobj
        
        self.mse = nn.MSELoss(reduction='sum')
        self.bce = nn.BCELoss(reduction='sum')
    
    def forward(self, predictions, targets):
        """
        Calculate detection loss
        
        Args:
            predictions: Model output (batch, grid, grid, 5)
                [..., 0]: objectness
                [..., 1:3]: x, y coordinates
                [..., 3:5]: w, h size
            
            targets: Ground truth (batch, grid, grid, 5)
                Same format as predictions
                Object mask is in [..., 0] (1 if object present, 0 otherwise)
        
        Returns:
            total_loss: Combined loss
            loss_dict: Dictionary with individual loss components
        """
        
        batch_size = predictions.shape[0]
        
        # Extract components
        pred_obj = predictions[..., 0]      # Objectness score
        pred_xy = predictions[..., 1:3]     # Coordinates
        pred_wh = predictions[..., 3:5]     # Size
        
        target_obj = targets[..., 0]        # Object mask (1 or 0)
        target_xy = targets[..., 1:3]       # Target coordinates
        target_wh = targets[..., 3:5]       # Target size
        
        # Create masks for cells with and without objects
        obj_mask = target_obj == 1          # Cells containing object center
        noobj_mask = target_obj == 0        # Cells without object
        
        num_obj = obj_mask.sum()
        
        # ====================================
        # 1. OBJECTNESS LOSS
        # ====================================
        
        # Loss for cells with objects (should predict 1)
        if num_obj > 0:
            loss_obj = self.bce(pred_obj[obj_mask], target_obj[obj_mask])
        else:
            loss_obj = torch.tensor(0.0, device=predictions.device)
        
        # Loss for cells without objects (should predict 0)
        loss_noobj = self.bce(pred_obj[noobj_mask], target_obj[noobj_mask])
        
        # ====================================
        # 2. COORDINATE LOSS (only for cells with objects)
        # ====================================
        
        if num_obj > 0:
            loss_xy = self.mse(pred_xy[obj_mask], target_xy[obj_mask])
        else:
            loss_xy = torch.tensor(0.0, device=predictions.device)
        
        # ====================================
        # 3. SIZE LOSS (only for cells with objects)
        # ====================================
        
        if num_obj > 0:
            # Use square root for w and h (makes loss more stable)
            pred_wh_sqrt = torch.sqrt(pred_wh[obj_mask] + 1e-6)
            target_wh_sqrt = torch.sqrt(target_wh[obj_mask] + 1e-6)
            loss_wh = self.mse(pred_wh_sqrt, target_wh_sqrt)
        else:
            loss_wh = torch.tensor(0.0, device=predictions.device)
        
        # ====================================
        # COMBINE LOSSES
        # ====================================
        
        total_loss = (
            self.lambda_obj * loss_obj +
            self.lambda_noobj * loss_noobj +
            self.lambda_coord * loss_xy +
            self.lambda_size * loss_wh
        )
        
        # Normalize by batch size and number of objects
        if num_obj > 0:
            total_loss = total_loss / batch_size
        
        # Return detailed loss components for monitoring
        loss_dict = {
            'total': total_loss.item(),
            'obj': loss_obj.item() / batch_size if num_obj > 0 else 0.0,
            'noobj': loss_noobj.item() / batch_size,
            'xy': loss_xy.item() / batch_size if num_obj > 0 else 0.0,
            'wh': loss_wh.item() / batch_size if num_obj > 0 else 0.0,
            'num_objects': num_obj.item()
        }
        
        return total_loss, loss_dict


def test_loss():
    """Test loss function with dummy data"""
    print("=" * 60)
    print("DETECTION LOSS - FUNCTION TEST")
    print("=" * 60)
    print()
    
    # Create loss function
    criterion = DetectionLoss(
        lambda_coord=5.0,
        lambda_size=5.0,
        lambda_obj=1.0,
        lambda_noobj=0.5
    )
    
    # Create dummy predictions and targets
    batch_size = 4
    grid_size = 13
    
    predictions = torch.rand(batch_size, grid_size, grid_size, 5)
    
    # Create targets with some objects
    targets = torch.zeros(batch_size, grid_size, grid_size, 5)
    
    # Place some objects in random cells
    for b in range(batch_size):
        num_objects = torch.randint(1, 10, (1,)).item()
        for _ in range(num_objects):
            i = torch.randint(0, grid_size, (1,)).item()
            j = torch.randint(0, grid_size, (1,)).item()
            
            targets[b, i, j, 0] = 1.0  # Object present
            targets[b, i, j, 1] = torch.rand(1).item()  # x
            targets[b, i, j, 2] = torch.rand(1).item()  # y
            targets[b, i, j, 3] = torch.rand(1).item() * 0.5  # w
            targets[b, i, j, 4] = torch.rand(1).item() * 0.5  # h
    
    # Calculate loss
    total_loss, loss_dict = criterion(predictions, targets)
    
    print("Loss Components:")
    print(f"  Total Loss:      {loss_dict['total']:.4f}")
    print(f"  Objectness:      {loss_dict['obj']:.4f}")
    print(f"  No-Object:       {loss_dict['noobj']:.4f}")
    print(f"  Coordinates XY:  {loss_dict['xy']:.4f}")
    print(f"  Size WH:         {loss_dict['wh']:.4f}")
    print(f"  Num Objects:     {int(loss_dict['num_objects'])}")
    print()
    
    print("Loss function test successful!")
    print("=" * 60)


if __name__ == "__main__":
    test_loss()
