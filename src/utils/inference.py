"""
Inference Module for Jasmine Flower Detection
Loads trained model and performs detection on new images
"""

import torch
import cv2
import numpy as np
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from models.jasmine_detector import build_model


class JasmineDetector:
    """
    Jasmine Flower Detector for inference
    """
    
    def __init__(
        self,
        checkpoint_path,
        device='cuda',
        image_size=416,
        grid_size=13,
        conf_threshold=0.5,
        nms_threshold=0.4
    ):
        """
        Initialize detector
        
        Args:
            checkpoint_path: Path to trained model checkpoint
            device: Device to run inference on
            image_size: Input image size (must match training)
            grid_size: Grid size (must match training)
            conf_threshold: Confidence threshold for detections
            nms_threshold: IoU threshold for NMS
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.image_size = image_size
        self.grid_size = grid_size
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        
        # Load model
        print(f"Loading model from: {checkpoint_path}")
        self.model = build_model(grid_size=grid_size, num_classes=1, device=self.device)
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"Model loaded successfully on {self.device}")
        print(f"Confidence threshold: {conf_threshold}")
        print(f"NMS threshold: {nms_threshold}")
    
    def preprocess_image(self, image):
        """
        Preprocess image for inference
        
        Args:
            image: OpenCV image (BGR format)
        
        Returns:
            preprocessed: Tensor (1, 3, image_size, image_size)
            original_size: Original image dimensions (height, width)
        """
        original_size = image.shape[:2]  # (height, width)
        
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize
        resized = cv2.resize(image_rgb, (self.image_size, self.image_size))
        
        # Normalize
        normalized = resized.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        normalized = (normalized - mean) / std
        
        # Convert to tensor (H, W, C) -> (C, H, W)
        tensor = torch.from_numpy(normalized).permute(2, 0, 1).float()
        
        # Add batch dimension
        tensor = tensor.unsqueeze(0)
        
        return tensor, original_size
    
    def decode_predictions(self, predictions, original_size):
        """
        Decode grid predictions to bounding boxes
        
        Args:
            predictions: Model output (1, grid_size, grid_size, 5)
            original_size: Original image size (height, width)
        
        Returns:
            boxes: List of [x1, y1, x2, y2, confidence]
        """
        predictions = predictions[0]  # Remove batch dimension
        
        boxes = []
        
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                objectness = predictions[i, j, 0].item()
                
                # Filter by confidence
                if objectness < self.conf_threshold:
                    continue
                
                # Get box parameters
                x_offset = predictions[i, j, 1].item()
                y_offset = predictions[i, j, 2].item()
                width = predictions[i, j, 3].item()
                height = predictions[i, j, 4].item()
                
                # Convert to absolute coordinates (relative to 416x416)
                x_center = (j + x_offset) / self.grid_size
                y_center = (i + y_offset) / self.grid_size
                
                # Convert to pixel coordinates (original image size)
                orig_h, orig_w = original_size
                
                x_center_px = x_center * orig_w
                y_center_px = y_center * orig_h
                width_px = width * orig_w
                height_px = height * orig_h
                
                # Convert to x1, y1, x2, y2 format
                x1 = int(x_center_px - width_px / 2)
                y1 = int(y_center_px - height_px / 2)
                x2 = int(x_center_px + width_px / 2)
                y2 = int(y_center_px + height_px / 2)
                
                # Clip to image bounds
                x1 = max(0, min(x1, orig_w))
                y1 = max(0, min(y1, orig_h))
                x2 = max(0, min(x2, orig_w))
                y2 = max(0, min(y2, orig_h))
                
                boxes.append([x1, y1, x2, y2, objectness])
        
        return boxes
    
    def apply_nms(self, boxes):
        """
        Apply Non-Maximum Suppression with improved merging
        
        Args:
            boxes: List of [x1, y1, x2, y2, confidence]
        
        Returns:
            filtered_boxes: List of [x1, y1, x2, y2, confidence] after NMS
        """
        if len(boxes) == 0:
            return []
        
        boxes = np.array(boxes)
        
        # Extract coordinates and scores
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        scores = boxes[:, 4]
        
        # Compute areas
        areas = (x2 - x1) * (y2 - y1)
        
        # Sort by confidence
        order = scores.argsort()[::-1]
        
        keep = []
        
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            # Compute IoU with remaining boxes
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            
            intersection = w * h
            iou = intersection / (areas[i] + areas[order[1:]] - intersection + 1e-6)
            
            # IMPROVED: More aggressive merging
            # Remove boxes with IoU > threshold (even lower overlap = merge)
            inds = np.where(iou <= self.nms_threshold)[0]
            order = order[inds + 1]
        
        final_boxes = boxes[keep]
        
        # ADDITIONAL: Merge very close boxes by averaging
        if len(final_boxes) > 1:
            merged = []
            used = set()
            
            for i in range(len(final_boxes)):
                if i in used:
                    continue
                    
                current = final_boxes[i]
                group = [current]
                
                for j in range(i + 1, len(final_boxes)):
                    if j in used:
                        continue
                    
                    # Check if centers are very close
                    c1_x = (current[0] + current[2]) / 2
                    c1_y = (current[1] + current[3]) / 2
                    c2_x = (final_boxes[j][0] + final_boxes[j][2]) / 2
                    c2_y = (final_boxes[j][1] + final_boxes[j][3]) / 2
                    
                    dist = np.sqrt((c1_x - c2_x)**2 + (c1_y - c2_y)**2)
                    
                    # If centers are within 100 pixels, merge them
                    if dist < 100:
                        group.append(final_boxes[j])
                        used.add(j)
                
                # Average the group
                if len(group) > 1:
                    avg_box = np.mean(group, axis=0)
                    avg_box[4] = np.max([b[4] for b in group])  # Keep highest confidence
                    merged.append(avg_box)
                else:
                    merged.append(current)
            
            return merged
        
        return final_boxes.tolist()
    
    @torch.no_grad()
    def detect(self, image):
        """
        Detect jasmine flowers in image
        
        Args:
            image: OpenCV image (BGR format)
        
        Returns:
            boxes: List of [x1, y1, x2, y2, confidence]
            count: Number of detected flowers
        """
        # Preprocess
        tensor, original_size = self.preprocess_image(image)
        tensor = tensor.to(self.device)
        
        # Inference
        predictions = self.model(tensor)
        
        # Decode predictions
        boxes = self.decode_predictions(predictions, original_size)
        
        # Apply NMS
        boxes = self.apply_nms(boxes)
        
        return boxes, len(boxes)
    
    def draw_detections(self, image, boxes):
        """
        Draw bounding boxes on image
        
        Args:
            image: OpenCV image (BGR format)
            boxes: List of [x1, y1, x2, y2, confidence]
        
        Returns:
            annotated_image: Image with bounding boxes drawn
        """
        annotated = image.copy()
        
        for box in boxes:
            x1, y1, x2, y2, conf = box
            
            # Convert to integers
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # Draw rectangle
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f'Jasmine: {conf:.2f}'
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            
            # Background for text
            cv2.rectangle(annotated, (x1, y1 - text_h - 10), (x1 + text_w, y1), (0, 255, 0), -1)
            
            # Text
            cv2.putText(annotated, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        
        # Add count at top
        count_text = f'Total Flowers: {len(boxes)}'
        cv2.putText(annotated, count_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        
        return annotated


def test_inference():
    """Test inference on a sample image"""
    print("=" * 70)
    print("TESTING INFERENCE MODULE")
    print("=" * 70)
    print()
    
    # Paths
    checkpoint_path = "D:/jasmine-flower-detection/runs/train/*/checkpoints/best.pth"
    test_image_path = "D:/jasmine-flower-detection/dataset/cleaned/test/images"
    
    # Find the most recent checkpoint
    from glob import glob
    checkpoints = glob(str(Path(checkpoint_path)))
    
    if len(checkpoints) == 0:
        print("❌ No checkpoint found!")
        print("Please wait for training to complete first.")
        return
    
    checkpoint_path = checkpoints[0]
    
    # Load detector
    detector = JasmineDetector(
        checkpoint_path=checkpoint_path,
        conf_threshold=0.3,
        nms_threshold=0.4
    )
    
    # Get a test image
    test_images = list(Path(test_image_path).glob("*.jpg"))
    if len(test_images) == 0:
        print("❌ No test images found!")
        return
    
    test_img_path = test_images[0]
    print(f"\nTesting on: {test_img_path.name}")
    
    # Load image
    image = cv2.imread(str(test_img_path))
    
    # Detect
    boxes, count = detector.detect(image)
    
    print(f"\n✓ Detection complete!")
    print(f"Detected {count} jasmine flowers")
    
    # Draw detections
    result = detector.draw_detections(image, boxes)
    
    # Save result
    output_path = Path("D:/jasmine-flower-detection/screenshots/test_detection.jpg")
    output_path.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(output_path), result)
    
    print(f"\n✓ Result saved to: {output_path}")
    print()
    print("=" * 70)


if __name__ == "__main__":
    test_inference()
