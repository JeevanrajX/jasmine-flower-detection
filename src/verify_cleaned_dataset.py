"""
Verify Cleaned Dataset - Random Sample Inspection
Visualizes random samples to ensure cleaning was successful
"""

import os
import random
from pathlib import Path
import cv2

# Paths
CLEANED_DIR = Path("D:/jasmine-flower-detection/dataset/cleaned")
OUTPUT_DIR = Path("D:/jasmine-flower-detection/screenshots/cleaned_verification")

# Number of random samples to check from each split
SAMPLES_PER_SPLIT = 3

def draw_bounding_boxes(image_path, label_path, output_path):
    """Draw bounding boxes on image and save"""
    
    # Read image
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"  ✗ Failed to load image: {image_path.name}")
        return False
    
    height, width = img.shape[:2]
    
    # Read labels
    if not label_path.exists():
        print(f"  ✗ Label file not found: {label_path.name}")
        return False
    
    with open(label_path, 'r') as f:
        lines = f.readlines()
    
    bbox_count = 0
    
    # Draw each bounding box
    for line in lines:
        if line.strip():
            parts = line.strip().split()
            class_id = int(parts[0])
            x_center = float(parts[1])
            y_center = float(parts[2])
            bbox_width = float(parts[3])
            bbox_height = float(parts[4])
            
            # Convert YOLO format to pixel coordinates
            x_center_px = int(x_center * width)
            y_center_px = int(y_center * height)
            bbox_width_px = int(bbox_width * width)
            bbox_height_px = int(bbox_height * height)
            
            # Calculate top-left corner
            x1 = int(x_center_px - bbox_width_px / 2)
            y1 = int(y_center_px - bbox_height_px / 2)
            x2 = int(x_center_px + bbox_width_px / 2)
            y2 = int(y_center_px + bbox_height_px / 2)
            
            # Draw bounding box (green for class 0 - Jasmine)
            if class_id == 0:
                color = (0, 255, 0)  # Green
                label_text = "Jasmine"
            else:
                # This shouldn't happen after cleaning
                color = (0, 0, 255)  # Red
                label_text = f"Class-{class_id}"
                print(f"  ⚠ WARNING: Found unexpected class {class_id} in {label_path.name}")
            
            # Draw rectangle
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            
            # Draw label background
            (text_width, text_height), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, y1 - text_height - 4), (x1 + text_width, y1), color, -1)
            
            # Draw label text
            cv2.putText(img, label_text, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            bbox_count += 1
    
    # Add info text at top
    info_text = f"File: {image_path.name} | Boxes: {bbox_count}"
    cv2.putText(img, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(img, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
    
    # Save
    cv2.imwrite(str(output_path), img)
    return True

def verify_cleaned_dataset():
    """Inspect random samples from cleaned dataset"""
    
    print("=" * 60)
    print("VERIFYING CLEANED DATASET - RANDOM SAMPLE INSPECTION")
    print("=" * 60)
    print()
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {OUTPUT_DIR}")
    print()
    
    total_verified = 0
    
    # Process each split
    for split in ["train", "valid", "test"]:
        print(f"Inspecting {split} split:")
        print("-" * 40)
        
        images_dir = CLEANED_DIR / split / "images"
        labels_dir = CLEANED_DIR / split / "labels"
        
        # Get all image files
        image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.jpeg")) + list(images_dir.glob("*.png"))
        
        if len(image_files) == 0:
            print(f"  ✗ No images found in {split}!")
            continue
        
        # Select random samples
        num_samples = min(SAMPLES_PER_SPLIT, len(image_files))
        random_images = random.sample(image_files, num_samples)
        
        # Process each sample
        for i, img_path in enumerate(random_images, 1):
            label_path = labels_dir / (img_path.stem + ".txt")
            output_path = OUTPUT_DIR / f"{split}_{i:02d}_{img_path.name}"
            
            # Read label to count boxes
            bbox_count = 0
            if label_path.exists():
                with open(label_path, 'r') as f:
                    bbox_count = len([line for line in f if line.strip()])
            
            success = draw_bounding_boxes(img_path, label_path, output_path)
            
            if success:
                print(f"  ✓ Sample {i}: {img_path.name} ({bbox_count} flowers)")
                total_verified += 1
            else:
                print(f"  ✗ Sample {i}: Failed")
        
        print()
    
    print("=" * 60)
    print("VERIFICATION COMPLETE")
    print("=" * 60)
    print()
    print(f"Total samples verified: {total_verified}")
    print(f"Output location: {OUTPUT_DIR}")
    print()
    print("Please check the generated images to verify:")
    print("  • All bounding boxes are GREEN (class 0 - Jasmine)")
    print("  • No RED boxes should appear (would indicate unexpected classes)")
    print("  • Bounding boxes correctly surround jasmine flowers")
    print("  • No annotation errors or corrupted data")
    print()

if __name__ == "__main__":
    random.seed(42)  # For reproducibility
    verify_cleaned_dataset()
