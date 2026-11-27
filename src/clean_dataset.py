"""
Dataset Cleaning Script for Jasmine Flower Detection
Removes class-0 (bud) annotations and prepares single-class dataset
"""

import os
import shutil
from pathlib import Path

# Paths
RAW_DIR = Path("D:/jasmine-flower-detection/dataset/raw")
CLEAN_DIR = Path("D:/jasmine-flower-detection/dataset/cleaned")

# The 4 files containing class-0 annotations
FILES_WITH_CLASS0 = [
    ("train", "IMG20220609184317_jpg.rf.eb32843f22ae15c305b274bbfc7f309b"),
    ("train", "IMG20220609184324_jpg.rf.6307309955e04b0908fc147019c4fd03"),
    ("train", "IMG_20220609_183058_jpg.rf.38c2bc59ade1759e16cf661b476bed11"),
    ("valid", "IMG_20220609_072501_jpg.rf.fc87fa640b7989a636cde8202899fa54"),
]

def clean_dataset():
    """Copy dataset and remove class-0 annotations"""
    
    print("=" * 60)
    print("JASMINE FLOWER DETECTION - DATASET CLEANING")
    print("=" * 60)
    print()
    
    # Create cleaned directory structure
    print("Step 1: Creating cleaned dataset directory structure...")
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    
    for split in ["train", "valid", "test"]:
        (CLEAN_DIR / split / "images").mkdir(parents=True, exist_ok=True)
        (CLEAN_DIR / split / "labels").mkdir(parents=True, exist_ok=True)
    
    print(f"✓ Created: {CLEAN_DIR}")
    print()
    
    # Copy all images
    print("Step 2: Copying all images...")
    total_images = 0
    
    for split in ["train", "valid", "test"]:
        src_images = RAW_DIR / split / "images"
        dst_images = CLEAN_DIR / split / "images"
        
        image_files = list(src_images.glob("*.jpg")) + list(src_images.glob("*.jpeg")) + list(src_images.glob("*.png"))
        
        for img_file in image_files:
            shutil.copy2(img_file, dst_images / img_file.name)
            total_images += 1
        
        print(f"  {split:>5}: {len(image_files)} images copied")
    
    print(f"✓ Total images copied: {total_images}")
    print()
    
    # Process label files
    print("Step 3: Processing label files...")
    total_labels = 0
    modified_labels = 0
    class0_removed = 0
    class1_kept = 0
    
    for split in ["train", "valid", "test"]:
        src_labels = RAW_DIR / split / "labels"
        dst_labels = CLEAN_DIR / split / "labels"
        
        label_files = list(src_labels.glob("*.txt"))
        
        for label_file in label_files:
            total_labels += 1
            
            # Read original annotations
            with open(label_file, 'r') as f:
                lines = f.readlines()
            
            # Filter out class-0 annotations
            cleaned_lines = []
            removed_from_this_file = 0
            
            for line in lines:
                if line.strip():  # Skip empty lines
                    class_id = int(line.split()[0])
                    
                    if class_id == 0:
                        class0_removed += 1
                        removed_from_this_file += 1
                    elif class_id == 1:
                        # Remap class 1 to class 0 (single-class detector)
                        parts = line.split()
                        parts[0] = '0'  # Change class ID from 1 to 0
                        cleaned_lines.append(' '.join(parts) + '\n')
                        class1_kept += 1
            
            # Write cleaned label file
            with open(dst_labels / label_file.name, 'w') as f:
                f.writelines(cleaned_lines)
            
            if removed_from_this_file > 0:
                modified_labels += 1
                print(f"  Modified: {split}/{label_file.name} (removed {removed_from_this_file} class-0 annotations)")
    
    print(f"✓ Total label files processed: {total_labels}")
    print(f"✓ Modified label files: {modified_labels}")
    print(f"✓ Class-0 annotations removed: {class0_removed}")
    print(f"✓ Class-1 annotations kept (remapped to class-0): {class1_kept}")
    print()
    
    # Create updated data.yaml
    print("Step 4: Creating updated data.yaml...")
    
    yaml_content = """# Jasmine Flower Detection Dataset (Cleaned)
# Original dataset: Roboflow - Jasminum sambac flower detection v4
# License: CC BY 4.0
# Source: https://universe.roboflow.com/jasmine-harvester/jasminum-sambac-flower-detection

# Dataset paths (relative to this file)
train: train/images
val: valid/images
test: test/images

# Number of classes
nc: 1

# Class names
names: ['Jasmine']

# Dataset statistics
# Total images: 2709
# Train: 2121 images
# Valid: 399 images
# Test: 189 images
# Total annotations: 22,828 jasmine flowers (after removing 4 bud annotations)

# Cleaning performed:
# - Removed 4 class-0 (bud) annotations
# - Remapped class-1 (flower) to class-0 for single-class detection
# - Original dataset preserved in dataset/raw/
"""
    
    with open(CLEAN_DIR / "data.yaml", 'w') as f:
        f.write(yaml_content)
    
    print(f"✓ Created: {CLEAN_DIR / 'data.yaml'}")
    print()
    
    # Verify the cleaning
    print("Step 5: Verifying cleaned dataset...")
    
    for split in ["train", "valid", "test"]:
        img_count = len(list((CLEAN_DIR / split / "images").glob("*.jpg")))
        img_count += len(list((CLEAN_DIR / split / "images").glob("*.jpeg")))
        img_count += len(list((CLEAN_DIR / split / "images").glob("*.png")))
        
        label_count = len(list((CLEAN_DIR / split / "labels").glob("*.txt")))
        
        print(f"  {split:>5}: {img_count} images, {label_count} labels")
        
        if img_count != label_count:
            print(f"  ⚠ WARNING: Image-label count mismatch in {split}!")
    
    print()
    print("=" * 60)
    print("DATASET CLEANING COMPLETE!")
    print("=" * 60)
    print()
    print(f"Original dataset: {RAW_DIR}")
    print(f"Cleaned dataset:  {CLEAN_DIR}")
    print()
    print("Summary:")
    print(f"  • Images: {total_images}")
    print(f"  • Label files: {total_labels}")
    print(f"  • Class-0 (buds) removed: {class0_removed}")
    print(f"  • Class-1 (flowers) remapped to class-0: {class1_kept}")
    print(f"  • Final configuration: Single-class detector (Jasmine)")
    print()
    print("Next step: Visual inspection of random samples from cleaned dataset")
    print()

if __name__ == "__main__":
    clean_dataset()
