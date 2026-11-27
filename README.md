# 🌸 Jasmine Flower Detection System

An AI-powered web application for detecting and counting jasmine flowers in images using a custom-built CNN model.

## 📋 Project Overview

This system uses a custom Convolutional Neural Network (CNN) trained from scratch to detect jasmine flowers in images. The model uses a YOLO-style architecture for real-time object detection.

### Key Features:
- ✅ **Custom CNN Model** - Trained from random initialization (no transfer learning)
- ✅ **Web Interface** - User-friendly Flask application
- ✅ **Real-time Detection** - Fast GPU-accelerated inference
- ✅ **Flower Counting** - Automatic counting of detected flowers
- ✅ **Adjustable Confidence** - Customize detection sensitivity
- ✅ **Visual Results** - Bounding boxes with confidence scores

## 🎯 Dataset

**Source:** Roboflow Universe - Jasminum sambac flower detection v4  
**License:** CC BY 4.0  
**URL:** https://universe.roboflow.com/jasmine-harvester/jasminum-sambac-flower-detection

**Statistics:**
- Total Images: 2,709
- Training: 2,121 images
- Validation: 399 images
- Testing: 189 images
- Total Annotations: 22,828 jasmine flowers

## 🏗️ Model Architecture

**Type:** Single-shot grid-based detector (YOLO-style)

**Components:**
1. **Backbone:** 5 convolutional blocks (32 → 64 → 128 → 256 → 512 filters)
2. **Neck:** 3 feature refinement layers
3. **Head:** Detection prediction layer (13×13 grid, 5 outputs per cell)

**Parameters:** 9,521,445 (trained from scratch)  
**Model Size:** ~36 MB  
**Input:** 416×416 RGB images  
**Output:** 13×13 grid with [objectness, x, y, w, h] per cell

## 💻 System Requirements

### Hardware:
- **GPU:** NVIDIA GPU with 6GB+ VRAM (8GB recommended)
- **RAM:** 8GB+ (16GB recommended)
- **Storage:** 5GB+ for dataset and models

### Software:
- **OS:** Windows 10/11 (Linux/Mac also supported)
- **Python:** 3.8 - 3.10
- **CUDA:** 12.1+ (for GPU acceleration)

## 🚀 Installation

### 1. Clone or Download Project
```bash
cd jasmine-flower-detection
```

### 2. Install Dependencies
```bash
# Install PyTorch with CUDA support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install other requirements
pip install -r requirements_flask.txt
```

### 3. Verify GPU Setup
```bash
python src/utils/system_check.py
```

## 🏋️ Training the Model

### Quick Test (2 epochs)
```bash
python src/quick_test.py
```

### Full Training (100 epochs)
```bash
python src/train.py
```

**Training Time:** ~1-2 hours on RTX 4060 GPU  
**Checkpoints:** Saved in `runs/train/<timestamp>/checkpoints/`

### Monitor Training
```powershell
# Check latest training output
Get-Content runs/train/<timestamp>/logs/training_log_*.json
```

## 🌐 Running the Web Application

### 1. Start Flask Server
```bash
python app.py
```

### 2. Open Browser
Navigate to: **http://localhost:5000**

### 3. Use the Application
1. Upload an image (PNG, JPG, JPEG)
2. Adjust confidence threshold if needed
3. Click "Detect Flowers"
4. View results with bounding boxes
5. Download annotated image

## 📁 Project Structure

```
jasmine-flower-detection/
├── app.py                      # Flask web application
├── dataset/
│   ├── raw/                    # Original dataset from Roboflow
│   └── cleaned/                # Cleaned dataset (class remapping)
├── src/
│   ├── models/
│   │   ├── jasmine_detector.py # Custom CNN architecture
│   │   └── loss.py             # Detection loss function
│   ├── data/
│   │   └── dataset.py          # PyTorch dataset loader
│   ├── utils/
│   │   ├── inference.py        # Inference engine
│   │   └── system_check.py     # System verification
│   ├── train.py                # Training script
│   └── quick_test.py           # Quick training test
├── templates/
│   └── index.html              # Web interface
├── static/
│   ├── css/
│   │   └── style.css           # Stylesheet
│   └── js/
│       └── main.js             # Frontend logic
├── runs/                       # Training outputs
├── checkpoints/                # Saved models
├── uploads/                    # Uploaded images
├── results/                    # Detection results
└── screenshots/                # Sample outputs
```

## 📊 Model Performance

**Training Configuration:**
- Optimizer: Adam
- Learning Rate: 0.001 (with ReduceLROnPlateau)
- Batch Size: 16
- Epochs: 100
- Loss: Custom detection loss (objectness + coordinate + size)

**Loss Components:**
- λ_coord = 5.0 (coordinate loss weight)
- λ_size = 5.0 (size loss weight)
- λ_obj = 1.0 (objectness with object)
- λ_noobj = 0.5 (objectness without object)

## 🔧 Configuration

### Adjust Confidence Threshold
In `app.py` or via web interface:
```python
detector = JasmineDetector(
    checkpoint_path=checkpoint_path,
    conf_threshold=0.3,  # 0.0 - 1.0
    nms_threshold=0.4    # IoU threshold
)
```

### Change Model Parameters
In `src/train.py`:
```python
CONFIG = {
    'batch_size': 16,
    'num_epochs': 100,
    'learning_rate': 0.001,
    'image_size': 416,
    'grid_size': 13,
}
```

## 🐛 Troubleshooting

### GPU Not Detected
```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# Reinstall PyTorch with CUDA
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### Out of Memory (OOM)
Reduce batch size in `src/train.py`:
```python
'batch_size': 8,  # Try 8 or 4 instead of 16
```

### Model Not Loading
Ensure training completed and checkpoint exists:
```powershell
Get-ChildItem -Recurse runs/train/*/checkpoints/best.pth
```

## 📝 License & Attribution

**Code:** This project is for academic purposes.

**Dataset:**  
- Source: Roboflow Universe
- Project: Jasminum sambac flower detection
- License: CC BY 4.0
- URL: https://universe.roboflow.com/jasmine-harvester/jasminum-sambac-flower-detection

## 🎓 Academic Information

**Project Type:** Object Detection System  
**Approach:** Custom CNN from scratch (no transfer learning)  
**Framework:** PyTorch  
**Web Framework:** Flask

**Key Achievements:**
- Built complete object detection pipeline from scratch
- Trained custom model without pretrained weights
- Deployed as functional web application
- Achieved real-time inference on consumer GPU

## 📧 Support

For issues or questions about this project, please check:
1. This README file
2. Code comments in source files
3. Training logs in `runs/train/`

## 🙏 Acknowledgments

- Dataset provided by Roboflow Universe community
- YOLO architecture concepts for detection approach
- PyTorch framework for deep learning implementation

---

**Developed for Academic Project | 2026**
