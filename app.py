"""
Flask Web Application for Jasmine Flower Detection
Allows users to upload images and get flower detection results
"""

from flask import Flask, render_template, request, jsonify, send_from_directory
import os
import cv2
import numpy as np
from pathlib import Path
from werkzeug.utils import secure_filename
import base64
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from utils.inference import JasmineDetector

# Initialize Flask app
app = Flask(__name__)

# Configuration
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['RESULTS_FOLDER'] = 'results'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}

# Create folders
Path(app.config['UPLOAD_FOLDER']).mkdir(exist_ok=True)
Path(app.config['RESULTS_FOLDER']).mkdir(exist_ok=True)

# Global detector (will be initialized when model is ready)
detector = None


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def initialize_detector():
    """Initialize the detector with trained model"""
    global detector
    
    if detector is not None:
        return True
    
    # Find the best checkpoint
    checkpoint_pattern = "runs/train/*/checkpoints/best.pth"
    from glob import glob
    checkpoints = glob(checkpoint_pattern)
    
    if len(checkpoints) == 0:
        print("⚠ No trained model found. Please train the model first.")
        return False
    
    # Use the most recent checkpoint
    checkpoint_path = sorted(checkpoints)[-1]
    
    try:
        detector = JasmineDetector(
            checkpoint_path=checkpoint_path,
            conf_threshold=0.3,  # Lower to detect more flowers
            nms_threshold=0.5,   # Merge overlapping detections
            device='cuda'
        )
        print(f"✓ Model loaded from: {checkpoint_path}")
        return True
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return False


@app.route('/')
def index():
    """Home page"""
    model_loaded = detector is not None
    return render_template('index.html', model_loaded=model_loaded)


@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and detection"""
    
    # Check if model is loaded
    if detector is None:
        if not initialize_detector():
            return jsonify({
                'success': False,
                'error': 'Model not loaded. Please train the model first.'
            })
    
    # Check if file is present
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file uploaded'})
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'})
    
    if not allowed_file(file.filename):
        return jsonify({
            'success': False,
            'error': 'Invalid file type. Allowed: PNG, JPG, JPEG'
        })
    
    try:
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Read image
        image = cv2.imread(filepath)
        
        if image is None:
            return jsonify({'success': False, 'error': 'Failed to read image'})
        
        # Get confidence threshold from request (optional)
        conf_threshold = float(request.form.get('confidence', 0.3))
        detector.conf_threshold = conf_threshold
        
        # Perform detection
        boxes, count = detector.detect(image)
        
        # Draw detections
        result_image = detector.draw_detections(image, boxes)
        
        # Save result
        result_filename = f"result_{filename}"
        result_path = os.path.join(app.config['RESULTS_FOLDER'], result_filename)
        cv2.imwrite(result_path, result_image)
        
        # Convert result to base64 for display
        _, buffer = cv2.imencode('.jpg', result_image)
        result_base64 = base64.b64encode(buffer).decode('utf-8')
        
        # Prepare response
        return jsonify({
            'success': True,
            'count': count,
            'boxes': [[int(b) for b in box[:4]] + [float(box[4])] for box in boxes],
            'result_image': f'data:image/jpeg;base64,{result_base64}',
            'result_filename': result_filename
        })
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/results/<filename>')
def download_result(filename):
    """Download result image"""
    return send_from_directory(app.config['RESULTS_FOLDER'], filename)


@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'running',
        'model_loaded': detector is not None
    })


@app.route('/update_confidence', methods=['POST'])
def update_confidence():
    """Update confidence threshold"""
    try:
        conf_threshold = float(request.json.get('confidence', 0.3))
        
        if detector is not None:
            detector.conf_threshold = conf_threshold
            return jsonify({'success': True, 'confidence': conf_threshold})
        else:
            return jsonify({'success': False, 'error': 'Model not loaded'})
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


if __name__ == '__main__':
    print("=" * 70)
    print("JASMINE FLOWER DETECTION - WEB APPLICATION")
    print("=" * 70)
    print()
    
    # Try to initialize detector
    if initialize_detector():
        print("✓ Detector initialized successfully")
    else:
        print("⚠ Detector not initialized. Model will load on first request.")
    
    print()
    print("Starting Flask server...")
    print("Access the application at: http://localhost:5000")
    print()
    print("=" * 70)
    print()
    
    # Run Flask app
    app.run(debug=True, host='0.0.0.0', port=5000)
