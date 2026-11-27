// Jasmine Flower Detection - Frontend JavaScript

// Global variables
let uploadedFile = null;
let resultFilename = null;

// DOM Elements
const uploadBox = document.getElementById('uploadBox');
const fileInput = document.getElementById('fileInput');
const previewSection = document.getElementById('previewSection');
const previewImage = document.getElementById('previewImage');
const detectBtn = document.getElementById('detectBtn');
const loadingIndicator = document.getElementById('loadingIndicator');
const resultsSection = document.getElementById('resultsSection');
const resultImage = document.getElementById('resultImage');
const flowerCount = document.getElementById('flowerCount');
const detectionDetails = document.getElementById('detectionDetails');
const downloadBtn = document.getElementById('downloadBtn');
const newImageBtn = document.getElementById('newImageBtn');
const errorMessage = document.getElementById('errorMessage');
const confidenceSlider = document.getElementById('confidenceSlider');
const confidenceValue = document.getElementById('confidenceValue');

// Initialize
document.addEventListener('DOMContentLoaded', function() {
    setupEventListeners();
});

function setupEventListeners() {
    // File upload click
    uploadBox.addEventListener('click', () => fileInput.click());
    
    // File selection
    fileInput.addEventListener('change', handleFileSelect);
    
    // Drag and drop
    uploadBox.addEventListener('dragover', handleDragOver);
    uploadBox.addEventListener('dragleave', handleDragLeave);
    uploadBox.addEventListener('drop', handleDrop);
    
    // Detect button
    detectBtn.addEventListener('click', handleDetect);
    
    // Download button
    downloadBtn.addEventListener('click', handleDownload);
    
    // New image button
    newImageBtn.addEventListener('click', resetApp);
    
    // Confidence slider
    confidenceSlider.addEventListener('input', function() {
        confidenceValue.textContent = parseFloat(this.value).toFixed(2);
    });
}

function handleFileSelect(event) {
    const file = event.target.files[0];
    if (file) {
        processFile(file);
    }
}

function handleDragOver(event) {
    event.preventDefault();
    uploadBox.classList.add('dragover');
}

function handleDragLeave(event) {
    event.preventDefault();
    uploadBox.classList.remove('dragover');
}

function handleDrop(event) {
    event.preventDefault();
    uploadBox.classList.remove('dragover');
    
    const file = event.dataTransfer.files[0];
    if (file) {
        processFile(file);
    }
}

function processFile(file) {
    // Validate file type
    const allowedTypes = ['image/png', 'image/jpeg', 'image/jpg'];
    if (!allowedTypes.includes(file.type)) {
        showError('Invalid file type. Please upload PNG, JPG, or JPEG images.');
        return;
    }
    
    // Validate file size (16MB max)
    const maxSize = 16 * 1024 * 1024;
    if (file.size > maxSize) {
        showError('File too large. Maximum size is 16MB.');
        return;
    }
    
    uploadedFile = file;
    
    // Show preview
    const reader = new FileReader();
    reader.onload = function(e) {
        previewImage.src = e.target.result;
        previewSection.style.display = 'block';
        hideError();
        resultsSection.style.display = 'none';
    };
    reader.readAsDataURL(file);
}

async function handleDetect() {
    if (!uploadedFile) {
        showError('Please select an image first.');
        return;
    }
    
    // Show loading
    loadingIndicator.style.display = 'block';
    previewSection.style.display = 'none';
    resultsSection.style.display = 'none';
    hideError();
    
    // Prepare form data
    const formData = new FormData();
    formData.append('file', uploadedFile);
    formData.append('confidence', confidenceSlider.value);
    
    try {
        const response = await fetch('/upload', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        loadingIndicator.style.display = 'none';
        
        if (data.success) {
            displayResults(data);
        } else {
            showError(data.error || 'Detection failed. Please try again.');
            previewSection.style.display = 'block';
        }
    } catch (error) {
        loadingIndicator.style.display = 'none';
        showError('Network error. Please check your connection and try again.');
        previewSection.style.display = 'block';
        console.error('Error:', error);
    }
}

function displayResults(data) {
    // Update count
    flowerCount.textContent = data.count;
    
    // Update result image
    resultImage.src = data.result_image;
    
    // Store result filename for download
    resultFilename = data.result_filename;
    
    // Display detection details
    if (data.boxes && data.boxes.length > 0) {
        let detailsHTML = '';
        data.boxes.forEach((box, index) => {
            const [x1, y1, x2, y2, confidence] = box;
            detailsHTML += `
                <div class="detection-item">
                    <strong>Flower ${index + 1}</strong><br>
                    Position: (${x1}, ${y1}) to (${x2}, ${y2})<br>
                    Confidence: ${(confidence * 100).toFixed(1)}%
                </div>
            `;
        });
        detectionDetails.innerHTML = detailsHTML;
    } else {
        detectionDetails.innerHTML = '<p>No flowers detected. Try adjusting the confidence threshold.</p>';
    }
    
    // Show results
    resultsSection.style.display = 'block';
}

function handleDownload() {
    if (resultFilename) {
        window.location.href = `/results/${resultFilename}`;
    }
}

function resetApp() {
    uploadedFile = null;
    resultFilename = null;
    fileInput.value = '';
    previewSection.style.display = 'none';
    loadingIndicator.style.display = 'none';
    resultsSection.style.display = 'none';
    hideError();
    
    // Scroll to top
    window.scrollTo({ top: 0, behavior: 'smooth' });
}

function showError(message) {
    errorMessage.textContent = message;
    errorMessage.style.display = 'block';
    
    // Auto-hide after 5 seconds
    setTimeout(() => {
        hideError();
    }, 5000);
}

function hideError() {
    errorMessage.style.display = 'none';
}

// Update confidence threshold on server
async function updateConfidenceOnServer(confidence) {
    try {
        await fetch('/update_confidence', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ confidence: confidence })
        });
    } catch (error) {
        console.error('Error updating confidence:', error);
    }
}

// Update confidence when slider changes
let confidenceUpdateTimeout;
confidenceSlider.addEventListener('change', function() {
    clearTimeout(confidenceUpdateTimeout);
    confidenceUpdateTimeout = setTimeout(() => {
        updateConfidenceOnServer(parseFloat(this.value));
    }, 500);
});
