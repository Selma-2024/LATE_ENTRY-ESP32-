import cv2
import os
import numpy as np
from PIL import Image

config_path = 'config.json'
import json
with open(config_path, 'r') as f:
    config = json.load(f)
dataset_path = config['detection'].get('dataset_path', '.')

cascade_dir = cv2.data.haarcascades
cascades = {
    'default': cv2.CascadeClassifier(os.path.join(cascade_dir, 'haarcascade_frontalface_default.xml')),
    'alt2': cv2.CascadeClassifier(os.path.join(cascade_dir, 'haarcascade_frontalface_alt2.xml')),
    'alt': cv2.CascadeClassifier(os.path.join(cascade_dir, 'haarcascade_frontalface_alt.xml')),
    'profile': cv2.CascadeClassifier(os.path.join(cascade_dir, 'haarcascade_profileface.xml'))
}

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def detect_faces_robust(gray):
    # Try different strategies sequentially. Return faces from the first strategy that detects any face.
    
    # List of (cascade_name, preprocessing_func, scaleFactor, minNeighbors, minSize)
    strategies = [
        # Raw Grayscale Strategies
        ('alt2', lambda g: g, 1.05, 4, (30, 30)),
        ('default', lambda g: g, 1.05, 4, (30, 30)),
        ('alt', lambda g: g, 1.05, 4, (30, 30)),
        ('profile', lambda g: g, 1.05, 4, (30, 30)),
        
        # CLAHE (Adaptive Histogram Equalization) Strategies
        ('alt2', lambda g: clahe.apply(g), 1.05, 4, (30, 30)),
        ('default', lambda g: clahe.apply(g), 1.05, 4, (30, 30)),
        ('profile', lambda g: clahe.apply(g), 1.05, 4, (30, 30)),
        
        # Global Equalization (Original Method) Strategies
        ('default', lambda g: cv2.equalizeHist(g), 1.05, 6, (50, 50)),
        ('alt2', lambda g: cv2.equalizeHist(g), 1.05, 5, (40, 40)),
        
        # Even more lenient raw gray settings
        ('alt2', lambda g: g, 1.05, 3, (24, 24)),
        ('default', lambda g: g, 1.05, 3, (24, 24)),
    ]
    
    for cascade_name, prep, scale, neighbors, min_size in strategies:
        processed = prep(gray)
        faces = cascades[cascade_name].detectMultiScale(
            processed,
            scaleFactor=scale,
            minNeighbors=neighbors,
            minSize=min_size
        )
        if len(faces) > 0:
            # Return detected faces, plus the processed image that was used
            # so we can crop the ROI from it (or crop from original raw gray / CLAHE / equalized).
            # Wait, the LBPH face recognizer expects histogram equalized ROI.
            # So we can crop from the original raw/clahe image, and then run cv2.equalizeHist on the cropped face ROI!
            return faces, processed
            
    return [], gray

# Let's count success rate for each folder
exclude = {'__pycache__', '.git', '.venv', 'venv', 'env', 'captured_photos', 'models', 'haarcascade', 'logs'}
for item in os.listdir(dataset_path):
    if item.lower() in exclude or item.startswith('.'):
        continue
    item_path = os.path.join(dataset_path, item)
    if not os.path.isdir(item_path):
        continue
        
    image_files = [f for f in os.listdir(item_path) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    if not image_files:
        continue
        
    total_imgs = len(image_files)
    orig_detected = 0
    robust_detected = 0
    
    print(f"\nEvaluating folder: {item} ({total_imgs} images)")
    
    for img_file in image_files:
        img_path = os.path.join(item_path, img_file)
        try:
            pil_image = Image.open(img_path).convert('L')
            gray = np.array(pil_image, 'uint8')
            
            # Original
            eq_gray = cv2.equalizeHist(gray)
            faces_orig = cascades['default'].detectMultiScale(eq_gray, scaleFactor=1.05, minNeighbors=6, minSize=(50, 50))
            if len(faces_orig) > 0:
                orig_detected += 1
                
            # Robust
            faces_rob, _ = detect_faces_robust(gray)
            if len(faces_rob) > 0:
                robust_detected += 1
            else:
                print(f"  [MISS] {img_file} - No faces found by any strategy")
        except Exception as e:
            print(f"  [ERROR] {img_file}: {e}")
            
    print(f"  Result for {item}:")
    print(f"    Original Detection Rate: {orig_detected}/{total_imgs} ({orig_detected/total_imgs*100:.1f}%)")
    print(f"    Robust Detection Rate:   {robust_detected}/{total_imgs} ({robust_detected/total_imgs*100:.1f}%)")
