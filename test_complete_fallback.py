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

def rotate_image(image, angle):
    image_center = tuple(np.array(image.shape[1::-1]) / 2)
    rot_mat = cv2.getRotationMatrix2D(image_center, angle, 1.0)
    result = cv2.warpAffine(image, rot_mat, image.shape[1::-1], flags=cv2.INTER_LINEAR)
    return result

def detect_faces_robust(gray, is_training=True):
    # Tier 1: Main High-Quality Strategies
    strategies = [
        # (cascade_name, preprocessing, scaleFactor, minNeighbors, minSize)
        ('alt2', lambda g: g, 1.05, 4, (30, 30)),
        ('default', lambda g: g, 1.05, 4, (30, 30)),
        ('alt', lambda g: g, 1.05, 4, (30, 30)),
        ('profile', lambda g: g, 1.05, 4, (30, 30)),
        
        ('alt2', lambda g: clahe.apply(g), 1.05, 4, (30, 30)),
        ('default', lambda g: clahe.apply(g), 1.05, 4, (30, 30)),
        ('profile', lambda g: clahe.apply(g), 1.05, 4, (30, 30)),
    ]
    
    for cascade_name, prep, scale, neighbors, min_size in strategies:
        processed = prep(gray)
        faces = cascades[cascade_name].detectMultiScale(processed, scaleFactor=scale, minNeighbors=neighbors, minSize=min_size)
        if len(faces) > 0:
            return faces, processed

    if not is_training:
        return [], gray

    # Tier 2: Rotation Strategies (Training Only)
    for angle in [-10, 10, -15, 15, -20, 20]:
        rotated = rotate_image(gray, angle)
        for cascade_name in ['alt2', 'default', 'profile']:
            faces = cascades[cascade_name].detectMultiScale(rotated, scaleFactor=1.05, minNeighbors=3, minSize=(24, 24))
            if len(faces) > 0:
                return faces, rotated

    # Tier 3: Extremely Lenient Strategies (Training Only)
    lenient_strategies = [
        ('alt2', lambda g: g, 1.03, 2, (16, 16)),
        ('default', lambda g: g, 1.03, 2, (16, 16)),
        ('profile', lambda g: g, 1.03, 2, (16, 16)),
        ('alt2', lambda g: clahe.apply(g), 1.03, 2, (16, 16)),
        ('default', lambda g: clahe.apply(g), 1.03, 2, (16, 16)),
        
        # Absolute last resort (neighbors=1)
        ('default', lambda g: g, 1.03, 1, (16, 16)),
        ('profile', lambda g: g, 1.03, 1, (16, 16)),
    ]
    
    for cascade_name, prep, scale, neighbors, min_size in lenient_strategies:
        processed = prep(gray)
        faces = cascades[cascade_name].detectMultiScale(processed, scaleFactor=scale, minNeighbors=neighbors, minSize=min_size)
        if len(faces) > 0:
            return faces, processed

    # Tier 4: Rotation + Lenient / Gamma Adjustment (Absolute Recovery for Training)
    for angle in [-10, 10, -20, 20]:
        rotated = rotate_image(gray, angle)
        for cascade_name in ['default', 'alt2', 'profile']:
            faces = cascades[cascade_name].detectMultiScale(rotated, scaleFactor=1.02, minNeighbors=1, minSize=(16, 16))
            if len(faces) > 0:
                return faces, rotated

    # Gamma adjustments
    for gamma in [0.7, 1.5, 2.0]:
        invGamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        gamma_img = cv2.LUT(gray, table)
        for cascade_name in ['default', 'alt2', 'profile']:
            faces = cascades[cascade_name].detectMultiScale(gamma_img, scaleFactor=1.03, minNeighbors=1, minSize=(16, 16))
            if len(faces) > 0:
                return faces, gamma_img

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
    robust_detected = 0
    
    print(f"\nEvaluating folder: {item} ({total_imgs} images)")
    
    for img_file in image_files:
        img_path = os.path.join(item_path, img_file)
        try:
            pil_image = Image.open(img_path).convert('L')
            gray = np.array(pil_image, 'uint8')
            
            # Robust
            faces_rob, _ = detect_faces_robust(gray, is_training=True)
            if len(faces_rob) > 0:
                robust_detected += 1
            else:
                print(f"  [MISS] {img_file} - No faces found by any strategy")
        except Exception as e:
            print(f"  [ERROR] {img_file}: {e}")
            
    print(f"  Result for {item}:")
    print(f"    Robust Detection Rate: {robust_detected}/{total_imgs} ({robust_detected/total_imgs*100:.1f}%)")
