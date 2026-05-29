"""
Face Trainer Module for Late Entry Detection System
Uses OpenCV LBPH (Local Binary Patterns Histograms) Face Recognizer
Lightweight - No TensorFlow or dlib required!

Features:
- Auto-discovers person folders with images
- Horizontal flip augmentation to double training samples
- Histogram equalization for lighting robustness
"""

import cv2
import os
import json
import numpy as np
from PIL import Image

# Global Haar Cascades Cache
_cascade_dir = cv2.data.haarcascades
_CASCADES = {
    'default': cv2.CascadeClassifier(os.path.join(_cascade_dir, 'haarcascade_frontalface_default.xml')),
    'alt2': cv2.CascadeClassifier(os.path.join(_cascade_dir, 'haarcascade_frontalface_alt2.xml')),
    'alt': cv2.CascadeClassifier(os.path.join(_cascade_dir, 'haarcascade_frontalface_alt.xml')),
    'profile': cv2.CascadeClassifier(os.path.join(_cascade_dir, 'haarcascade_profileface.xml'))
}
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def rotate_image(image, angle):
    """Rotate image by a given angle (in degrees)."""
    image_center = tuple(np.array(image.shape[1::-1]) / 2)
    rot_mat = cv2.getRotationMatrix2D(image_center, angle, 1.0)
    result = cv2.warpAffine(image, rot_mat, image.shape[1::-1], flags=cv2.INTER_LINEAR)
    return result


def detect_faces_robust(gray, is_training=False):
    """
    Robust multi-strategy face detection.
    Sequentially tries different cascades, pre-processing methods, and configurations.
    Returns (detected_faces, processed_gray_image).
    """
    strategies = [
        ('alt2', lambda g: g, 1.05, 4, (30, 30)),
        ('default', lambda g: g, 1.05, 4, (30, 30)),
        ('alt', lambda g: g, 1.05, 4, (30, 30)),
        ('profile', lambda g: g, 1.05, 4, (30, 30)),
        
        ('alt2', lambda g: _CLAHE.apply(g), 1.05, 4, (30, 30)),
        ('default', lambda g: _CLAHE.apply(g), 1.05, 4, (30, 30)),
        ('profile', lambda g: _CLAHE.apply(g), 1.05, 4, (30, 30)),

        # Lenient real-time fallback strategies (for higher distance, angles, or low contrast)
        ('alt2', lambda g: g, 1.05, 3, (24, 24)),
        ('default', lambda g: g, 1.05, 3, (24, 24)),
        ('alt', lambda g: g, 1.05, 3, (24, 24)),
        ('alt2', lambda g: _CLAHE.apply(g), 1.05, 3, (24, 24)),
        ('default', lambda g: _CLAHE.apply(g), 1.05, 3, (24, 24)),
    ]
    
    for cascade_name, prep, scale, neighbors, min_size in strategies:
        processed = prep(gray)
        faces = _CASCADES[cascade_name].detectMultiScale(
            processed, 
            scaleFactor=scale, 
            minNeighbors=neighbors, 
            minSize=min_size
        )
        if len(faces) > 0:
            return faces, processed

    if not is_training:
        return [], gray

    # Tier 2: Rotation Strategies (Training Only - finds tilted/slanted faces)
    for angle in [-10, 10, -15, 15, -20, 20]:
        rotated = rotate_image(gray, angle)
        for cascade_name in ['alt2', 'default', 'profile']:
            faces = _CASCADES[cascade_name].detectMultiScale(
                rotated, 
                scaleFactor=1.05, 
                minNeighbors=3, 
                minSize=(24, 24)
            )
            if len(faces) > 0:
                return faces, rotated

    # Tier 3: Extremely Lenient Strategies (Training Only - low resolution/shadowed faces)
    lenient_strategies = [
        ('alt2', lambda g: g, 1.03, 2, (16, 16)),
        ('default', lambda g: g, 1.03, 2, (16, 16)),
        ('profile', lambda g: g, 1.03, 2, (16, 16)),
        ('alt2', lambda g: _CLAHE.apply(g), 1.03, 2, (16, 16)),
        ('default', lambda g: _CLAHE.apply(g), 1.03, 2, (16, 16)),
        
        # Absolute last resort (neighbors=1)
        ('default', lambda g: g, 1.03, 1, (16, 16)),
        ('profile', lambda g: g, 1.03, 1, (16, 16)),
    ]
    
    for cascade_name, prep, scale, neighbors, min_size in lenient_strategies:
        processed = prep(gray)
        faces = _CASCADES[cascade_name].detectMultiScale(
            processed, 
            scaleFactor=scale, 
            minNeighbors=neighbors, 
            minSize=min_size
        )
        if len(faces) > 0:
            return faces, processed

    # Tier 4: Rotation + Lenient & Gamma correction (Training Only - recover absolute edge cases)
    for angle in [-10, 10, -20, 20]:
        rotated = rotate_image(gray, angle)
        for cascade_name in ['default', 'alt2', 'profile']:
            faces = _CASCADES[cascade_name].detectMultiScale(
                rotated, 
                scaleFactor=1.02, 
                minNeighbors=1, 
                minSize=(16, 16)
            )
            if len(faces) > 0:
                return faces, rotated

    # Gamma adjustments (brightness correction)
    for gamma in [0.7, 1.5, 2.0]:
        invGamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        gamma_img = cv2.LUT(gray, table)
        for cascade_name in ['default', 'alt2', 'profile']:
            faces = _CASCADES[cascade_name].detectMultiScale(
                gamma_img, 
                scaleFactor=1.03, 
                minNeighbors=1, 
                minSize=(16, 16)
            )
            if len(faces) > 0:
                return faces, gamma_img

    return [], gray



def load_config():
    """Load configuration from config.json."""
    config_path = os.path.join(os.path.dirname(__file__), 'config.json')
    with open(config_path, 'r') as f:
        return json.load(f)


# Folders to always skip (case-insensitive comparison)
_EXCLUDE_FOLDERS = {
    '__pycache__', '.git', '.venv', 'venv', 'env',
    'captured_photos', 'models', 'haarcascade', 'logs',
    '.agents', '.agent', '_agents', '_agent',
}

_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp'}


def get_person_folders(dataset_path):
    """Get all person folders (directories with images)."""
    person_folders = []

    for item in os.listdir(dataset_path):
        if item.lower() in _EXCLUDE_FOLDERS or item.startswith('.'):
            continue

        item_path = os.path.join(dataset_path, item)
        if not os.path.isdir(item_path):
            continue

        # Check if folder contains image files
        images = [
            f for f in os.listdir(item_path)
            if os.path.splitext(f.lower())[1] in _IMAGE_EXTENSIONS
        ]
        if images:
            person_folders.append((item, item_path))

    return person_folders


def train_faces():
    """
    Train LBPH face recognizer from all person folders.
    Saves trained model and name mappings.
    Uses horizontal flip augmentation to double training data.
    """
    config = load_config()
    dataset_path = os.path.abspath(config['detection'].get('dataset_path', '.'))

    print("=" * 60)
    print("FACE TRAINING MODULE - Late Entry Detection System")
    print("Using OpenCV LBPH Face Recognizer")
    print("=" * 60)
    print(f"\nDataset path: {dataset_path}")

    person_folders = get_person_folders(dataset_path)

    if not person_folders:
        print("\n[ERROR] No person folders found with images!")
        print("Please create folders with person names and add their photos.")
        return None

    print(f"\nFound {len(person_folders)} person(s):\n")

    faces = []
    labels = []
    id_to_name = {}
    name_to_id = {}
    current_id = 0

    for person_name, folder_path in person_folders:
        print(f"  [*] Processing: {person_name}")

        image_files = [
            f for f in os.listdir(folder_path)
            if os.path.splitext(f.lower())[1] in _IMAGE_EXTENSIONS
        ]

        faces_found = 0

        for image_file in image_files:
            image_path = os.path.join(folder_path, image_file)

            try:
                # Load and convert image
                pil_image = Image.open(image_path).convert('L')
                image_array = np.array(pil_image, 'uint8')

                # Detect faces using robust multi-strategy fallback
                detected_faces, processed_img = detect_faces_robust(image_array, is_training=True)

                if len(detected_faces) > 0:
                    for (x, y, w, h) in detected_faces:
                        # Crop from the processed image that succeeded (e.g. rotated/clahe/gamma/raw)
                        face_roi = processed_img[y:y + h, x:x + w]
                        face_resized = cv2.resize(face_roi, (200, 200))
                        
                        # Equalize cropped ROI for LBPH lighting robustness
                        face_equalized = cv2.equalizeHist(face_resized)

                        # Original face
                        faces.append(face_equalized)
                        labels.append(current_id)
                        faces_found += 1

                        # Augmentation: horizontal flip
                        flipped = cv2.flip(face_equalized, 1)
                        faces.append(flipped)
                        labels.append(current_id)
                        faces_found += 1

                    print(f"      [OK] {image_file} - {len(detected_faces)} face(s) detected")
                else:
                    print(f"      [!] {image_file} - No face detected")

            except Exception as e:
                print(f"      [X] {image_file} - Error: {e}")

        if faces_found > 0:
            print(f"      Total samples (with augmentation): {faces_found}\n")
            # Only assign ID if faces were found
            name_to_id[person_name] = current_id
            id_to_name[current_id] = person_name
            current_id += 1
        else:
            print(f"      [X] No valid faces found for {person_name}\n")

    if not faces:
        print("\n[ERROR] No faces could be extracted!")
        return None

    # Create and train LBPH recognizer
    print("[*] Training LBPH face recognizer...")
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))

    # Create models directory
    models_path = os.path.join(dataset_path, 'models')
    os.makedirs(models_path, exist_ok=True)

    # Save trained model
    model_file = os.path.join(models_path, 'face_model.yml')
    recognizer.save(model_file)

    # Save name mappings
    mappings = {
        'name_to_id': name_to_id,
        'id_to_name': {str(k): v for k, v in id_to_name.items()}
    }
    mappings_file = os.path.join(models_path, 'name_mappings.json')
    with open(mappings_file, 'w') as f:
        json.dump(mappings, f, indent=2)

    print(f"\n{'=' * 60}")
    print("[SUCCESS] Training complete!")
    print(f"Trained on {len(faces)} samples ({len(faces) // 2} images + {len(faces) // 2} flipped)")
    print(f"{len(name_to_id)} person(s): {', '.join(name_to_id.keys())}")
    print(f"\nModel saved: {model_file}")
    print(f"Mappings saved: {mappings_file}")
    print("=" * 60)

    return {
        'recognizer': recognizer,
        'name_to_id': name_to_id,
        'id_to_name': id_to_name
    }


def load_trained_model():
    """Load previously trained model and name mappings."""
    config = load_config()
    dataset_path = os.path.abspath(config['detection'].get('dataset_path', '.'))
    models_path = os.path.join(dataset_path, 'models')

    model_file = os.path.join(models_path, 'face_model.yml')
    mappings_file = os.path.join(models_path, 'name_mappings.json')

    if not os.path.exists(model_file) or not os.path.exists(mappings_file):
        return None

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(model_file)

    with open(mappings_file, 'r') as f:
        mappings = json.load(f)

    id_to_name = {int(k): v for k, v in mappings['id_to_name'].items()}

    return {
        'recognizer': recognizer,
        'name_to_id': mappings['name_to_id'],
        'id_to_name': id_to_name
    }


if __name__ == "__main__":
    print("\n[*] Starting Face Training...\n")
    train_faces()