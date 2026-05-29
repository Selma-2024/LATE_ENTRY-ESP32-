import cv2
import os
import numpy as np
from PIL import Image

# Available cascades
cascade_dir = cv2.data.haarcascades
cascades = {
    'default': cv2.CascadeClassifier(os.path.join(cascade_dir, 'haarcascade_frontalface_default.xml')),
    'alt': cv2.CascadeClassifier(os.path.join(cascade_dir, 'haarcascade_frontalface_alt.xml')),
    'alt2': cv2.CascadeClassifier(os.path.join(cascade_dir, 'haarcascade_frontalface_alt2.xml')),
    'profile': cv2.CascadeClassifier(os.path.join(cascade_dir, 'haarcascade_profileface.xml'))
}

def try_detect(image_path):
    print(f"\nTesting image: {os.path.basename(image_path)}")
    pil_image = Image.open(image_path).convert('L')
    gray = np.array(pil_image, 'uint8')
    
    # 1. Original method: global equalization + default cascade (scale=1.05, neighbors=6, minSize=50)
    eq_gray = cv2.equalizeHist(gray)
    faces_orig = cascades['default'].detectMultiScale(eq_gray, scaleFactor=1.05, minNeighbors=6, minSize=(50, 50))
    print(f"  - Original method: {len(faces_orig)} face(s)")
    
    # 2. Try default cascade without global equalization
    faces_gray_default = cascades['default'].detectMultiScale(gray, scaleFactor=1.05, minNeighbors=4, minSize=(30, 30))
    print(f"  - Default cascade (raw gray, neighbors=4, minSize=30): {len(faces_gray_default)} face(s)")
    
    # 3. Try alt2 cascade on raw gray
    faces_alt2 = cascades['alt2'].detectMultiScale(gray, scaleFactor=1.05, minNeighbors=4, minSize=(30, 30))
    print(f"  - Alt2 cascade (raw gray, neighbors=4, minSize=30): {len(faces_alt2)} face(s)")
    
    # 4. Try alt cascade on raw gray
    faces_alt = cascades['alt'].detectMultiScale(gray, scaleFactor=1.05, minNeighbors=4, minSize=(30, 30))
    print(f"  - Alt cascade (raw gray, neighbors=4, minSize=30): {len(faces_alt)} face(s)")

    # 5. Try CLAHE adaptive equalization + alt2
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_gray = clahe.apply(gray)
    faces_clahe_alt2 = cascades['alt2'].detectMultiScale(clahe_gray, scaleFactor=1.05, minNeighbors=4, minSize=(30, 30))
    print(f"  - CLAHE + Alt2 (neighbors=4, minSize=30): {len(faces_clahe_alt2)} face(s)")

    # 6. Try profile cascade on raw gray
    faces_profile = cascades['profile'].detectMultiScale(gray, scaleFactor=1.05, minNeighbors=4, minSize=(30, 30))
    print(f"  - Profile cascade (raw gray, neighbors=4, minSize=30): {len(faces_profile)} face(s)")

# Let's search for a few images that failed in the user's log
folders = ['selma', 'kesiya']
count = 0
for folder in folders:
    if os.path.exists(folder):
        for f in os.listdir(folder):
            if f.endswith('.png') or f.endswith('.jpg'):
                image_path = os.path.join(folder, f)
                try_detect(image_path)
                count += 1
                if count >= 5:
                    break
    if count >= 5:
        break
