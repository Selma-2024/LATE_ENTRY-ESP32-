import cv2
import os
import numpy as np
from PIL import Image

cascade_dir = cv2.data.haarcascades
cascades = {
    'default': cv2.CascadeClassifier(os.path.join(cascade_dir, 'haarcascade_frontalface_default.xml')),
    'alt2': cv2.CascadeClassifier(os.path.join(cascade_dir, 'haarcascade_frontalface_alt2.xml')),
    'alt': cv2.CascadeClassifier(os.path.join(cascade_dir, 'haarcascade_frontalface_alt.xml')),
    'profile': cv2.CascadeClassifier(os.path.join(cascade_dir, 'haarcascade_profileface.xml'))
}

missed_files = [
    'britty/Screenshot 2026-05-29 111916.png',
    'britty/Screenshot 2026-05-29 111955.png',
    'joel/Screenshot 2026-05-29 115525.png',
    'kesiya/Screenshot 2026-05-29 110456 (2).png',
    'selma/Screenshot 2026-05-29 104102.png',
    'selma/Screenshot 2026-05-29 104209.png',
    'selma/Screenshot 2026-05-29 104916.png',
    'selma/Screenshot 2026-05-29 105032.png'
]

def rotate_image(image, angle):
    image_center = tuple(np.array(image.shape[1::-1]) / 2)
    rot_mat = cv2.getRotationMatrix2D(image_center, angle, 1.0)
    result = cv2.warpAffine(image, rot_mat, image.shape[1::-1], flags=cv2.INTER_LINEAR)
    return result

for path in missed_files:
    if not os.path.exists(path):
        print(f"File not found: {path}")
        continue
    
    pil_image = Image.open(path).convert('L')
    gray = np.array(pil_image, 'uint8')
    
    found = False
    # Try rotation
    for angle in [-15, -10, -5, 5, 10, 15]:
        rotated = rotate_image(gray, angle)
        for cascade_name in ['alt2', 'default', 'profile']:
            faces = cascades[cascade_name].detectMultiScale(rotated, scaleFactor=1.05, minNeighbors=3, minSize=(24, 24))
            if len(faces) > 0:
                print(f"  [FOUND] {path} at angle {angle} with {cascade_name}")
                found = True
                break
        if found:
            break
            
    if not found:
        # Try extremely lenient parameters
        for cascade_name in ['alt2', 'default', 'profile']:
            faces = cascades[cascade_name].detectMultiScale(gray, scaleFactor=1.03, minNeighbors=2, minSize=(20, 20))
            if len(faces) > 0:
                print(f"  [FOUND] {path} with lenient params (neighbors=2, scale=1.03) with {cascade_name}")
                found = True
                break
                
    if not found:
        print(f"  [STILL MISS] {path}")
