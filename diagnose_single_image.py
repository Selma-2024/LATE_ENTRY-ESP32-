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

target_path = 'selma/Screenshot 2026-05-29 105032.png'
if not os.path.exists(target_path):
    print("File not found")
    exit()

pil_image = Image.open(target_path).convert('L')
gray = np.array(pil_image, 'uint8')
print("Image dimensions:", gray.shape)

# Let's try adjusting brightness, contrast, blurring, gamma, scaleFactor, minNeighbors, minSize
# We will do a grid search to see if any parameter combination detects a face.

def check_detection(img, name):
    for cname, cascade in cascades.items():
        for scale in [1.02, 1.05, 1.1]:
            for neighbors in [1, 2, 3, 4]:
                for min_sz in [(16, 16), (24, 24), (30, 30)]:
                    faces = cascade.detectMultiScale(img, scaleFactor=scale, minNeighbors=neighbors, minSize=min_sz)
                    if len(faces) > 0:
                        print(f"  [SUCCESS] {name} using {cname} (scale={scale}, neighbors={neighbors}, minSize={min_sz}): {len(faces)} faces")
                        return True
    return False

print("Trying raw grayscale:")
if not check_detection(gray, "raw"):
    print("Trying CLAHE:")
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    check_detection(clahe.apply(gray), "CLAHE")
    
    print("Trying CLAHE with higher clip limit:")
    clahe_high = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    check_detection(clahe_high.apply(gray), "CLAHE_high")

    print("Trying Equalized:")
    check_detection(cv2.equalizeHist(gray), "equalized")
    
    print("Trying Bilateral Filter + CLAHE:")
    bilateral = cv2.bilateralFilter(gray, 9, 75, 75)
    check_detection(clahe.apply(bilateral), "bilateral_clahe")
    
    print("Trying Gamma correction (0.5 - dark, 2.0 - bright):")
    for gamma in [0.5, 0.7, 1.5, 2.0]:
        invGamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        gamma_img = cv2.LUT(gray, table)
        if check_detection(gamma_img, f"gamma_{gamma}"):
            break
            
    print("Trying rotation on raw grayscale:")
    # Rotate slightly
    for angle in [-20, -15, -10, -5, 5, 10, 15, 20]:
        image_center = tuple(np.array(gray.shape[1::-1]) / 2)
        rot_mat = cv2.getRotationMatrix2D(image_center, angle, 1.0)
        rotated = cv2.warpAffine(gray, rot_mat, gray.shape[1::-1], flags=cv2.INTER_LINEAR)
        if check_detection(rotated, f"rotated_{angle}"):
            break
