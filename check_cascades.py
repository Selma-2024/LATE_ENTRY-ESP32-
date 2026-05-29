import cv2
import os

cascade_dir = cv2.data.haarcascades
print("Cascade directory:", cascade_dir)
files = os.listdir(cascade_dir)
for f in sorted(files):
    if 'face' in f.lower():
        print("  -", f)
