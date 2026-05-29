import sys
import os
import time
import json
import cv2
import numpy as np
from PIL import Image

# Import modules from the project
from face_trainer import get_person_folders, load_config, detect_faces_robust
from late_entry_detector import LateEntryDetector

def evaluate_system():
    print("=" * 60)
    print(" LATE ENTRY DETECTION SYSTEM - EVALUATION REPORT")
    print("=" * 60)

    # Initialize the detector
    detector = LateEntryDetector()
    config = load_config()
    dataset_path = os.path.abspath(config['detection'].get('dataset_path', '.'))

    # Metrics dictionary to store our results
    metrics = {
        'reliability_accuracy_pct': 0.0,
        'efficiency_fps': 0.0,
        'automation_config_reload_ms': 0.0,
        'convenience_model_load_ms': 0.0
    }

    # 1. Reliability Test (Accuracy)
    print("\n[1] Running Reliability & Accuracy Test...")
    person_folders = get_person_folders(dataset_path)
    if not person_folders:
        print("  [!] No person folders found in dataset. Cannot test accuracy.")
    else:
        total_predictions = 0
        correct_predictions = 0
        
        for person_name, folder_path in person_folders:
            image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
            for img_file in image_files:
                img_path = os.path.join(folder_path, img_file)
                try:
                    # Read image as grayscale for testing
                    pil_image = Image.open(img_path).convert('L')
                    image_array = np.array(pil_image, 'uint8')
                    
                    # Detect faces using robust multi-strategy fallback (is_training=False for fast evaluation)
                    faces, processed_img = detect_faces_robust(image_array, is_training=False)
                    
                    # We assume 1 face per training image for this test
                    if len(faces) > 0:
                        for (x, y, w, h) in faces:
                            face_roi = processed_img[y:y+h, x:x+w]
                            face_resized = cv2.resize(face_roi, (200, 200))
                            
                            # Equalize cropped ROI specifically for LBPH lighting robustness
                            face_equalized = cv2.equalizeHist(face_resized)
                            
                            if detector.recognizer is not None:
                                label, distance = detector.recognizer.predict(face_equalized)
                                dist_threshold = (1.0 - config['detection']['confidence_threshold']) * 200
                                if dist_threshold == 0: dist_threshold = 80
                                
                                predicted_name = "Unknown"
                                if distance < dist_threshold:
                                    predicted_name = detector.id_to_name.get(label, "Unknown")
                                
                                total_predictions += 1
                                if predicted_name == person_name:
                                    correct_predictions += 1
                except Exception as e:
                    print(f"  [X] Error processing {img_file}: {e}")
        
        if total_predictions > 0:
            accuracy = (correct_predictions / total_predictions) * 100
            metrics['reliability_accuracy_pct'] = accuracy
            print(f"  Total faces evaluated: {total_predictions}")
            print(f"  Correct predictions:   {correct_predictions}")
            print(f"  System Accuracy:       {accuracy:.2f}%")
        else:
            print("  [!] No faces were successfully extracted for evaluation.")


    # 2. Efficiency Test (Performance / FPS)
    print("\n[2] Running Efficiency Test (FPS/Latency)...")
    # Generate a dummy grayscale frame (640x480) for benchmarking face detection & recognition
    dummy_frame = np.random.randint(0, 255, (480, 640), dtype=np.uint8)
    
    # We will test the recognize_face function which processes the full frame
    iterations = 50
    start_time = time.time()
    for _ in range(iterations):
        _ = detector.recognize_face(dummy_frame)
    end_time = time.time()
    
    avg_latency = (end_time - start_time) / iterations
    fps = 1.0 / avg_latency if avg_latency > 0 else 0
    metrics['efficiency_fps'] = fps
    print(f"  Average processing time per frame: {avg_latency*1000:.2f} ms")
    print(f"  Estimated processing speed:        {fps:.2f} FPS")


    # 3. Automation Test (Config Reload / Dynamic Updates)
    print("\n[3] Running Automation Test (Dynamic System Updates)...")
    # Measure how fast the system can reload configuration dynamically
    start_time = time.time()
    detector.reload_config()
    reload_time = (time.time() - start_time) * 1000  # in ms
    metrics['automation_config_reload_ms'] = reload_time
    print(f"  Configuration dynamically reloaded in: {reload_time:.2f} ms")


    # 4. Convenience Test (Model Initialization Time)
    print("\n[4] Running Convenience Test (System initialization)...")
    # Measure time to load the trained model into memory
    start_time = time.time()
    detector.load_faces()
    load_time = (time.time() - start_time) * 1000  # in ms
    metrics['convenience_model_load_ms'] = load_time
    print(f"  Pre-trained models loaded in: {load_time:.2f} ms")


    # Generate output report
    generate_report(metrics)


def draw_ascii_bar_chart(title, data, max_width=50, unit=""):
    print(f"\n  [ GRAPH: {title} ]")
    if not data:
        return
    max_val = max(data.values()) if max(data.values()) > 0 else 1
    
    max_key_len = max(len(str(k)) for k in data.keys())
    
    for key, value in data.items():
        bar_len = int((value / max_val) * max_width)
        bar = '#' * bar_len
        print(f"  {key:<{max_key_len}} | {bar} {value:.2f} {unit}")

def generate_report(metrics):
    print("\n" + "=" * 60)
    print(" FINAL SYSTEM EVALUATION REPORT")
    print("=" * 60)
    
    print(f"  1. RELIABILITY (Accuracy):     {metrics['reliability_accuracy_pct']:.2f} %")
    print(f"  2. EFFICIENCY (Processing):    {metrics['efficiency_fps']:.2f} FPS")
    print(f"  3. AUTOMATION (Config reload): {metrics['automation_config_reload_ms']:.2f} ms")
    print(f"  4. CONVENIENCE (Model load):   {metrics['convenience_model_load_ms']:.2f} ms")
    
    # ASCII Graphs instead of matplotlib
    acc_data = {
        "Correct": metrics['reliability_accuracy_pct'],
        "Incorrect": 100 - metrics['reliability_accuracy_pct']
    }
    draw_ascii_bar_chart("Accuracy Percentage (%)", acc_data, unit="%")
    
    perf_data = {
        "Efficiency (FPS)": metrics['efficiency_fps'],
    }
    draw_ascii_bar_chart("System Performance (FPS)", perf_data, unit="FPS")
    
    time_data = {
        "Config Reload (ms)": metrics['automation_config_reload_ms'],
        "Model Load (ms)": metrics['convenience_model_load_ms']
    }
    draw_ascii_bar_chart("System Latency (Lower = Better)", time_data, unit="ms")
    print("\n" + "=" * 60)

if __name__ == "__main__":
    evaluate_system()
