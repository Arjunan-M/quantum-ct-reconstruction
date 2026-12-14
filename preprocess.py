import sys
# Force line flushing so Windows prints out text immediately
print("====================================", flush=True)
print("🏁 STEP 1: INITIAL PASS COMPLETED NATIVELY", flush=True)
print("====================================", flush=True)

import os
print(f"Active Script Location: {os.path.dirname(os.path.abspath(__file__))}", flush=True)

import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import radon, resize

# ==========================================
# PATH & CONFIGURATION SETUP
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, "CT-Scan")  
OUTPUT_SINO_DIR = os.path.join(BASE_DIR, "processed_sinograms")      
OUTPUT_IMG_DIR = os.path.join(BASE_DIR, "processed_ground_truth")    

TARGET_SIZE = 50                              
START_ANGLE = 0
END_ANGLE = 180
NUM_PROJECTIONS = 25                          

os.makedirs(OUTPUT_SINO_DIR, exist_ok=True)
os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)

theta = np.linspace(START_ANGLE, END_ANGLE, NUM_PROJECTIONS, endpoint=False)

print(f"Crawling targeting directory: {INPUT_DIR}", flush=True)

if not os.path.exists(INPUT_DIR):
    print(f"Error: Cannot locate directory '{INPUT_DIR}'", flush=True)
    exit()

processed_count = 0
found_files_count = 0

for root, dirs, files in os.walk(INPUT_DIR):
    for filename in files:
        if filename.lower().endswith('.png'):
            found_files_count += 1
            img_path = os.path.join(root, filename)
            
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            
            img_resized = resize(img, (TARGET_SIZE, TARGET_SIZE), anti_aliasing=True)
            img_min, img_max = np.min(img_resized), np.max(img_resized)
            if img_max - img_min == 0:
                continue  
                
            img_normalized = (img_resized - img_min) / (img_max - img_min + 1e-8)
            sinogram = radon(img_normalized, theta=theta)

            parent_folder = os.path.basename(root)
            name_without_ext = os.path.splitext(filename)[0] # Extract slice name clean string
            unique_id = f"{parent_folder}_{name_without_ext}"

            np.save(os.path.join(OUTPUT_IMG_DIR, f"{unique_id}_gt.npy"), img_normalized)
            np.save(os.path.join(OUTPUT_SINO_DIR, f"{unique_id}_sino.npy"), sinogram)

            if processed_count == 0:
                print(f"📊 Mapped first slice asset matrix successfully: {unique_id}", flush=True)
            
            processed_count += 1

print("\n====================================")
print(f"🔎 Total PNG slices located: {found_files_count}", flush=True)
print(f"✅ Matrices compiled and saved: {processed_count}", flush=True)
print("====================================", flush=True)
