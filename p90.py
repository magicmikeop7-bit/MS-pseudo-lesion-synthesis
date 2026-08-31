import os
import glob
import cv2
import numpy as np

def analyze_real_masks(mask_dir):
    # 替换为你真实掩膜的目录
    mask_files = glob.glob(os.path.join(mask_dir, '*.png')) 
    if not mask_files:
        print("未找到掩膜文件。")
        return
        
    areas = []
    
    for f in mask_files:
        img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        
        # 二值化统计
        binary = (img > 127).astype(np.uint8) * 255
        total_pixels = img.shape[0] * img.shape[1]
        mask_pixels = np.sum(binary > 0)
        area_ratio = mask_pixels / total_pixels
        
        # 只统计包含病灶的有效切片
        if area_ratio > 0.0001: 
            areas.append(area_ratio)
            
    if not areas:
        return
        
    areas = np.array(areas)
    print(f"--- 真实掩膜统计 ({len(areas)} 张有效切片) ---")
    print(f"P10 (下限): {np.percentile(areas, 10):.5f}")
    print(f"P90 (上限): {np.percentile(areas, 90):.5f}")

analyze_real_masks('./datasets/ms_lesion/trainB_mask') # ← 修改这里的路径