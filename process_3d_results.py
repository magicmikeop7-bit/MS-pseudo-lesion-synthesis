import os
import glob
import cv2
import numpy as np
import nibabel as nib
from collections import defaultdict

# ---------------- 配置路径 ----------------
INPUT_DIR = './results/ms_lesion_v23_base/train_15/images'
OUTPUT_DIR = './analysis_output_latest/'
DIFF_THRESHOLD = 15  
# ------------------------------------------

def save_nifti(volume, path):
    affine = np.eye(4)
    nifti_img = nib.Nifti1Image(volume.astype(np.float32), affine)
    nib.save(nifti_img, path)
    print(f"✅ 已保存: {path}")

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    real_paths = sorted(glob.glob(os.path.join(INPUT_DIR, '*_real_A_vis.png')))
    
    if not real_paths:
        print("❌ 未在 INPUT_DIR 找到 _real_A_vis.png 图像，请检查路径。")
        return

    # 按病人前缀分组
    patient_vols = defaultdict(list)
    for p in real_paths:
        prefix = os.path.basename(p).split('_slice')[0]
        patient_vols[prefix].append(p)

    print(f"🔍 发现 {len(patient_vols)} 个患者数据，开始 3D 拼接...\n")

    for patient_id, paths in patient_vols.items():
        vol_real = []
        vol_fake = []
        vol_mask = []
        
        paths = sorted(paths)
        
        for p_A in paths:
            p_fake_B = p_A.replace('_real_A_vis.png', '_fake_B_vis.png')
            
            if not os.path.exists(p_fake_B): 
                continue

            img_A = cv2.imread(p_A, cv2.IMREAD_GRAYSCALE)
            img_fake_B = cv2.imread(p_fake_B, cv2.IMREAD_GRAYSCALE)

            # 提取生成的病灶掩膜
            diff_pred = cv2.absdiff(img_fake_B, img_A)
            mask_pred = (diff_pred > DIFF_THRESHOLD).astype(np.uint8)

            vol_real.append(img_A)
            vol_fake.append(img_fake_B)
            vol_mask.append(mask_pred)
            
        if not vol_real: 
            continue

        np_real = np.array(vol_real)
        np_fake = np.array(vol_fake)
        np_mask = np.array(vol_mask)

        # 保存 3D 结果
        save_nifti(np_real, os.path.join(OUTPUT_DIR, f'{patient_id}_3D_Real_A.nii.gz'))
        save_nifti(np_fake, os.path.join(OUTPUT_DIR, f'{patient_id}_3D_Fake_B.nii.gz'))
        save_nifti(np_mask, os.path.join(OUTPUT_DIR, f'{patient_id}_3D_Fake_Mask.nii.gz'))

    print("\n🎉 全部 3D 拼接完成！")

if __name__ == "__main__":
    main()