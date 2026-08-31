import os
import numpy as np
import SimpleITK as sitk
from PIL import Image

# ================= 配置区域 =================
source_dir = "/root/pytorch-CycleGAN-and-pix2pix-master/raw_nii/mask" 
output_dir = "./datasets/ms_lesion/trainB_mask"

TARGET_SIZE = 256  # 强制输出尺寸，与原图保持完全一致
os.makedirs(output_dir, exist_ok=True)
# ===========================================

def crop_and_pad(slice_2d, center_h, center_w, target_size=256):
    """以真实解剖中心进行裁剪或补零，强制输出 target_size 尺寸"""
    h, w = slice_2d.shape
    half_t = target_size // 2
    top, bottom = center_h - half_t, center_h + half_t
    left, right = center_w - half_t, center_w + half_t
    
    output = np.zeros((target_size, target_size), dtype=slice_2d.dtype)
    src_top, src_bottom = max(0, top), min(h, bottom)
    src_left, src_right = max(0, left), min(w, right)
    
    dst_top, dst_bottom = max(0, -top), target_size - max(0, bottom - h)
    dst_left, dst_right = max(0, -left), target_size - max(0, right - w)
    
    if src_top < src_bottom and src_left < src_right:
        output[dst_top:dst_bottom, dst_left:dst_right] = slice_2d[src_top:src_bottom, src_left:src_right]
    return output

def get_brain_center(data):
    """基于非零像素寻找三维全局物理中心"""
    valid_z = np.where(np.any(data > 0, axis=(1, 2)))[0]
    valid_y = np.where(np.any(data > 0, axis=(0, 2)))[0]
    valid_x = np.where(np.any(data > 0, axis=(0, 1)))[0]
    cz = (valid_z[0] + valid_z[-1]) // 2 if len(valid_z) else data.shape[0] // 2
    cy = (valid_y[0] + valid_y[-1]) // 2 if len(valid_y) else data.shape[1] // 2
    cx = (valid_x[0] + valid_x[-1]) // 2 if len(valid_x) else data.shape[2] // 2
    return cz, cy, cx

def process_masks():
    files = [f for f in os.listdir(source_dir) if "nii" in f]
    
    for filename in files:
        file_path = os.path.join(source_dir, filename)
        
        try:
            itk_img = sitk.ReadImage(file_path)
            data = sitk.GetArrayFromImage(itk_img)
        except Exception as e:
            continue

        d, h, w = data.shape
        
        # 提取物理中心，保证和原图提取脚本的中心点绝对一致
        cz, cy, cx = get_brain_center(data)

        basename = filename.replace('.nii.gz', '').replace('.nii', '')
        if "_mask1" in basename:
            basename = basename.replace("_mask1", "_mprage_pp")
            
        # ================= 核心修改：全切 Z 轴 =================
        count = 0
        for i in range(d):  # 直接从 0 遍历到 d，全切
            slice_data = data[i, :, :]
            slice_data = (slice_data > 0).astype(np.uint8) * 255
            
            # 加入 crop_and_pad，确保输出为 256x256
            slice_final = crop_and_pad(slice_data, cy, cx, TARGET_SIZE)
            
            img_pil = Image.fromarray(slice_final, mode='L')
            save_name = f"{basename}_slice{i:03d}.png"
            img_pil.save(os.path.join(output_dir, save_name))
            count += 1
            
        print(f"[{basename}] Mask 全切完成: 共 {count} 张。")

if __name__ == "__main__":
    process_masks()