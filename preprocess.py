import os
import numpy as np
import SimpleITK as sitk
from PIL import Image

# ================= 配置区域 =================
source_dir = "./raw_nii" 
mask_dir = "/root/pytorch-CycleGAN-and-pix2pix-master/raw_nii/mask"
dataset_root = "./datasets/ms_lesion"

trainA_dir = os.path.join(dataset_root, "trainA")
trainB_dir = os.path.join(dataset_root, "trainB")
trainB_mask_dir = os.path.join(dataset_root, "trainB_mask")

# 移除了 HALF_RANGE，现在采用全切模式
TARGET_SIZE = 256
# ===========================================

os.makedirs(trainA_dir, exist_ok=True)
os.makedirs(trainB_dir, exist_ok=True)
os.makedirs(trainB_mask_dir, exist_ok=True)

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

def normalize(slice_arr):
    pmin, pmax = np.percentile(slice_arr, 1), np.percentile(slice_arr, 99)
    slice_arr = np.clip(slice_arr, pmin, pmax)
    if (pmax - pmin) == 0: 
        return slice_arr.astype(np.uint8)
    slice_arr = (slice_arr - pmin) / (pmax - pmin) * 255
    return slice_arr.astype(np.uint8)

def save_slice(slice_data, filename, idx, save_dir, center_h, center_w):
    slice_norm = normalize(slice_data)
    slice_final = crop_and_pad(slice_norm, center_h, center_w, TARGET_SIZE)
    img_pil = Image.fromarray(slice_final)
    base_name = filename.replace('.nii.gz', '').replace('.nii', '')
    save_name = f"{base_name}_slice{idx:03d}.png"
    img_pil.save(os.path.join(save_dir, save_name))

def get_brain_center(data):
    """基于非零像素寻找三维全局物理中心"""
    valid_z = np.where(np.any(data > 0, axis=(1, 2)))[0]
    valid_y = np.where(np.any(data > 0, axis=(0, 2)))[0]
    valid_x = np.where(np.any(data > 0, axis=(0, 1)))[0]
    
    cz = (valid_z[0] + valid_z[-1]) // 2 if len(valid_z) else data.shape[0] // 2
    cy = (valid_y[0] + valid_y[-1]) // 2 if len(valid_y) else data.shape[1] // 2
    cx = (valid_x[0] + valid_x[-1]) // 2 if len(valid_x) else data.shape[2] // 2
    return cz, cy, cx

def process_all():
    files = [f for f in os.listdir(source_dir) if f.endswith(".nii") or f.endswith(".nii.gz")]

    for filename in files:
        file_path = os.path.join(source_dir, filename)
        
        try:
            itk_img = sitk.ReadImage(file_path)
            data = sitk.GetArrayFromImage(itk_img)
            z_dim, y_dim, x_dim = data.shape
        except Exception:
            print(f"无法读取文件: {filename}")
            continue

        cz, cy, cx = get_brain_center(data)

        # --- B组 (Training) -> 沿 Z 轴 ---
        if "training" in filename:
            mask_filename = filename.replace("_mprage_pp", "_mask1")
            mask_path = os.path.join(mask_dir, mask_filename)
            
            mask_data = None
            if os.path.exists(mask_path):
                try:
                    mask_img = sitk.ReadImage(mask_path)
                    mask_data = sitk.GetArrayFromImage(mask_img)
                except Exception:
                    pass

            # ================= 核心修改：全切 Z 轴 =================
            start_idx = 0
            end_idx = z_dim
            # ======================================================
            
            count = 0
            for i in range(start_idx, end_idx):
                slice_data = data[i, :, :]
                save_slice(slice_data, filename, i, trainB_dir, cy, cx)
                
                if mask_data is not None:
                    m_slice = mask_data[i, :, :]
                    m_slice = (m_slice > 0).astype(np.uint8) * 255
                    m_final = crop_and_pad(m_slice, cy, cx, TARGET_SIZE)
                    
                    base_name = filename.replace('.nii.gz', '').replace('.nii', '')
                    m_save_name = f"{base_name}_slice{i:03d}.png"
                    Image.fromarray(m_final).save(os.path.join(trainB_mask_dir, m_save_name))
                count += 1
            print(f"[{filename}] TrainB 全切完成: 共 {count} 张。")

        # --- A组 (OASIS) -> 沿 Y 轴切 + 倒序 ---
        else:
            # ================= 核心修改：全切 Y 轴 =================
            start_idx = 0
            end_idx = y_dim
            # ======================================================
            
            count = 0
            for i in range(start_idx, end_idx):
                slice_data = data[:, i, :]
                slice_data = np.flipud(slice_data)
                
                flipped_cz = z_dim - 1 - cz
                
                # 保持原有的倒序命名规则，确保与之后 prior 提取一一对应
                save_idx = (end_idx - 1) - (i - start_idx) + start_idx
                save_slice(slice_data, filename, save_idx, trainA_dir, flipped_cz, cx)
                count += 1
            print(f"[{filename}] TrainA 全切完成: 共 {count} 张。")

if __name__ == "__main__":
    process_all()