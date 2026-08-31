import os
import numpy as np
import SimpleITK as sitk
from PIL import Image
from scipy.ndimage import binary_closing, binary_fill_holes

# ================= 配置区域 =================
base_path = "/root/pytorch-CycleGAN-and-pix2pix-master"
source_dir = os.path.join(base_path, "raw_nii") 
dataset_root = os.path.join(base_path, "datasets/ms_lesion")

# 影子白名单：精准对齐你现有的全切原图
trainA_dir = os.path.join(dataset_root, "trainA")
trainB_dir = os.path.join(dataset_root, "trainB")

# 输出先验目录
trainA_prior_dir = os.path.join(dataset_root, "trainA_prior")
trainB_prior_dir = os.path.join(dataset_root, "trainB_prior")

TARGET_SIZE = 256
os.makedirs(trainA_prior_dir, exist_ok=True)
os.makedirs(trainB_prior_dir, exist_ok=True)
# ===========================================

def crop_and_pad(slice_2d, center_h, center_w, target_size=256):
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
    valid_z = np.where(np.any(data > 0, axis=(1, 2)))[0]
    valid_y = np.where(np.any(data > 0, axis=(0, 2)))[0]
    valid_x = np.where(np.any(data > 0, axis=(0, 1)))[0]
    cz = (valid_z[0] + valid_z[-1]) // 2 if len(valid_z) else data.shape[0] // 2
    cy = (valid_y[0] + valid_y[-1]) // 2 if len(valid_y) else data.shape[1] // 2
    cx = (valid_x[0] + valid_x[-1]) // 2 if len(valid_x) else data.shape[2] // 2
    return cz, cy, cx

def segment_white_matter(img_data):
    """
    基于脑组织灰度分布的自适应白质提取算法
    """
    # 1. 消除背景微弱噪声，提取脑实质区域
    brain_mask = img_data > (np.mean(img_data) * 0.5)
    brain_mask = binary_fill_holes(binary_closing(brain_mask, structure=np.ones((3,3,3))))
    
    brain_pixels = img_data[brain_mask]
    if len(brain_pixels) == 0:
        return np.zeros_like(img_data, dtype=np.uint8)
        
    # 2. 在 T1 / MPRAGE 序列中，白质信号强度处于中高灰度段
    # 提取 65% 到 97% 分位数之间的体素作为白质先验
    lower_bound = np.percentile(brain_pixels, 65)
    upper_bound = np.percentile(brain_pixels, 97)
    
    wm_mask = (img_data >= lower_bound) & (img_data <= upper_bound) & brain_mask
    return wm_mask.astype(np.uint8)

def main():
    # 建立白名单检索
    valid_A_targets = set([f for f in os.listdir(trainA_dir) if f.endswith('.png')])
    valid_B_targets = set([f for f in os.listdir(trainB_dir) if f.endswith('.png')])
    
    all_files = [f for f in os.listdir(source_dir) if f.endswith(".nii") or f.endswith(".nii.gz")]
    
    for filename in all_files:
        base_name = filename.replace('.nii.gz', '').replace('.nii', '')
        file_path = os.path.join(source_dir, filename)
        
        is_A_domain = "OASIS" in filename
        is_B_domain = "training" in filename
        
        if not is_A_domain and not is_B_domain:
            continue
            
        try:
            # 纯 Python 自动提取脑白质掩膜
            orig_img = sitk.ReadImage(file_path)
            orig_data = sitk.GetArrayFromImage(orig_img)
            cz, cy, cx = get_brain_center(orig_data)
            
            wm_mask_3d = segment_white_matter(orig_data)
        except Exception as e:
            print(f"❌ 读取/处理 NIfTI 失败 {filename}: {e}")
            continue

        count = 0
        z_dim, y_dim, x_dim = wm_mask_3d.shape
        
        # --- A 域处理逻辑：沿 Y 轴切片 + 倒序翻转 ---
        if is_A_domain:
            for i in range(y_dim):
                save_idx = (y_dim - 1) - i
                save_name = f"{base_name}_slice{save_idx:03d}.png"
                
                if save_name in valid_A_targets:
                    p_slice = wm_mask_3d[:, i, :]
                    p_slice = np.flipud(p_slice) * 255  # 匹配 trainA 的空间翻转
                    
                    flipped_cz = z_dim - 1 - cz
                    p_final = crop_and_pad(p_slice, flipped_cz, cx, TARGET_SIZE)
                    
                    Image.fromarray(p_final).save(os.path.join(trainA_prior_dir, save_name))
                    count += 1
            print(f"✅ [A域] {base_name} 完成，对齐并导出 {count} 张白质切片。")
            
        # --- B 域处理逻辑：沿 Z 轴直接切片 ---
        elif is_B_domain:
            for i in range(z_dim):
                save_name = f"{base_name}_slice{i:03d}.png"
                
                if save_name in valid_B_targets:
                    p_slice = wm_mask_3d[i, :, :] * 255  # 无翻转，直接切轴状面
                    p_final = crop_and_pad(p_slice, cy, cx, TARGET_SIZE)
                    
                    Image.fromarray(p_final).save(os.path.join(trainB_prior_dir, save_name))
                    count += 1
            print(f"✅ [B域] {base_name} 完成，对齐并导出 {count} 张白质切片。")

if __name__ == "__main__":
    main()