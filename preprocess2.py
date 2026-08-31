import os
import numpy as np
import SimpleITK as sitk
from PIL import Image

# ================= 配置区域 =================
# 你的 100 个新测试数据所在目录
source_dir = "/root/autodl-tmp/new_dataset_brain" 
# 测试切片输出目录
testA_dir = os.path.join(source_dir, "testA")

# 必须与你训练时 G_A 看到的视角一致！
# 如果你的网络习惯看横断面(Axial)，选 'Z'；如果习惯看冠状面/矢状面，选 'Y'
CUT_AXIS = 'Z' 
TARGET_SIZE = 256
# ===========================================

os.makedirs(testA_dir, exist_ok=True)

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
    """自适应极值截断归一化"""
    pmin, pmax = np.percentile(slice_arr, 1), np.percentile(slice_arr, 99)
    slice_arr = np.clip(slice_arr, pmin, pmax)
    if (pmax - pmin) == 0: 
        return slice_arr.astype(np.uint8)
    slice_arr = (slice_arr - pmin) / (pmax - pmin) * 255
    return slice_arr.astype(np.uint8)

def save_slice(slice_data, filename, idx, save_dir, center_h, center_w):
    """保存二维切片为 PNG 图像"""
    slice_norm = normalize(slice_data)
    slice_final = crop_and_pad(slice_norm, center_h, center_w, TARGET_SIZE)
    img_pil = Image.fromarray(slice_final)
    base_name = filename.replace('.nii.gz', '').replace('.nii', '')
    save_name = f"{base_name}_slice{idx:03d}.png"
    img_pil.save(os.path.join(save_dir, save_name))

def get_brain_center(data):
    """基于非零像素寻找三维全局物理解剖中心"""
    valid_z = np.where(np.any(data > 0, axis=(1, 2)))[0]
    valid_y = np.where(np.any(data > 0, axis=(0, 2)))[0]
    valid_x = np.where(np.any(data > 0, axis=(0, 1)))[0]
    
    cz = (valid_z[0] + valid_z[-1]) // 2 if len(valid_z) else data.shape[0] // 2
    cy = (valid_y[0] + valid_y[-1]) // 2 if len(valid_y) else data.shape[1] // 2
    cx = (valid_x[0] + valid_x[-1]) // 2 if len(valid_x) else data.shape[2] // 2
    return cz, cy, cx

def process_test_data():
    # 过滤掉带有 _bet 后缀的掩膜文件，只处理原图
    files = [f for f in os.listdir(source_dir) if (f.endswith(".nii") or f.endswith(".nii.gz")) and "_bet" not in f]

    for filename in files:
        file_path = os.path.join(source_dir, filename)
        
        try:
            itk_img = sitk.ReadImage(file_path)
            
            # 👇 核心修正：强制解剖学空间对齐
            # LPS 代表 Left, Posterior, Superior (左、后、上)
            # 如果跑出来发现图像还是倒着的，请将 'LPS' 改为 'RAS' (Right, Anterior, Superior)
            itk_img = sitk.DICOMOrient(itk_img, 'LPS') 
            
            data = sitk.GetArrayFromImage(itk_img)
            z_dim, y_dim, x_dim = data.shape
        except Exception as e:
            print(f"无法读取文件 {filename}，错误: {e}")
            continue

        cz, cy, cx = get_brain_center(data)

        if CUT_AXIS == 'Z':
            count = 0
            for i in range(z_dim):
                slice_data = data[i, :, :]
                save_slice(slice_data, filename, i, testA_dir, cy, cx)
                count += 1
            print(f"[{filename}] 沿 Z 轴全切完成: 共 {count} 张。")
            
        elif CUT_AXIS == 'Y':
            count = 0
            for i in range(y_dim):
                slice_data = data[:, i, :]
                slice_data = np.flipud(slice_data)
                flipped_cz = z_dim - 1 - cz
                save_idx = (y_dim - 1) - i
                save_slice(slice_data, filename, save_idx, testA_dir, flipped_cz, cx)
                count += 1
            print(f"[{filename}] 沿 Y 轴全切完成: 共 {count} 张。")

if __name__ == "__main__":
    print("🚀 开始处理测试数据集...")
    process_test_data()
    print("✅ 处理完毕！")