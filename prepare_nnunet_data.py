import os
import shutil
import glob

# 路径配置
images_src = "/root/autodl-tmp/new_dataset_brain"
masks_src = "/root/autodl-tmp/MS_100_patient_masks/abWMH_Masks"
images_dst = "/root/autodl-tmp/nnUNet_raw/Dataset001_MSBaseline/imagesTr"
labels_dst = "/root/autodl-tmp/nnUNet_raw/Dataset001_MSBaseline/labelsTr"

# 确保目标文件夹存在
os.makedirs(images_dst, exist_ok=True)
os.makedirs(labels_dst, exist_ok=True)

# 查找所有脑部图像
image_files = glob.glob(os.path.join(images_src, "*_T1WI_brain.nii.gz"))
image_files = [f for f in image_files if "_bet" not in f] # 过滤可能的 bet 掩膜

count = 0
for img_path in image_files:
    basename = os.path.basename(img_path)
    # 提取编号，如 "001"
    patient_id = basename.split('_')[0] 
    
    # 构建源掩膜路径
    mask_path = os.path.join(masks_src, patient_id, f"{patient_id}_abWMH_Mask.nii.gz")
    
    # nnUNet 强制命名规范
    target_img_name = f"patient{patient_id}_0000.nii.gz"
    target_lbl_name = f"patient{patient_id}.nii.gz"
    
    if os.path.exists(mask_path):
        # 复制并重命名图像
        shutil.copy(img_path, os.path.join(images_dst, target_img_name))
        # 复制并重命名掩膜
        shutil.copy(mask_path, os.path.join(labels_dst, target_lbl_name))
        count += 1
        print(f"[{patient_id}] 数据已就绪 -> {target_img_name} & {target_lbl_name}")
    else:
        print(f"⚠️ 未找到 {patient_id} 的掩膜文件，跳过该病例。路径: {mask_path}")

print("="*40)
print(f"🎉 成功转移并重命名 {count} 个病例！")
print("="*40)
