import nibabel as nib
import numpy as np
from pathlib import Path

# 定义预测输出和真值路径
pred_dir = Path("/root/autodl-tmp/nnUNet_predict/p1_output")
gt_dir = Path("/root/autodl-tmp/nnUNet_raw/Dataset002_MSAugmented/labelsTr")

pred_files = sorted(list(pred_dir.glob("patient1_*.nii.gz")))

if len(pred_files) == 0:
    print("❌ 错误：在 p1_output 目录中没有找到 patient1 的预测结果文件，请检查预测是否成功。")
    exit()

dices = []
print("📊 --- Patient1 逐时期 Dice 评测结果 ---")

for pred_path in pred_files:
    file_name = pred_path.name
    gt_path = gt_dir / file_name
    
    if not gt_path.exists():
        print(f"Warning: 找不到对应的真值文件 {gt_path.name}，跳过。")
        continue
        
    # 读取数据
    pred_img = nib.load(str(pred_path)).get_fdata()
    gt_img = nib.load(str(gt_path)).get_fdata()
    
    # 转换为二值化 Mask
    pred_mask = (pred_img > 0).astype(np.uint8)
    gt_mask = (gt_img > 0).astype(np.uint8)
    
    # 计算 Dice
    intersection = np.sum(pred_mask * gt_mask)
    union = np.sum(pred_mask) + np.sum(gt_mask)
    
    if union == 0:
        dice = 1.0
    else:
        dice = (2.0 * intersection) / union
        
    dices.append(dice)
    print(f"病例: {file_name} | Dice: {dice:.4f}")

print("="*40)
print(f"🎉 Patient1 最终外部盲测平均 Dice: {np.mean(dices):.4f}")
print("="*40)
