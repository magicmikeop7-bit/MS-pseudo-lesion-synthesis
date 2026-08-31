import SimpleITK as sitk
import numpy as np
from pathlib import Path

pred_dir = Path("/root/autodl-tmp/nnUNet_predict/p1_output")
gt_dir = Path("/root/autodl-tmp/nnUNet_raw/Dataset002_MSAugmented/labelsTr")

pred_files = sorted(list(pred_dir.glob("patient1_*.nii.gz")))

if len(pred_files) == 0:
    print("❌ 错误：未找到预测结果文件。")
    exit()

dices = []
print("📊 --- Patient1 (SimpleITK) 评测结果 ---")

for pred_path in pred_files:
    gt_path = gt_dir / pred_path.name
    if not gt_path.exists():
        continue
        
    # SimpleITK 自动识别实际文件格式，不受后缀名骗过
    pred_img = sitk.GetArrayFromImage(sitk.ReadImage(str(pred_path)))
    gt_img = sitk.GetArrayFromImage(sitk.ReadImage(str(gt_path)))
    
    pred_mask = (pred_img > 0).astype(np.uint8)
    gt_mask = (gt_img > 0).astype(np.uint8)
    
    intersection = np.sum(pred_mask * gt_mask)
    union = np.sum(pred_mask) + np.sum(gt_mask)
    
    dice = (2.0 * intersection) / union if union > 0 else 1.0
    dices.append(dice)
    print(f"病例: {pred_path.name} | Dice: {dice:.4f}")

print("="*40)
print(f"🎉 Patient1 平均 Dice: {np.mean(dices):.4f}")
print("="*40)
