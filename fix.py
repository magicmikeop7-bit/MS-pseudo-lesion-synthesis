import os
import numpy as np
from PIL import Image

trainB_dir = "./datasets/ms_lesion/trainB"
trainB_mask_dir = "./datasets/ms_lesion/trainB_mask"

def fix_mask_spillover():
    mask_files = [f for f in os.listdir(trainB_mask_dir) if f.endswith(".png")]
    print(f"开始扫描并修复 {len(mask_files)} 个掩膜...")
    
    fixed_count = 0
    for f in mask_files:
        img_path = os.path.join(trainB_dir, f)
        mask_path = os.path.join(trainB_mask_dir, f)
        
        if not os.path.exists(img_path):
            continue
            
        img = np.array(Image.open(img_path))
        mask = np.array(Image.open(mask_path))
        
        # 找出 原图为0(黑边/空气) 且 掩膜>0(有病灶) 的错误像素
        out_of_bounds = (mask > 0) & (img == 0)
        
        if np.any(out_of_bounds):
            # 将这些错误像素强行置为0
            mask[img == 0] = 0
            Image.fromarray(mask).save(mask_path)
            fixed_count += 1
            
    print(f"修复完成！共修正了 {fixed_count} 个越界掩膜。")
    print("现在可以安全开始 CycleGAN 训练了。")

if __name__ == "__main__":
    fix_mask_spillover()