"""
Modified Test script for Medical Image Translation with Metrics Evaluation (Dice, HD95, ASD).
"""

import os
from pathlib import Path
from options.test_options import TestOptions
from data import create_dataset
from models import create_model
from util.visualizer import save_images
from util import html
import torch
import numpy as np

try:
    from medpy import metric
    MEDPY_AVAILABLE = True
except ImportError:
    print("Warning: medpy is not installed. Metrics will not be calculated. (pip install medpy)")
    MEDPY_AVAILABLE = False

try:
    import wandb
except ImportError:
    print('Warning: wandb package cannot be found.')


def evaluate_lesion_metrics(pred_mask_tensor, gt_mask_tensor):
    """计算医学分割三大金标准：Dice, HD95, ASD"""
    pred = pred_mask_tensor.detach().cpu().numpy() if torch.is_tensor(pred_mask_tensor) else pred_mask_tensor
    gt = gt_mask_tensor.detach().cpu().numpy() if torch.is_tensor(gt_mask_tensor) else gt_mask_tensor

    # 取第 0 通道，避免 3 通道重复计算带来的影响
    if pred.ndim == 4:
        pred = pred[:, 0, :, :]
    if gt.ndim == 4:
        gt = gt[:, 0, :, :]

    # 模型里的可视化数据经过了 * 2.0 - 1.0 的处理，所以 0.0 才是真正的 0.5 分界线
    pred = (pred > 0.0).astype(bool)
    gt = (gt > 0.0).astype(bool)

    if pred.sum() == 0 and gt.sum() == 0:
        return 1.0, 0.0, 0.0
    elif pred.sum() == 0 or gt.sum() == 0:
        return 0.0, np.nan, np.nan 

    dice = metric.binary.dc(pred, gt)
    try:
        hd95 = metric.binary.hd95(pred, gt)
        asd = metric.binary.asd(pred, gt)
    except:
        hd95, asd = np.nan, np.nan

    return dice, hd95, asd


if __name__ == "__main__":
    opt = TestOptions().parse()  
    opt.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    opt.num_threads = 0  
    opt.batch_size = 1  
    opt.serial_batches = True  
    opt.no_flip = True  
    
    dataset = create_dataset(opt)  
    model = create_model(opt)
    print("🚨🚨🚨 此时此刻的 opt.epoch 实际值为:", opt.epoch)
    model.setup(opt)  

    web_dir = Path(opt.results_dir) / opt.name / f"{opt.phase}_{opt.epoch}"  
    if opt.load_iter > 0:  
        web_dir = Path(f"{web_dir}_iter{opt.load_iter}")
    print(f"creating web directory {web_dir}")
    webpage = html.HTML(web_dir, f"Experiment = {opt.name}, Phase = {opt.phase}, Epoch = {opt.epoch}")
    
    if opt.eval:
        model.eval()

    # 用于累加测试集的所有指标
    total_dice, total_hd95, total_asd = [], [], []

    for i, data in enumerate(dataset):
        if i >= opt.num_test:  
            break
        
        model.set_input(data)  
        model.test()  
        
        visuals = model.get_current_visuals()  
        img_path = model.get_image_paths()  
        
        if i % 5 == 0:  
            print(f"processing ({i:04d})-th image... {img_path}")
        
        save_images(webpage, visuals, img_path, aspect_ratio=opt.aspect_ratio, width=opt.display_winsize)

        # --- 核心修改：计算医学指标 ---
        if MEDPY_AVAILABLE:
            # 严格对应模型中设定的 visual_names
            if 'gen_mask_pure' in visuals and 'mask_B' in visuals:
                pred_mask = visuals['gen_mask_pure']
                gt_mask = visuals['mask_B']  
                
                dice, hd95, asd = evaluate_lesion_metrics(pred_mask, gt_mask)
                
                total_dice.append(dice)
                if not np.isnan(hd95):
                    total_hd95.append(hd95)
                    total_asd.append(asd)
                
                print(f"  --> Image {i:04d} Metrics | Dice: {dice:.4f}, HD95: {hd95:.4f}")
            else:
                print(f"Warning: 'gen_mask_pure' or 'mask_B' not found in visuals for image {i:04d}")

    webpage.save()  
    
    # 测试结束，打印平均指标
    if MEDPY_AVAILABLE and len(total_dice) > 0:
        print("\n" + "="*40)
        print("🎉 Final Test Set Metrics 🎉")
        print(f"Mean Dice : {np.mean(total_dice):.4f} ± {np.std(total_dice):.4f}")
        print(f"Mean HD95 : {np.mean(total_hd95):.4f} ± {np.std(total_hd95):.4f}")
        print(f"Mean ASD  : {np.mean(total_asd):.4f} ± {np.std(total_asd):.4f}")
        print("="*40 + "\n")