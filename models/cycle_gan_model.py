import torch
import torchvision
import itertools
import torch.nn as nn
import torch.nn.functional as F

from util.image_pool import ImagePool
from .base_model import BaseModel
from . import networks

def tv_loss(x):
    h_tv = torch.mean(torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]))
    w_tv = torch.mean(torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]))
    return h_tv + w_tv

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-5):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, predict, target):
        predict = predict.contiguous().view(predict.shape[0], -1)
        target = target.contiguous().view(target.shape[0], -1)
        intersection = (predict * target).sum(dim=1)
        union = predict.sum(dim=1) + target.sum(dim=1)
        dice_score = (2. * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice_score.mean()

class CycleGANModel(BaseModel):
    @staticmethod
    def modify_commandline_options(parser, is_train=True):
        parser.set_defaults(no_dropout=True)
        if is_train:
            parser.add_argument("--lambda_A", type=float, default=10.0, help="weight for cycle loss (A -> B -> A)")
            parser.add_argument("--lambda_B", type=float, default=10.0, help="weight for cycle loss (B -> A -> B)")
            parser.add_argument("--lambda_identity", type=float, default=0.5, help="use identity mapping.")
            parser.add_argument("--lambda_AM", type=float, default=1.0, help="weight for anomaly mask loss")
            parser.add_argument("--lambda_3DTV", type=float, default=8.0, help="weight for 3D TV loss")
        return parser
        
    def get_gradient_loss(self, pred, target):
        """计算图像 X 和 Y 方向的梯度差异，保护高频颗粒和锐利边缘"""
        # x 方向梯度 (左右像素差)
        pred_dx = torch.abs(pred[:, :, :, :-1] - pred[:, :, :, 1:])
        target_dx = torch.abs(target[:, :, :, :-1] - target[:, :, :, 1:])
        
        # y 方向梯度 (上下像素差)
        pred_dy = torch.abs(pred[:, :, :-1, :] - pred[:, :, 1:, :])
        target_dy = torch.abs(target[:, :, :-1, :] - target[:, :, 1:, :])
        
        loss_dx = torch.nn.functional.l1_loss(pred_dx, target_dx)
        loss_dy = torch.nn.functional.l1_loss(pred_dy, target_dy)
        
        return loss_dx + loss_dy
        
    def __init__(self, opt):
        BaseModel.__init__(self, opt)
        
        # 1. 定义损失名称 (包含 D_Patch 和 G_Patch)
        self.loss_names = ["D_A", "G_A", "cycle_A", "idt_A", 
                           "D_B", "G_B", "cycle_B", "idt_B", 
                           "AM", "G_anatomy", "D_Mask", "G_Mask", "G_Mask_Area", 
                           "G_Mask_TV", "G_Mask_Bin", "G_force_lesion", 
                           "G_Mask_Exists", "G_Mask_3DTV","G_Mask_Island"]
        
        # 2. 定义可视化名称
        self.visual_names = ["real_A_vis", "gen_mask_vis", "gen_mask_pure", "fake_B_vis", "rec_A_vis", 
                             "real_B_vis", "mask_B", "fake_A_vis", "rec_B_vis"]

        # 3. 定义模型名称 (确保加载和保存时包含 D_Patch)
        if self.isTrain:
            self.model_names = ["G_A", "G_B", "D_A", "D_B", "G_Mask", "D_Mask"]
        else:
            self.model_names = ["G_A", "G_B", "G_Mask"]

        # 4. 初始化所有阶段共用的生成器
        self.netG_A = networks.define_G(opt.input_nc, opt.output_nc, opt.ngf, opt.netG, opt.norm, not opt.no_dropout, opt.init_type, opt.init_gain)
        self.netG_B = networks.define_G(opt.output_nc, opt.input_nc, opt.ngf, opt.netG, opt.norm, not opt.no_dropout, opt.init_type, opt.init_gain)
        
        self.netG_Mask = networks.MaskGenerator(opt.input_nc, output_nc=3).to(self.device)
        networks.init_net(self.netG_Mask, opt.init_type, opt.init_gain)

        # 5. 【关键区块】只在训练阶段初始化的判别器和优化器
        if self.isTrain: 
            # 基础判别器
            self.netD_A = networks.define_D(opt.output_nc, opt.ndf, opt.netD, opt.n_layers_D, opt.norm, opt.init_type, opt.init_gain)
            self.netD_B = networks.define_D(opt.input_nc, opt.ndf, opt.netD, opt.n_layers_D, opt.norm, opt.init_type, opt.init_gain)
            
            # 双头掩膜判别器
            self.netD_Mask = networks.DualHeadMaskDiscriminator(input_nc=2, ndf=opt.ndf).to(self.device)
            networks.init_net(self.netD_Mask, opt.init_type, opt.init_gain)

            self.fake_A_pool = ImagePool(opt.pool_size)  
            self.fake_B_pool = ImagePool(opt.pool_size)  
            
            self.criterionGAN = networks.GANLoss(opt.gan_mode).to(self.device) 
            self.criterionCycle = torch.nn.L1Loss()
            self.criterionIdt = torch.nn.L1Loss()
            
            # 初始化优化器
            self.optimizer_G = torch.optim.Adam(
                itertools.chain(self.netG_A.parameters(), self.netG_B.parameters(), self.netG_Mask.parameters()), 
                lr=opt.lr, betas=(opt.beta1, 0.999))
            
            self.optimizer_D = torch.optim.Adam(
                itertools.chain(self.netD_A.parameters(), self.netD_B.parameters()), 
                lr=opt.lr, betas=(opt.beta1, 0.999)
            )
            
            self.optimizer_D_Mask = torch.optim.Adam(
                self.netD_Mask.parameters(), 
                lr=opt.lr, betas=(opt.beta1, 0.999)
            )
            
            
            # 注册优化器到系统列表
            self.optimizers.append(self.optimizer_G)
            self.optimizers.append(self.optimizer_D)
            self.optimizers.append(self.optimizer_D_Mask)

    def set_input(self, input):
        AtoB = self.opt.direction == "AtoB"
        self.real_A = input["A" if AtoB else "B"].to(self.device)
        self.real_B = input["B" if AtoB else "A"].to(self.device)
        self.image_paths = input["A_paths" if AtoB else "B_paths"]
        
        if self.real_A.shape[1] == 4:
            self.prior_A = self.real_A[:, 3:4, :, :] 
        else:
            self.prior_A = torch.zeros_like(self.real_A)[:, 0:1, :, :]

        # 👇 新增：提取 B 域先验
        if self.real_B.shape[1] == 4:
            self.prior_B = self.real_B[:, 3:4, :, :] 
        else:
            self.prior_B = torch.zeros_like(self.real_B)[:, 0:1, :, :]

        if 'B_mask' in input:
            self.mask_B = input['B_mask'].to(self.device)
            self.mask_B = torch.clamp(self.mask_B, 0.0, 1.0)
        else:
            self.mask_B = torch.zeros_like(self.real_B)[:, 0:1, :, :]

    def forward(self):
        batch_size = self.real_A.size(0)
        z = torch.randn(batch_size, 64, device=self.real_A.device)
        self.gen_mask = self.netG_Mask(self.real_A, z)
        
        if hasattr(self, 'prior_A'):
            eroded_prior = 1.0 - torch.nn.functional.max_pool2d(1.0 - self.prior_A, kernel_size=5, stride=1, padding=2)
            self.gen_mask = self.gen_mask * eroded_prior
        
        # 提取当前用于染黑的单通道掩膜
        mask_input = self.gen_mask[:, 1:2, :, :]
        
        # 👇 U-Net 生成病灶的核心信号
        fake_B_raw = self.netG_A(self.real_A, mask=mask_input)
        
        # 👇 【核心修改 1：保核高斯羽化融合，彻底消灭拼接缝】
        import math
        kernel_size = 7
        sigma = 2.0
        x = torch.arange(kernel_size).float() - kernel_size // 2
        y = torch.arange(kernel_size).float() - kernel_size // 2
        xx, yy = torch.meshgrid(x, y, indexing='ij')
        gaussian_kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
        gaussian_kernel = gaussian_kernel / torch.sum(gaussian_kernel)
        gaussian_kernel = gaussian_kernel.view(1, 1, kernel_size, kernel_size).to(self.device)
        
        pad_size = kernel_size // 2
        mask_padded = torch.nn.functional.pad(mask_input, (pad_size, pad_size, pad_size, pad_size), mode='reflect')
        
        # 高斯模糊后，乘以 1.5 并截断。保证核心绝对是 1.0 (极黑)，边缘平滑下降
        smooth_mask_raw = torch.nn.functional.conv2d(mask_padded, gaussian_kernel)
        smooth_mask = torch.clamp(smooth_mask_raw * 1.5, 0.0, 1.0)
        
        # 物理融合门控：核心区域（1.0）100% 使用 U-Net 的黑洞；边缘平滑过渡。
        fake_B_img = self.real_A[:, :3, :, :] * (1.0 - smooth_mask) + fake_B_raw[:, :3, :, :] * smooth_mask
        fake_B_prior = self.real_A[:, 3:4, :, :]
        self.fake_B = torch.cat([fake_B_img, fake_B_prior], dim=1)
        
        # --- 下面的重建和可视化代码完全保持原样 ---
        out_rec_A = self.netG_B(self.fake_B)
        rec_A_3ch = out_rec_A[:, :3, :, :] + self.fake_B[:, :3, :, :]
        self.rec_A = torch.cat([rec_A_3ch, self.real_A[:, 3:4, :, :]], dim=1)
        
        out_fake_A = self.netG_B(self.real_B)
        fake_A_3ch = out_fake_A[:, :3, :, :] + self.real_B[:, :3, :, :]
        self.fake_A = torch.cat([fake_A_3ch, self.real_B[:, 3:4, :, :]], dim=1) 
                
        self.rec_B = self.netG_A(self.fake_A, mask=self.mask_B)

        self.real_A_vis = self.real_A[:, 1:2, :, :].repeat(1, 3, 1, 1)
        self.fake_B_vis = self.fake_B[:, 1:2, :, :].repeat(1, 3, 1, 1)
        self.rec_A_vis = self.rec_A[:, 1:2, :, :].repeat(1, 3, 1, 1)
        self.real_B_vis = self.real_B[:, 1:2, :, :].repeat(1, 3, 1, 1)
        self.fake_A_vis = self.fake_A[:, 1:2, :, :].repeat(1, 3, 1, 1)
        self.rec_B_vis = self.rec_B[:, 1:2, :, :].repeat(1, 3, 1, 1)
        
        # 可视化直接挂钩原生掩膜
        pure_mask = self.gen_mask[:, 1:2, :, :].detach()
        self.gen_mask_pure = pure_mask.repeat(1, 3, 1, 1) * 2.0 - 1.0
        
        pink_prior = torch.zeros_like(self.real_A_vis)
        if hasattr(self, 'prior_A'):
            pink_prior[:, 0:1, :, :] = self.prior_A * 1.0  
            pink_prior[:, 2:3, :, :] = self.prior_A * 0.8  
            
        yellow_mask = torch.zeros_like(self.real_A_vis)
        yellow_mask[:, 0:1, :, :] = pure_mask * 1.0  
        yellow_mask[:, 1:2, :, :] = pure_mask * 1.0  
        
        combined_vis = torch.clamp(pink_prior + yellow_mask, 0.0, 1.0)
        self.gen_mask_vis = combined_vis * 2.0 - 1.0

    def masked_gan_loss(self, pred, target_is_real, mask):
        mask_down = F.interpolate(mask, size=pred.shape[2:], mode='nearest')
        target = torch.ones_like(pred) if target_is_real else torch.zeros_like(pred)
        return torch.sum(((pred - target) ** 2) * mask_down) / (torch.sum(mask_down) + 1e-8)

    def backward_D_basic(self, netD, real, fake):
        pred_real = netD(real)
        loss_D_real = self.criterionGAN(pred_real, True)
        pred_fake = netD(fake.detach())
        loss_D_fake = self.criterionGAN(pred_fake, False)
        loss_D = (loss_D_real + loss_D_fake) * 0.5
        loss_D.backward()
        return loss_D

    def backward_D_A(self):
        pred_real = self.netD_A(self.real_B)
        self.loss_D_A_real = self.masked_gan_loss(pred_real, True, self.mask_B)
        
        mask_mid_detach = self.gen_mask.detach()[:, 1:2, :, :]
        pred_fake = self.netD_A(self.fake_B.detach())
        self.loss_D_A_fake = self.masked_gan_loss(pred_fake, False, mask_mid_detach)
        
        self.loss_D_A = (self.loss_D_A_real + self.loss_D_A_fake) * 0.5
        self.loss_D_A.backward()

    def backward_D_B(self):
        fake_A = self.fake_A_pool.query(self.fake_A)
        self.loss_D_B = self.backward_D_basic(self.netD_B, self.real_A, fake_A)
        
    def get_D_Mask_input(self, prior, mask):
        return torch.cat([prior, mask], dim=1)

    def backward_D_Mask(self):
        real_pair = self.get_D_Mask_input(self.prior_B, self.mask_B)
        _, spatial_real, global_real = self.netD_Mask(real_pair)
        
        loss_D_real = self.criterionGAN(spatial_real, True) + self.criterionGAN(global_real, True)

        mask_mid_detach = self.gen_mask.detach()[:, 1:2, :, :]
        fake_pair = self.get_D_Mask_input(self.prior_A, mask_mid_detach)
        _, spatial_fake, global_fake = self.netD_Mask(fake_pair)
        
        loss_D_fake = self.criterionGAN(spatial_fake, False) + self.criterionGAN(global_fake, False)

        self.loss_D_Mask = (loss_D_real + loss_D_fake) * 0.5
        self.loss_D_Mask.backward()
        
    def get_tv_loss(self, img):
        tv_h = torch.mean(torch.abs(img[:, :, 1:, :] - img[:, :, :-1, :]))
        tv_w = torch.mean(torch.abs(img[:, :, :, 1:] - img[:, :, :, :-1]))
        return tv_h + tv_w

        
    def backward_G(self):
        if not hasattr(self, 'global_step'):
            self.global_step = 0
        self.global_step += 1
    
        lambda_A = self.opt.lambda_A
        lambda_B = self.opt.lambda_B
        lambda_AM = self.opt.lambda_AM
    
        self.loss_idt_A = torch.tensor(0.0, device=self.real_A_vis.device)
        self.loss_idt_B = torch.tensor(0.0, device=self.real_A_vis.device)
    
        mask_mid = self.gen_mask[:, 1:2, :, :]
        valid_mask_mid = mask_mid * self.prior_A if hasattr(self, 'prior_A') else mask_mid
    
        protect_mask_A = (self.real_A_vis < 0.2).float().detach()
        self.loss_G_anatomy = (
            F.l1_loss(self.fake_B_vis * protect_mask_A, self.real_A_vis * protect_mask_A) +
            F.l1_loss(self.fake_A_vis * protect_mask_A, self.real_B_vis * protect_mask_A)
        ) * 10.0
    
        self.loss_G_A = self.masked_gan_loss(self.netD_A(self.fake_B), True, mask_mid)
        self.loss_G_B = self.criterionGAN(self.netD_B(self.fake_A), True)
    
        self.loss_cycle_A = self.criterionCycle(self.rec_A_vis, self.real_A_vis) * lambda_A
        self.loss_cycle_B = self.criterionCycle(self.rec_B_vis, self.real_B_vis) * lambda_B
        self.loss_cycle_A += self.criterionCycle(
            self.rec_A_vis * mask_mid.detach(),
            self.real_A_vis * mask_mid.detach()
        ) * lambda_A
    
        self.loss_cycle_A_grad = self.get_gradient_loss(self.rec_A_vis, self.real_A_vis) * lambda_A * 20.0
        self.loss_cycle_B_grad = self.get_gradient_loss(self.rec_B_vis, self.real_B_vis) * lambda_B * 20.0
    
        self.loss_AM = torch.mean(
            torch.abs(self.fake_B_vis - self.real_A_vis) * (1.0 - mask_mid)
        ) * lambda_AM * 20.0
    
        fake_pair = self.get_D_Mask_input(self.prior_A, mask_mid)
        fake_features, spatial_fake, global_fake = self.netD_Mask(fake_pair)
    
        loss_spatial = self.criterionGAN(spatial_fake, True) * 0.6
        loss_global = self.criterionGAN(global_fake, True) * 1.0
        self.loss_G_Mask_GAN = loss_spatial + loss_global
    
        real_pair = self.get_D_Mask_input(self.prior_B, self.mask_B)
        with torch.no_grad():
            real_features, _, _ = self.netD_Mask(real_pair)
    
        loss_G_Mask_FM = 0.0
        for feat_fake, feat_real in zip(fake_features, real_features):
            loss_G_Mask_FM += F.l1_loss(feat_fake, feat_real.detach())
    
        self.loss_G_Mask_FM = loss_G_Mask_FM * 2.0
        self.loss_G_Mask = (self.loss_G_Mask_GAN + self.loss_G_Mask_FM) * 5.0
    
        # Use raw mask area, not sqrt(mask). This matches the offline mask statistics.
        slice_mean = torch.mean(valid_mask_mid, dim=(1, 2, 3))
        slice_prior_mean = (
            torch.mean(self.prior_A, dim=(1, 2, 3))
            if hasattr(self, 'prior_A')
            else torch.ones_like(slice_mean)
        )
        is_brain_slice = (slice_prior_mean > 1e-4).float()
    
        # Rescue mask collapse. Stronger temporarily because current mask is all black.
        self.loss_G_Mask_Rescue = torch.mean(
            F.relu(0.0008 - slice_mean) * is_brain_slice
        ) * 5000.0
    
        self.loss_G_Mask_Area = torch.mean(
            F.relu(slice_mean - 0.004)
        ) * 5000.0
    
        # Temporarily disable shape-cleaning losses until mask area recovers.
        self.loss_G_Mask_Bin = torch.tensor(0.0, device=self.device)
        self.loss_G_Mask_TV = torch.tensor(0.0, device=self.device)
        self.loss_G_Mask_Island = torch.tensor(0.0, device=self.device)
    
        self.loss_G_Spatial = torch.tensor(0.0, device=self.device)
        self.loss_G_Mask_Exists = torch.tensor(0.0, device=self.device)
        self.loss_G_Spatial_Spread = torch.tensor(0.0, device=self.device)
        self.loss_G_Spatial_Center = torch.tensor(0.0, device=self.device)
    
        fake_B_01 = (self.fake_B_vis + 1.0) * 0.5
        real_A_01 = (self.real_A_vis + 1.0) * 0.5
        real_B_01 = (self.real_B_vis + 1.0) * 0.5
    
        brain_mask_A = (real_A_01 > 0.05).float().detach()
        brain_mask_B = (real_B_01 > 0.05).float().detach()
    
        fake_lesion_intensity = torch.sum(fake_B_01 * valid_mask_mid.detach()) / (
            torch.sum(valid_mask_mid.detach()) + 1e-8
        )
        base_intensity = torch.sum(real_A_01 * brain_mask_A) / (torch.sum(brain_mask_A) + 1e-8)
        base_intensity_safe = torch.clamp(base_intensity, min=0.05)
        fake_contrast_ratio = fake_lesion_intensity / base_intensity_safe
    
        real_lesion_intensity = torch.sum(real_B_01 * self.mask_B) / (torch.sum(self.mask_B) + 1e-8)
        real_base_intensity = torch.sum(real_B_01 * brain_mask_B) / (torch.sum(brain_mask_B) + 1e-8)
        real_base_intensity_safe = torch.clamp(real_base_intensity, min=0.05)
        real_contrast_ratio = real_lesion_intensity / real_base_intensity_safe
    
        fake_ratio_clipped = torch.clamp(fake_contrast_ratio, 0.0, 20.0)
        real_ratio_clipped = torch.clamp(real_contrast_ratio, 0.0, 20.0).detach()
        self.loss_G_force_lesion = F.smooth_l1_loss(fake_ratio_clipped, real_ratio_clipped) * 50.0
    
        real_A_grad_x = torch.abs(real_A_01[:, :, :, :-1] - real_A_01[:, :, :, 1:])
        real_A_grad_y = torch.abs(real_A_01[:, :, :-1, :] - real_A_01[:, :, 1:, :])
        mask_grad_x = torch.abs(valid_mask_mid[:, :, :, :-1] - valid_mask_mid[:, :, :, 1:])
        mask_grad_y = torch.abs(valid_mask_mid[:, :, :-1, :] - valid_mask_mid[:, :, 1:, :])
    
        loss_infiltration = torch.mean(mask_grad_x * torch.exp(-real_A_grad_x * 5.0)) + \
                            torch.mean(mask_grad_y * torch.exp(-real_A_grad_y * 5.0))
        self.loss_G_scatter = loss_infiltration * 40.0
    
        mask_z_prev = self.gen_mask[:, 0:1, :, :]
        mask_z_next = self.gen_mask[:, 2:3, :, :]
        self.loss_G_Mask_3DTV = (
            torch.mean(torch.abs(valid_mask_mid - mask_z_prev)) +
            torch.mean(torch.abs(mask_z_next - valid_mask_mid))
        ) * 1.5
    
        self.loss_tv_recA = self.get_tv_loss(self.rec_A_vis) * 1.0
        self.loss_G_lesion_TV = self.get_tv_loss(self.fake_B_vis * valid_mask_mid.detach()) * 5.0
    
        self.loss_G = (
            self.loss_G_A + self.loss_G_B +
            self.loss_cycle_A + self.loss_cycle_B +
            self.loss_cycle_A_grad + self.loss_cycle_B_grad +
            self.loss_idt_A + self.loss_idt_B +
            self.loss_AM + self.loss_G_anatomy +
            self.loss_G_Mask + self.loss_G_Mask_Area +
            self.loss_G_Mask_Exists + self.loss_G_Mask_Rescue +
            self.loss_G_Mask_TV + self.loss_G_Mask_Bin +
            self.loss_tv_recA +
            self.loss_G_Spatial + self.loss_G_force_lesion +
            self.loss_G_Spatial_Spread + self.loss_G_Mask_3DTV +
            self.loss_G_Spatial_Center + self.loss_G_lesion_TV +
            self.loss_G_scatter + self.loss_G_Mask_Island
        )
    
        try:
            print(
                f"\n[Global-D-Mask] "
                f"Area: {torch.mean(valid_mask_mid).item():.6f} | "
                f"Rescue: {self.loss_G_Mask_Rescue.item():.4f} | "
                f"AreaLoss: {self.loss_G_Mask_Area.item():.4f} | "
                f"Scatter: {self.loss_G_scatter.item():.4f} | "
                f"Contrast_Ratio (Fake/Real): "
                f"{torch.mean(fake_contrast_ratio).item():.3f}/"
                f"{torch.mean(real_contrast_ratio).item():.3f}"
            )
        except Exception:
            pass
    
        self.loss_G.backward()
        
    def get_compactness_loss(self, mask):
        batch_size, _, h, w = mask.size()
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, h, device=mask.device),
            torch.linspace(-1, 1, w, device=mask.device),
            indexing='ij'
        )
        mask_sum = torch.sum(mask, dim=(2, 3), keepdim=True) + 1e-6
        centroid_y = torch.sum(mask * grid_y, dim=(2, 3), keepdim=True) / mask_sum
        centroid_x = torch.sum(mask * grid_x, dim=(2, 3), keepdim=True) / mask_sum
        
        dist_sq = (grid_y - centroid_y)**2 + (grid_x - centroid_x)**2
        compactness = torch.sum(mask * dist_sq) / mask_sum
        return compactness
        
    def optimize_parameters(self):
        self.forward()
        
        # G 阶段：冻结所有 D
        self.set_requires_grad([self.netD_A, self.netD_B, self.netD_Mask], False)
        self.optimizer_G.zero_grad()
        self.backward_G()
        torch.nn.utils.clip_grad_norm_(self.netG_Mask.parameters(), max_norm=1.0)
        self.optimizer_G.step()
        
        # D 阶段：解冻所有 D
        self.set_requires_grad([self.netD_A, self.netD_B, self.netD_Mask], True)
        
        # 基础循环判别器更新 (每步)
        self.optimizer_D.zero_grad()
        self.backward_D_A()
        self.backward_D_B()
        self.optimizer_D.step()
        
        # 步数追踪器
        if not hasattr(self, 'mask_iter_count'):
            self.mask_iter_count = 0
        self.mask_iter_count += 1
        
        # 👇【修改】：D_Mask 恢复每步更新，死死盯住大局形态和位置
        self.optimizer_D_Mask.zero_grad()
        self.backward_D_Mask()
        self.optimizer_D_Mask.step()
        

