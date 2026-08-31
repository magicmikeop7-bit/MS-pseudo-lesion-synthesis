import torch
import torchvision
import itertools
import torch.nn as nn
import torch.nn.functional as F

from util.image_pool import ImagePool
from .base_model import BaseModel
from . import networks

class CycleGANVanillaModel(BaseModel):
    @staticmethod
    def modify_commandline_options(parser, is_train=True):
        parser.set_defaults(no_dropout=True)
        if is_train:
            parser.add_argument("--lambda_A", type=float, default=10.0, help="weight for cycle loss (A -> B -> A)")
            parser.add_argument("--lambda_B", type=float, default=10.0, help="weight for cycle loss (B -> A -> B)")
            parser.add_argument("--lambda_identity", type=float, default=0.5, help="use identity mapping.")
        return parser
        
    def __init__(self, opt):
        BaseModel.__init__(self, opt)
        
        # 1. 精简损失名称，加入 Rescue, Bin(加强版) 和 Peak 强制激活
        self.loss_names = ["D_A", "G_A", "cycle_A", "D_B", "G_B", "cycle_B", 
                           "G_Mask_Area", "G_Mask_Rescue", "G_Mask_Bin", "G_Mask_Peak"]
        
        # 2. 精简可视化名称
        self.visual_names = ["real_A_vis", "gen_mask_vis", "fake_B_vis", "rec_A_vis", 
                             "real_B_vis", "fake_A_vis", "rec_B_vis"]

        # 3. 移除 D_Mask，仅保留基础网络
        if self.isTrain:
            self.model_names = ["G_A", "G_B", "D_A", "D_B", "G_Mask"]
        else:
            self.model_names = ["G_A", "G_B", "G_Mask"]

        # 4. 初始化所有阶段共用的生成器
        self.netG_A = networks.define_G(opt.input_nc, opt.output_nc, opt.ngf, opt.netG, opt.norm, not opt.no_dropout, opt.init_type, opt.init_gain)
        self.netG_B = networks.define_G(opt.output_nc, opt.input_nc, opt.ngf, opt.netG, opt.norm, not opt.no_dropout, opt.init_type, opt.init_gain)
        
        self.netG_Mask = networks.MaskGenerator(opt.input_nc, output_nc=3).to(self.device)
        networks.init_net(self.netG_Mask, opt.init_type, opt.init_gain)

        # 5. 仅初始化基础判别器和优化器
        if self.isTrain: 
            self.netD_A = networks.define_D(opt.output_nc, opt.ndf, opt.netD, opt.n_layers_D, opt.norm, opt.init_type, opt.init_gain)
            self.netD_B = networks.define_D(opt.input_nc, opt.ndf, opt.netD, opt.n_layers_D, opt.norm, opt.init_type, opt.init_gain)
            
            self.fake_A_pool = ImagePool(opt.pool_size)  
            self.fake_B_pool = ImagePool(opt.pool_size)  
            
            self.criterionGAN = networks.GANLoss(opt.gan_mode).to(self.device) 
            self.criterionCycle = torch.nn.L1Loss()
            
            self.optimizer_G = torch.optim.Adam(
                itertools.chain(self.netG_A.parameters(), self.netG_B.parameters(), self.netG_Mask.parameters()), 
                lr=opt.lr, betas=(opt.beta1, 0.999))
            
            self.optimizer_D = torch.optim.Adam(
                itertools.chain(self.netD_A.parameters(), self.netD_B.parameters()), 
                lr=opt.lr, betas=(opt.beta1, 0.999)
            )
            
            self.optimizers.append(self.optimizer_G)
            self.optimizers.append(self.optimizer_D)

    def set_input(self, input):
        AtoB = self.opt.direction == "AtoB"
        self.real_A = input["A" if AtoB else "B"].to(self.device)
        self.real_B = input["B" if AtoB else "A"].to(self.device)
        self.image_paths = input["A_paths" if AtoB else "B_paths"]
        
        # 保留掩膜读取，用于 D_A 的掩膜损失计算
        if 'B_mask' in input:
            self.mask_B = input['B_mask'].to(self.device)
            self.mask_B = torch.clamp(self.mask_B, 0.0, 1.0)
        else:
            self.mask_B = torch.zeros_like(self.real_B)[:, 0:1, :, :]

    def forward(self):
        batch_size = self.real_A.size(0)
        z = torch.randn(batch_size, 64, device=self.real_A.device)
        self.gen_mask = self.netG_Mask(self.real_A, z)
        
        # 提取掩膜 (取消所有物理先验腐蚀)
        mask_input = self.gen_mask[:, 1:2, :, :]
        
        fake_B_raw = self.netG_A(self.real_A, mask=mask_input)
        
        # 取消高斯羽化，直接生硬拼贴 (这是 baseline 的典型特征)
        self.fake_B = self.real_A * (1.0 - mask_input) + fake_B_raw * mask_input
        
        # 基础 CycleGAN 重建
        out_rec_A = self.netG_B(self.fake_B)
        rec_A_3ch = out_rec_A[:, :3, :, :] + self.fake_B[:, :3, :, :] 
        self.rec_A = torch.cat([rec_A_3ch, out_rec_A[:, 3:, :, :]], dim=1)
        
        out_fake_A = self.netG_B(self.real_B) 
        fake_A_3ch = out_fake_A[:, :3, :, :] + self.real_B[:, :3, :, :] 
        self.fake_A = torch.cat([fake_A_3ch, out_fake_A[:, 3:, :, :]], dim=1)  
        
        self.rec_B = self.netG_A(self.fake_A, mask=self.mask_B)

        self.real_A_vis = self.real_A[:, 1:2, :, :].repeat(1, 3, 1, 1)
        self.fake_B_vis = self.fake_B[:, 1:2, :, :].repeat(1, 3, 1, 1)
        self.rec_A_vis = self.rec_A[:, 1:2, :, :].repeat(1, 3, 1, 1)
        self.real_B_vis = self.real_B[:, 1:2, :, :].repeat(1, 3, 1, 1)
        self.fake_A_vis = self.fake_A[:, 1:2, :, :].repeat(1, 3, 1, 1)
        self.rec_B_vis = self.rec_B[:, 1:2, :, :].repeat(1, 3, 1, 1)
        self.gen_mask_vis = mask_input.repeat(1, 3, 1, 1) * 2.0 - 1.0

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

    def backward_G(self):
        lambda_A = self.opt.lambda_A
        lambda_B = self.opt.lambda_B
        mask_mid = self.gen_mask[:, 1:2, :, :]

        # 基础对抗与循环一致性损失
        self.loss_G_A = self.masked_gan_loss(self.netD_A(self.fake_B), True, mask_mid) 
        self.loss_G_B = self.criterionGAN(self.netD_B(self.fake_A), True) 
        self.loss_cycle_A = self.criterionCycle(self.rec_A_vis, self.real_A_vis) * lambda_A
        self.loss_cycle_B = self.criterionCycle(self.rec_B_vis, self.real_B_vis) * lambda_B

        # 计算当前的掩膜均值面积
        slice_mean = torch.mean(mask_mid)

        # 1. 面积低保救砖机制 (低于 0.002 重罚)
        self.loss_G_Mask_Rescue = torch.nn.functional.relu(0.002 - slice_mean) * 20000.0
        
        # 2. 面积上限约束 (高于 0.00765 重罚)
        self.loss_G_Mask_Area = torch.nn.functional.relu(slice_mean - 0.00765) * 5000.0
        
        # 3. 百倍加强二值化 (强迫消除灰色迷雾)
        self.loss_G_Mask_Bin = torch.mean(mask_mid * (1.0 - mask_mid)) * 10000.0

        # 4. 峰值强制激活 (全图必须至少有一个点逼近 1.0 的纯白)
        self.loss_G_Mask_Peak = torch.nn.functional.relu(0.8 - torch.max(mask_mid)) * 1000.0

        # 总损失
        self.loss_G = (
            self.loss_G_A + 
            self.loss_G_B + 
            self.loss_cycle_A + 
            self.loss_cycle_B + 
            self.loss_G_Mask_Rescue + 
            self.loss_G_Mask_Area + 
            self.loss_G_Mask_Bin +
            self.loss_G_Mask_Peak
        )
        self.loss_G.backward()

    def optimize_parameters(self):
        self.forward()
        
        # G 阶段：冻结基础 D
        self.set_requires_grad([self.netD_A, self.netD_B], False)
        self.optimizer_G.zero_grad()
        self.backward_G()
        self.optimizer_G.step()
        
        # D 阶段：解冻基础 D
        self.set_requires_grad([self.netD_A, self.netD_B], True)
        self.optimizer_D.zero_grad()
        self.backward_D_A()
        self.backward_D_B()
        self.optimizer_D.step()