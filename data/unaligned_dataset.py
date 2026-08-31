import os.path
import re  # 新增引用
import torch  # 新增引用
from data.base_dataset import BaseDataset, get_transform, get_params
from data.image_folder import make_dataset
from PIL import Image
import random
import torchvision.transforms as transforms

class UnalignedDataset(BaseDataset):
    # __init__ 保持你原来的代码不变
    def __init__(self, opt):
        BaseDataset.__init__(self, opt)
        self.dir_A = os.path.join(opt.dataroot, opt.phase + 'A')
        self.dir_B = os.path.join(opt.dataroot, opt.phase + 'B')
        self.dir_B_mask = os.path.join(opt.dataroot, opt.phase + 'B_mask')
        self.A_paths = sorted(make_dataset(self.dir_A, opt.max_dataset_size))
        self.B_paths = sorted(make_dataset(self.dir_B, opt.max_dataset_size))
        self.A_size = len(self.A_paths)
        self.B_size = len(self.B_paths)
        btoA = self.opt.direction == 'BtoA'
        input_nc = self.opt.output_nc if btoA else self.opt.input_nc
        output_nc = self.opt.input_nc if btoA else self.opt.output_nc
        self.transform_A = get_transform(self.opt, grayscale=(input_nc == 1))
        self.transform_B = get_transform(self.opt, grayscale=(output_nc == 1))

    def __getitem__(self, index):
        A_path = self.A_paths[index % self.A_size]  
        if self.opt.serial_batches:   
            index_B = index % self.B_size
        else:   
            index_B = random.randint(0, self.B_size - 1)
        B_path = self.B_paths[index_B]

        A_img = Image.open(A_path).convert('RGB')
        B_img = Image.open(B_path).convert('RGB')
        
        B_mask_path = os.path.join(self.dir_B_mask, os.path.basename(B_path))
        
        if os.path.exists(B_mask_path):
            B_mask_img = Image.open(B_mask_path).convert('L')
        else:
            B_mask_img = Image.new('L', B_img.size, 0)
        
        A = self.transform_A(A_img)

        transform_params = get_params(self.opt, B_img.size)
        is_gray_B = (self.opt.output_nc == 1)
        B_transform = get_transform(self.opt, params=transform_params, grayscale=is_gray_B)
        mask_transform = get_transform(self.opt, params=transform_params, method=Image.NEAREST, convert=False)

        B = B_transform(B_img)
        B_mask = mask_transform(B_mask_img)
        B_mask = transforms.ToTensor()(B_mask)
        B_mask = (B_mask > 0.5).float()

        # ==========================================
        # 新增：提取 Z 轴序号，生成坐标通道并拼接
        # 注意：max_slices 需要修改为你的数据集中最大的切片数
        # ==========================================
        def get_z_channel(img_path, h, w, max_slices=200.0): 
            # 精准匹配 "slice" 后面的数字，避开前面的 patient ID (如 training01)
            match = re.search(r'slice(\d+)', os.path.basename(img_path))
            z_idx = float(match.group(1)) if match else 0.0
            
            # 以最大切片数 200 进行归一化到 [-1, 1]
            z_norm = (z_idx / max_slices) * 2.0 - 1.0
            return torch.full((1, h, w), z_norm)

        _, h_A, w_A = A.shape
        z_channel_A = get_z_channel(A_path, h_A, w_A)
        A = torch.cat([A, z_channel_A], dim=0) # 3通道变为4通道

        _, h_B, w_B = B.shape
        z_channel_B = get_z_channel(B_path, h_B, w_B)
        B = torch.cat([B, z_channel_B], dim=0) # 3通道变为4通道

        return {'A': A, 'B': B, 'A_paths': A_path, 'B_paths': B_path, 'B_mask': B_mask}

    def __len__(self):
        return max(self.A_size, self.B_size)