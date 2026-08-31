import os.path
from data.base_dataset import BaseDataset, get_transform, get_params
from data.image_folder import make_dataset
from PIL import Image
import random
import torch
import torchvision.transforms as transforms

class Mri25dDataset(BaseDataset):
    def __init__(self, opt):
        BaseDataset.__init__(self, opt)
        self.dir_A = os.path.join(opt.dataroot, opt.phase + 'A')
        self.dir_B = os.path.join(opt.dataroot, opt.phase + 'B')
        self.dir_B_mask = os.path.join(opt.dataroot, opt.phase + 'B_mask')
        self.dir_A_prior = os.path.join(opt.dataroot, opt.phase + 'A_prior')
        # 🚨 修复 1：新增 B_prior 路径注册
        self.dir_B_prior = os.path.join(opt.dataroot, opt.phase + 'B_prior')

        raw_A_paths = sorted(make_dataset(self.dir_A, opt.max_dataset_size))
        raw_B_paths = sorted(make_dataset(self.dir_B, opt.max_dataset_size))
        
        self.A_paths = [p for p in raw_A_paths if '.ipynb_checkpoints' not in p]
        self.B_paths = [p for p in raw_B_paths if '.ipynb_checkpoints' not in p]

        self.A_size = len(self.A_paths)
        self.B_size = len(self.B_paths)
        
    def get_neighbor_paths(self, current_path, dir_path):
        filename = os.path.basename(current_path)
        try:
            if "_slice" in filename:
                prefix, suffix = filename.rsplit("_slice", 1) 
                slice_str, ext = suffix.split(".", 1)
                slice_idx = int(slice_str)
                prev_name = f"{prefix}_slice{slice_idx-1:03d}.{ext}"
                next_name = f"{prefix}_slice{slice_idx+1:03d}.{ext}"
                prev_path = os.path.join(dir_path, prev_name)
                next_path = os.path.join(dir_path, next_name)
            else:
                return current_path, current_path
        except Exception as e:
            print(f"Warning: Filename parse error {filename}: {e}")
            return current_path, current_path
        return prev_path, next_path

    def load_25d_image(self, path, dir_path):
        prev_path, next_path = self.get_neighbor_paths(path, dir_path)
        curr_img = Image.open(path).convert('L')
        if os.path.exists(prev_path):
            prev_img = Image.open(prev_path).convert('L')
        else:
            prev_img = curr_img
        if os.path.exists(next_path):
            next_img = Image.open(next_path).convert('L')
        else:
            next_img = curr_img
        img_25d = Image.merge("RGB", [prev_img, curr_img, next_img])
        return img_25d

    def __getitem__(self, index):
        # --- A域 ---
        A_path = self.A_paths[index % self.A_size]
        A_img_25d = self.load_25d_image(A_path, self.dir_A)
        transform_params_A = get_params(self.opt, A_img_25d.size)
        A_transform = get_transform(self.opt, params=transform_params_A, grayscale=False)
        A_tensor = A_transform(A_img_25d)

        A_prior_path = os.path.join(self.dir_A_prior, os.path.basename(A_path))
        if os.path.exists(A_prior_path):
            A_prior = Image.open(A_prior_path).convert('L')
            A_mask_transform = get_transform(self.opt, params=transform_params_A, method=Image.NEAREST, convert=False)
            A_prior = A_mask_transform(A_prior)
            A_prior = transforms.ToTensor()(A_prior)
            A_prior = (A_prior > 0.5).float() 
        else:
            A_prior = torch.zeros(1, A_tensor.size(1), A_tensor.size(2))

        A_tensor = torch.cat([A_tensor, A_prior], dim=0)

        # --- B域 ---
        if self.opt.serial_batches:
            index_B = index % self.B_size
        else:
            index_B = random.randint(0, self.B_size - 1)
        B_path = self.B_paths[index_B]
        B_img_25d = self.load_25d_image(B_path, self.dir_B)
        
        transform_params_B = get_params(self.opt, B_img_25d.size)
        B_transform = get_transform(self.opt, params=transform_params_B, grayscale=False)
        mask_transform = get_transform(self.opt, params=transform_params_B, method=Image.NEAREST, convert=False)
        
        B_tensor = B_transform(B_img_25d)

        # 🚨 修复 2：读取 B_prior 并拼接到 B_tensor
        B_prior_path = os.path.join(self.dir_B_prior, os.path.basename(B_path))
        if os.path.exists(B_prior_path):
            B_prior = Image.open(B_prior_path).convert('L')
            B_prior = mask_transform(B_prior)
            B_prior = transforms.ToTensor()(B_prior)
            B_prior = (B_prior > 0.5).float()
        else:
            B_prior = torch.zeros(1, B_tensor.size(1), B_tensor.size(2))

        B_tensor = torch.cat([B_tensor, B_prior], dim=0)

        # --- Mask ---
        B_mask_path = os.path.join(self.dir_B_mask, os.path.basename(B_path))
        if os.path.exists(B_mask_path):
            B_mask = Image.open(B_mask_path).convert('L')
            B_mask = mask_transform(B_mask)
            B_mask = transforms.ToTensor()(B_mask)
            B_mask = (B_mask > 0.5).float()
        else:
            B_mask = torch.zeros(1, B_tensor.size(1), B_tensor.size(2))

        return {'A': A_tensor, 'B': B_tensor, 'A_paths': A_path, 'B_paths': B_path, 'B_mask': B_mask}

    def __len__(self):
        return max(self.A_size, self.B_size)