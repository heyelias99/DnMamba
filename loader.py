import os
from glob import glob
import numpy as np
import cv2
from torch.utils.data import Dataset, DataLoader


class ct_dataset(Dataset):
    def __init__(self, mode, load_mode, saved_path, test_patient=None, test_patch_n=None,
                 patch_n=None, patch_size=None, transform=None):
        assert mode in ['train', 'test'], "mode is 'train' or 'test'"
        assert load_mode in [0, 1], "load_mode is 0 or 1"

        input_path = sorted(glob(os.path.join(saved_path, '*_input.npy')))
        target_path = sorted(glob(os.path.join(saved_path, '*_target.npy')))

        # 取 input 和 target 的公共前缀（配对）
        input_basenames = {os.path.basename(f).replace('_input.npy', '') for f in input_path}
        target_basenames = {os.path.basename(f).replace('_target.npy', '') for f in target_path}
        common = sorted(input_basenames & target_basenames)
        
        if len(input_basenames) != len(target_basenames) or len(common) != len(input_basenames):
            print(f"[WARNING] input({len(input_basenames)}) 和 target({len(target_basenames)}) 数量不一致")
            print(f"[WARNING] 只使用配对的文件，共 {len(common)} 对")
            only_input = input_basenames - target_basenames
            only_target = target_basenames - input_basenames
            if only_input:
                print(f"[WARNING] 缺少 target 的 input: {only_input}")
            if only_target:
                print(f"[WARNING] 缺少 input 的 target: {only_target}")

        input_path = [os.path.join(saved_path, f"{c}_input.npy") for c in common]
        target_path = [os.path.join(saved_path, f"{c}_target.npy") for c in common]

        self.mode = mode
        self.load_mode = load_mode
        self.patch_n = patch_n
        self.patch_size = patch_size
        self.transform = transform

        # 划分训练/测试
        if test_patient is not None:
            if mode == 'train':
                input_ = [f for f in input_path if test_patient not in f]
                target_ = [f for f in target_path if test_patient not in f]
            else:
                input_ = [f for f in input_path if test_patient in f]
                target_ = [f for f in target_path if test_patient in f]
        else:
            n = test_patch_n if test_patch_n is not None else 7
            test_indices = set(range(0, len(input_path), n))
            if mode == 'train':
                selected = [i for i in range(len(input_path)) if i not in test_indices]
            else:
                selected = [i for i in range(len(input_path)) if i in test_indices]
            input_ = [input_path[i] for i in selected]
            target_ = [target_path[i] for i in selected]

        if load_mode == 0:
            self.input_ = input_
            self.target_ = target_
        else:
            self.input_ = [np.load(f) for f in input_]
            self.target_ = [np.load(f) for f in target_]

        print(f"[INFO] mode={mode}, 样本数={len(self.target_)}")

    def __len__(self):
        return len(self.target_)

    def __getitem__(self, idx):
        input_img, target_img = self.input_[idx], self.target_[idx]
        if self.load_mode == 0:
            input_img, target_img = np.load(input_img), np.load(target_img)

        if self.transform:
            input_img = self.transform(input_img)
            target_img = self.transform(target_img)

        if self.patch_size:
            input_patches, target_patches = get_patch(input_img,
                                                      target_img,
                                                      self.patch_n,
                                                      self.patch_size,
                                                      augment=(self.mode == 'train'))
            return (input_patches, target_patches)
        else:
            return (input_img, target_img)


def get_patch(full_input_img, full_target_img, patch_n, patch_size, augment=True):
    assert full_input_img.shape == full_target_img.shape

    if full_input_img.ndim > 2:
        full_input_img = np.squeeze(full_input_img)
        full_target_img = np.squeeze(full_target_img)

    h, w = full_input_img.shape
    new_h, new_w = patch_size, patch_size

    patch_input_imgs = []
    patch_target_imgs = []

    for _ in range(patch_n):
        top = np.random.randint(0, max(1, h - new_h))
        left = np.random.randint(0, max(1, w - new_w))
        patch_input_imgs.append(full_input_img[top:top + new_h, left:left + new_w])
        patch_target_imgs.append(full_target_img[top:top + new_h, left:left + new_w])

    if augment:
        # 水平翻转
        if np.random.random() > 0.5:
            patch_input_imgs = [np.fliplr(p) for p in patch_input_imgs]
            patch_target_imgs = [np.fliplr(p) for p in patch_target_imgs]
        # 垂直翻转
        if np.random.random() > 0.5:
            patch_input_imgs = [np.flipud(p) for p in patch_input_imgs]
            patch_target_imgs = [np.flipud(p) for p in patch_target_imgs]
        # 90° 旋转
        if np.random.random() > 0.5:
            k = np.random.randint(0, 4)
            if k > 0:
                patch_input_imgs = [np.rot90(p, k) for p in patch_input_imgs]
                patch_target_imgs = [np.rot90(p, k) for p in patch_target_imgs]
        # 小幅度缩放（修复版：保证输出尺寸严格等于 patch_size）
        if np.random.random() > 0.2:
            scale = np.random.uniform(0.95, 1.05)
            new_size = int(patch_size * scale)
            # 保证 new_size >= 1
            new_size = max(1, new_size)
            
            for idx in range(len(patch_input_imgs)):
                p_in = cv2.resize(patch_input_imgs[idx], (new_size, new_size), interpolation=cv2.INTER_LINEAR)
                p_tar = cv2.resize(patch_target_imgs[idx], (new_size, new_size), interpolation=cv2.INTER_LINEAR)
                
                if new_size >= patch_size:
                    # 中心裁剪
                    start = (new_size - patch_size) // 2
                    p_in = p_in[start:start + patch_size, start:start + patch_size]
                    p_tar = p_tar[start:start + patch_size, start:start + patch_size]
                else:
                    # 零填充到 patch_size
                    pad_total = patch_size - new_size
                    pad_top = pad_total // 2
                    pad_bottom = pad_total - pad_top
                    pad_left = pad_total // 2
                    pad_right = pad_total - pad_left
                    p_in = np.pad(p_in, ((pad_top, pad_bottom), (pad_left, pad_right)), mode='constant')
                    p_tar = np.pad(p_tar, ((pad_top, pad_bottom), (pad_left, pad_right)), mode='constant')
                
                # 强制确保最终尺寸
                assert p_in.shape == (patch_size, patch_size), f"size error: {p_in.shape}"
                assert p_tar.shape == (patch_size, patch_size), f"size error: {p_tar.shape}"
                
                patch_input_imgs[idx] = p_in
                patch_target_imgs[idx] = p_tar

    return np.array(patch_input_imgs), np.array(patch_target_imgs)


def get_loader(mode='train', load_mode=0,
               saved_path=None, test_patient='L056', test_patch_n=None,
               patch_n=None, patch_size=None,
               transform=None, batch_size=4, num_workers=6):
    """
    test_patient: 指定测试病人名（默认 'L056'）。传 None 则用 test_patch_n 间隔选取
    """
    dataset_ = ct_dataset(mode, load_mode, saved_path,
                          test_patient=test_patient,
                          test_patch_n=test_patch_n,
                          patch_n=patch_n, patch_size=patch_size,
                          transform=transform)

    shuffle = (mode == 'train')
    data_loader = DataLoader(dataset=dataset_, batch_size=batch_size,
                             shuffle=shuffle, num_workers=num_workers, pin_memory=True)
    return data_loader