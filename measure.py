import torch
import numpy as np
from math import exp
import torch.nn.functional as F
from torch.autograd import Variable
from piq import vif_p, fsim, gmsd


def compute_measure(x, y, pred, data_range):
    original_psnr = compute_PSNR(x, y, data_range)
    original_ssim = compute_SSIM(x, y, data_range)
    original_vif, original_fsim, original_gmsd = compute_piq_metrics(x, y, data_range)

    pred_psnr = compute_PSNR(pred, y, data_range)
    pred_ssim = compute_SSIM(pred, y, data_range)
    pred_vif, pred_fsim, pred_gmsd = compute_piq_metrics(pred, y, data_range)

    return (original_psnr, original_ssim, original_vif, original_fsim, original_gmsd), \
           (pred_psnr, pred_ssim, pred_vif, pred_fsim, pred_gmsd)


def compute_piq_metrics(img1, img2, data_range):
    """
    计算 VIF, FSIM, GMSD
    img1, img2: 可以是 numpy array (H, W) 或 torch Tensor (H, W) 或 (1, H, W)
    """
    # 统一转 numpy
    if isinstance(img1, torch.Tensor):
        img1 = img1.cpu().detach().numpy()
    if isinstance(img2, torch.Tensor):
        img2 = img2.cpu().detach().numpy()

    # 去掉多余的维度
    img1 = np.squeeze(img1)
    img2 = np.squeeze(img2)

    # 平移到 ≥ 0
    min_val = min(img1.min(), img2.min())
    if min_val < 0:
        img1 = img1 - min_val
        img2 = img2 - min_val

    t1 = torch.from_numpy(img1).unsqueeze(0).unsqueeze(0).float()
    t2 = torch.from_numpy(img2).unsqueeze(0).unsqueeze(0).float()

    # FSIM 需要 3 通道，单通道复制成 3 通道
    t1_3c = t1.repeat(1, 3, 1, 1)
    t2_3c = t2.repeat(1, 3, 1, 1)

    vif_val = vif_p(t1, t2, data_range=data_range).item()
    fsim_val = fsim(t1_3c, t2_3c, data_range=data_range).item()
    gmsd_val = gmsd(t1, t2, data_range=data_range).item()

    return vif_val, fsim_val, gmsd_val

def compute_MSE(img1, img2):
    return ((img1 - img2) ** 2).mean()


def compute_PSNR(img1, img2, data_range):
    if type(img1) == torch.Tensor:
        mse_ = compute_MSE(img1, img2)
        return 10 * torch.log10((data_range ** 2) / mse_).item()
    else:
        mse_ = compute_MSE(img1, img2)
        return 10 * np.log10((data_range ** 2) / mse_)


def compute_SSIM(img1, img2, data_range=4096, window_size=11, channel=1, size_average=True):
    if len(img1.size()) == 2:
        shape_ = img1.shape[-1]
        img1 = img1.view(1, 1, shape_, shape_)
        img2 = img2.view(1, 1, shape_, shape_)
    window = create_window(window_size, channel)
    window = window.type_as(img1)

    mu1 = F.conv2d(img1, window, padding=window_size // 2)
    mu2 = F.conv2d(img2, window, padding=window_size // 2)
    mu1_sq, mu2_sq = mu1.pow(2), mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2) - mu1_mu2

    C1, C2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    if size_average:
        return ssim_map.mean().item()
    else:
        return ssim_map.mean(1).mean(1).mean(1).item()


def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()


def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window