import logging
import numpy as np
from typing import Optional
from skimage.metrics import peak_signal_noise_ratio
from sklearn.metrics import normalized_mutual_info_score
import torch
import torch.nn.functional as F

def setup_logger(name: str = __name__) -> logging.Logger:
    """Return the module logger."""
    return logging.getLogger(name)


def calculate_mae(reference: np.ndarray,
                 prediction: np.ndarray,
                 mask: Optional[np.ndarray] = None) -> float:
    """Compute mean absolute error, optionally inside a mask."""
    if mask is not None:
        ref_masked = reference[mask > 0]
        pred_masked = prediction[mask > 0]
    else:
        ref_masked = reference.flatten()
        pred_masked = prediction.flatten()

    if len(ref_masked) == 0:
        return float('nan')

    mae = np.mean(np.abs(ref_masked - pred_masked))
    return float(mae)


def calculate_psnr(reference: np.ndarray,
                  prediction: np.ndarray,
                  mask: Optional[np.ndarray] = None,
                  data_range: float = 4095.0,
                  logger: Optional[logging.Logger] = None) -> float:
    """Compute PSNR for the arrays, with an optional mask."""
    if logger is None:
        logger = setup_logger()


    try:
        if mask is not None:
            ref_masked = reference[mask > 0]
            pred_masked = prediction[mask > 0]
        else:
            ref_masked = reference.flatten()
            pred_masked = prediction.flatten()

        if len(ref_masked) == 0:
            return float('nan')

        # When prediction == reference, MSE is exactly 0 and skimage's
        # peak_signal_noise_ratio divides by it, emitting a RuntimeWarning
        # and returning inf. Suppress that specific warning and cap the
        # result at a large sentinel value instead of propagating inf.
        with np.errstate(divide="ignore"):
            psnr = peak_signal_noise_ratio(ref_masked, pred_masked, data_range=data_range)
        if np.isinf(psnr):
            psnr = 99999
        return float(psnr)
    except Exception as e:
        logger.warning(f"PSNR calculation failed: {e}")
        return float('nan')


def calculate_nmi(source: np.ndarray,
                 prediction: np.ndarray,
                 mask: Optional[np.ndarray] = None,
                 n_bins: int = 256,
                 logger: Optional[logging.Logger] = None) -> float:
    """Compute normalized mutual information between source and prediction."""
    if logger is None:
        logger = setup_logger()

    try:
        # Apply mask if provided
        if mask is not None:
            src_masked = source[mask > 0]
            pred_masked = prediction[mask > 0]
        else:
            src_masked = source.flatten()
            pred_masked = prediction.flatten()

        if len(src_masked) == 0:
            return float('nan')

        # Discretize continuous CT values into bins for histogram-based MI calculation
        # CT range is typically -1024 to 3071 (4096 values)
        src_binned = np.digitize(src_masked, bins=np.linspace(src_masked.min(), src_masked.max(), n_bins))
        pred_binned = np.digitize(pred_masked, bins=np.linspace(pred_masked.min(), pred_masked.max(), n_bins))

        # Calculate normalized mutual information
        nmi = normalized_mutual_info_score(src_binned, pred_binned, average_method='arithmetic')

        return float(nmi)
    except Exception as e:
        logger.warning(f"NMI calculation failed: {e}")
        return float('nan')


def calculate_cc(source: np.ndarray,
                prediction: np.ndarray,
                mask: Optional[np.ndarray] = None,
                logger: Optional[logging.Logger] = None) -> float:
    """Compute Pearson correlation between source and prediction."""
    if logger is None:
        logger = setup_logger()

    try:
        # Apply mask if provided
        if mask is not None:
            src_masked = source[mask > 0]
            pred_masked = prediction[mask > 0]
        else:
            src_masked = source.flatten()
            pred_masked = prediction.flatten()

        if len(src_masked) == 0:
            logger.warning(f"CC calculation failed: {e}")
            return float('nan')

        # Calculate Pearson correlation coefficient
        # np.corrcoef returns a 2x2 correlation matrix, we want the off-diagonal element
        correlation_matrix = np.corrcoef(src_masked, pred_masked)
        cc = correlation_matrix[0, 1]

        return float(cc)
    except Exception as e:
        logger.warning(f"CC calculation failed: {e}")
        return float('nan')



# LC2 class taken unchanged from DISA (MIT, Copyright (c) 2023 ImFusion GmbH),
# https://github.com/ImFusionGmbH/DISA-universal-multimodal-registration/blob/main/lc2.py
# (only us/mr renamed to img1/img2). It computes LC2 on the central
# (2r+1)^3 window of each patch in a batch [B, 1, P, P, P], so calculate_lc2
# below cuts the volume into patches first, like DISA does.
class LC2:
    def __init__(self, radiuses=(3,5,7)):
        self.radiuses = radiuses
        self.f = torch.zeros(3, 1, 3, 3, 3)
        self.f[0, 0, 1, 1, 0] = 1
        self.f[0, 0, 1, 1, 2] = -1
        self.f[1, 0, 1, 0, 1] = 1
        self.f[1, 0, 1, 2, 1] = -1
        self.f[2, 0, 0, 1, 1] = 1
        self.f[2, 0, 2, 1, 1] = -1

    def __call__(self, img1, img2):
        s = self.run(img1, img2, self.radiuses[0])
        for r in self.radiuses[1:]:
            s += self.run(img1, img2, r)
        return s / len(self.radiuses)

    def run(self, img1, img2, radius=9, alpha=1e-3, beta=1e-2):
        img1 = img1.squeeze(1)
        img2 = img2.squeeze(1)

        bs = img2.size(0)
        pad = (img2.size(1) - (2*radius+1)) // 2
        count = (2*radius+1)**3

        self.f = self.f.to(img2.device)

        grad = torch.norm(F.conv3d(img2.unsqueeze(1), self.f, padding=1), dim=1)

        A = torch.ones(bs, 3, count, device=img2.device)
        A[:, 0] = img2[:, pad:-pad, pad:-pad, pad:-pad].reshape(bs, -1)
        A[:, 1] = grad[:, pad:-pad, pad:-pad, pad:-pad].reshape(bs, -1)
        b = img1[:, pad:-pad, pad:-pad, pad:-pad].reshape(bs, -1)

        C = torch.einsum("bip,bjp->bij", A, A) / count + torch.eye(3, device=img2.device).unsqueeze(0) * alpha
        Atb = torch.einsum("bip,bp->bi", A, b) / count
        coeff = torch.linalg.solve(C, Atb)
        var = torch.mean(b**2, dim=1) - torch.mean(b, dim=1)**2
        dist = torch.mean(b**2, dim=1) + torch.einsum("bi,bj,bij->b", coeff, coeff, C) - 2*torch.einsum("bi,bi->b", coeff, Atb)
        sym = (var - dist)/var.clamp_min(beta)
        
        return sym.clamp(0, 1)

LC2_PATCH = 17   # smallest size where all radii (3, 5, 7) crop evenly
LC2_STRIDE = 8
LC2_BATCH = 4096


def calculate_lc2(source: np.ndarray,
                 prediction: np.ndarray,
                 mask: Optional[np.ndarray] = None,
                 logger: Optional[logging.Logger] = None):
    if logger is None:
        logger = setup_logger()

    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        metric = LC2()

        if mask is None:
            mask = np.ones(source.shape, dtype=bool)
        mask_t = torch.from_numpy(mask > 0).to(device)

        # DISA's alpha/beta constants are absolute and assume intensities with
        # a patch variance of roughly 1 (with HU scaled to [0, 1] even an
        # identical pair scores ~0.2). So z-score each volume inside the mask.
        def zscore(volume):
            x = torch.from_numpy(volume.astype(np.float32)).to(device)
            return (x - x[mask_t].mean()) / x[mask_t].std().clamp_min(1e-6)
        src, pred = zscore(source), zscore(prediction)

        # Patches of LC2_PATCH^3 on a grid with stride LC2_STRIDE (views, no copy)
        P, S = LC2_PATCH, LC2_STRIDE
        src_patches = src.unfold(0, P, S).unfold(1, P, S).unfold(2, P, S)  # [nz, ny, nx, P, P, P]
        pred_patches = pred.unfold(0, P, S).unfold(1, P, S).unfold(2, P, S)

        # Keep patches whose center lies inside the mask
        c = P // 2
        centers = mask_t[c::S, c::S, c::S]
        centers = centers[: src_patches.shape[0], : src_patches.shape[1], : src_patches.shape[2]]
        idx = centers.nonzero(as_tuple=True)

        lc2_sum, weight_sum = 0.0, 0.0
        for start in range(0, idx[0].numel(), LC2_BATCH):
            batch = tuple(i[start : start + LC2_BATCH] for i in idx)
            src_b = src_patches[batch].unsqueeze(1)    # [B, 1, P, P, P]
            pred_b = pred_patches[batch].unsqueeze(1)
            lc2_b = metric(src_b, pred_b)             # [B]
            # Weighted by the local variance of the reference, like the
            # original LC2 (Wein et al.), so flat patches don't dominate
            weight_b = src_b.flatten(1).var(dim=1)
            lc2_sum += float((lc2_b * weight_b).sum())
            weight_sum += float(weight_b.sum())

        return lc2_sum / weight_sum
    except Exception as e:
        logger.warning(f"LC2 calculation failed: {e}")
        return float('nan')
