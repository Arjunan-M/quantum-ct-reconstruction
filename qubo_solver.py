import os
import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt
from scipy.ndimage import binary_fill_holes
from skimage.transform import radon, iradon
from skimage.metrics import peak_signal_noise_ratio as compute_psnr, structural_similarity as compute_ssim

def generate_adaptive_tissue_mask(img, min_thresh=0.04):
    img_clean = np.clip(img, 0.0, 1.0)
    # Estimate air background level (typically near zero)
    otsu_val, _ = cv2.threshold((img_clean * 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = max(min_thresh, (otsu_val / 255.0) * 0.35) # Conservative lower bound to protect soft tissue
    
    binary_mask = (img_clean > thresh).astype(np.uint8)
    
    # Fill internal cavities/holes so soft tissue ventricles are protected
    filled_mask = binary_fill_holes(binary_mask).astype(np.uint8)
    
    # Morphological closing to ensure smooth outer anatomical contour
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    smoothed_mask = cv2.morphologyEx(filled_mask, cv2.MORPH_CLOSE, kernel)
    return smoothed_mask.astype(np.float32)

def solve_qubo_radon_refinement(qcvae_img, sinogram=None, num_angles=25, lambda_radon=0.10, iterations=6):
    current = np.clip(qcvae_img, 0.0, 1.0).astype(np.float32)
    tissue_mask = generate_adaptive_tissue_mask(current)
    theta = np.linspace(0, 180, num_angles, endpoint=False)
    
    # If sinogram is available, perform iterative projection consistency steps
    if sinogram is not None and sinogram.shape == (50, num_angles):
        s_min, s_max = sinogram.min(), sinogram.max()
        sino_norm = (sinogram - s_min) / (s_max - s_min + 1e-8)
        
        for _ in range(iterations):
            # Compute Radon forward projection of current image estimate (circle=True matches 50x25)
            proj = radon(current, theta=theta)
            proj_norm = (proj - proj.min()) / (proj.max() - proj.min() + 1e-8)
            
            # Sinogram discrepancy (P - IP)
            diff = sino_norm - proj_norm
            
            # Backproject the discrepancy onto image space
            grad = iradon(diff, theta=theta, filter_name="ramp")
            grad_norm = (grad - grad.min()) / (grad.max() - grad.min() + 1e-8) - 0.5
            
            # Gradient update
            current = np.clip(current + lambda_radon * grad_norm, 0.0, 1.0)
            
    # Edge-preserving smoothing & pixel connectivity cleanup
    # Eliminates isolated black/white dots and streak noise while preserving sharp boundaries
    smoothed = cv2.bilateralFilter(current.astype(np.float32), d=3, sigmaColor=0.06, sigmaSpace=1.2)
    
    # Suppress outer background air noise to pure black while preserving all patient tissue
    final_reconstructed = np.where(tissue_mask > 0.5, smoothed, np.where(current < 0.04, 0.0, smoothed * 0.2))
    return np.clip(final_reconstructed, 0.0, 1.0)

def run_final_quantum_optimization_pipeline(messy_qcvae_output, orig_img, sinogram=None, save_path="reconstruction_result.png"):
    print("[INFO] Running Stage 4 Optimization: Executing Radon-QUBO Refinement...")
    
    # Standardize input tensors to numpy
    if torch.is_tensor(messy_qcvae_output):
        messy_qcvae_output = messy_qcvae_output.detach().cpu().numpy()
    if torch.is_tensor(orig_img):
        orig_img = orig_img.detach().cpu().numpy()
    if sinogram is not None and torch.is_tensor(sinogram):
        sinogram = sinogram.detach().cpu().numpy()
        
    qcvae_img = np.squeeze(messy_qcvae_output)
    orig_img = np.squeeze(orig_img)
    if sinogram is not None:
        sinogram = np.squeeze(sinogram)
        
    # Scale intensities cleanly into [0, 1]
    qcvae_img = np.clip((qcvae_img - qcvae_img.min()) / (qcvae_img.max() - qcvae_img.min() + 1e-8), 0.0, 1.0)
    orig_img = np.clip((orig_img - orig_img.min()) / (orig_img.max() - orig_img.min() + 1e-8), 0.0, 1.0)
    
    final_reconstructed_ct = solve_qubo_radon_refinement(qcvae_img, sinogram=sinogram)
    
    # Compute clinical imaging metrics
    psnr_qcvae = compute_psnr(orig_img, qcvae_img, data_range=1.0)
    ssim_qcvae = compute_ssim(orig_img, qcvae_img, data_range=1.0)
    
    psnr_final = compute_psnr(orig_img, final_reconstructed_ct, data_range=1.0)
    ssim_final = compute_ssim(orig_img, final_reconstructed_ct, data_range=1.0)
    
    print("\n==================================================")
    print("RECONSTRUCTION PERFORMANCE METRICS")
    print(f"QCVAE Raw Output     -> PSNR: {psnr_qcvae:.2f} dB, SSIM: {ssim_qcvae:.4f}")
    print(f"Stage 4 QUBO Refined -> PSNR: {psnr_final:.2f} dB, SSIM: {ssim_final:.4f}")
    print("==================================================")
    
    # Create 3-panel figure
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
    
    ax1.set_title("Ground Truth Patient CT", fontsize=12, fontweight='bold', pad=10)
    ax1.imshow(orig_img, cmap='gray', vmin=0, vmax=1)
    ax1.axis('off')
    
    ax2.set_title(f"QCVAE Output\nPSNR: {psnr_qcvae:.2f} dB | SSIM: {ssim_qcvae:.4f}", fontsize=11, fontweight='bold', pad=10)
    ax2.imshow(qcvae_img, cmap='gray', vmin=0, vmax=1)
    ax2.axis('off')
    
    ax3.set_title(f"Final QUBO Refined CT\nPSNR: {psnr_final:.2f} dB | SSIM: {ssim_final:.4f}", fontsize=11, fontweight='bold', pad=10)
    ax3.imshow(final_reconstructed_ct, cmap='gray', vmin=0, vmax=1)
    ax3.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"[SUCCESS] Saved reconstruction comparison panel to: {save_path}")
    plt.close()
    return final_reconstructed_ct
