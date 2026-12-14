import os
import io
import time
import uuid
import base64
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for web servers
import matplotlib.pyplot as plt
from skimage.transform import radon
from skimage.metrics import peak_signal_noise_ratio as compute_psnr, structural_similarity as compute_ssim
from flask import Flask, render_template, request, jsonify, send_file

from quantum_circuit import SingleQubitQCVAE
from train import ClassicalCTDecoder
from qubo_solver import solve_qubo_radon_refinement

app = Flask(__name__)

# Global cache for downloads: { token: { "data": np.ndarray, "created": float } }
reconstruction_cache = {}

def clean_cache():
    """Remove cache entries older than 30 minutes."""
    now = time.time()
    expired = [k for k, v in reconstruction_cache.items() if now - v["created"] > 1800]
    for k in expired:
        reconstruction_cache.pop(k, None)

def load_trained_model(checkpoint_path=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if checkpoint_path is None:
        research_checkpoint = "qcvae_research_checkpoint.pth"
        legacy_checkpoint = "qcvae_checkpoint.pth"
        if os.path.exists(research_checkpoint):
            checkpoint_path = research_checkpoint
        else:
            checkpoint_path = legacy_checkpoint
            if os.path.exists(legacy_checkpoint):
                print(
                    "[WARNING] Loading the legacy checkpoint. Its original training "
                    "did not use a patient-disjoint test split."
                )
    if not os.path.exists(checkpoint_path):
        return None, None, device, "Checkpoint file not found."
    
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    latent_dim = ckpt.get("latent_dim", 64)
    
    encoder = SingleQubitQCVAE(latent_dim=latent_dim).to(device)
    decoder = ClassicalCTDecoder(latent_dim=latent_dim).to(device)
    
    encoder.load_state_dict(ckpt["encoder_state_dict"])
    decoder.load_state_dict(ckpt["decoder_state_dict"])
    encoder.eval()
    decoder.eval()
    
    return encoder, decoder, device, None

# Load model globally on startup
encoder, decoder, device, model_error = load_trained_model()

def reconstruct_slice(sinogram_np, encoder, decoder, device, lambda_radon=0.12, iterations=6):
    # Ensure sinogram is 50x25 and normalized to [0, 1]
    if sinogram_np.shape != (50, 25):
        sinogram_np = cv2.resize(sinogram_np, (25, 50), interpolation=cv2.INTER_AREA)
        
    s_min, s_max = sinogram_np.min(), sinogram_np.max()
    if s_max - s_min > 1e-8:
        sino_norm = (sinogram_np - s_min) / (s_max - s_min)
    else:
        sino_norm = np.zeros((50, 25), dtype=np.float32)
        
    sino_tensor = torch.tensor(sino_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    
    with torch.inference_mode():
        mu, _ = encoder.encode(sino_tensor)
        raw_pred = decoder(mu).squeeze().cpu().numpy()
        
    raw_pred_norm = np.clip(raw_pred, 0.0, 1.0)
    
    # Stage 4 QUBO Radon consistency refinement
    qubo_refined = solve_qubo_radon_refinement(
        raw_pred_norm,
        sinogram=sino_norm,
        num_angles=25,
        lambda_radon=lambda_radon,
        iterations=iterations
    )
    
    return sino_norm, raw_pred_norm, qubo_refined

def plot_to_base64(fig):
    """Converts a matplotlib figure to base64 data URI."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="#ffffff", edgecolor="none", dpi=130)
    plt.close(fig)
    buf.seek(0)
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{img_b64}"

def render_sinogram_plot(sino_norm):
    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.imshow(sino_norm, cmap="gray", aspect="auto")
    ax.set_xlabel("Projection Angle (25)", color="#334155", fontsize=9, fontweight="500")
    ax.set_ylabel("Sensor (50)", color="#334155", fontsize=9, fontweight="500")
    ax.tick_params(colors="#334155", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#cbd5e1")
    return plot_to_base64(fig)

def render_ct_plot(img_norm):
    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.imshow(img_norm, cmap="gray", vmin=0, vmax=1)
    ax.axis("off")
    return plot_to_base64(fig)

def render_profile_comparison_plot(gt_norm, raw_pred, qubo_refined):
    mid_row = gt_norm.shape[0] // 2
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    
    x = np.arange(gt_norm.shape[1])
    ax.plot(x, gt_norm[mid_row, :], 'k--', label='Ground Truth CT', linewidth=1.8, alpha=0.9)
    ax.plot(x, raw_pred[mid_row, :], 'r:', label='QCVAE Raw', linewidth=1.5, alpha=0.85)
    ax.plot(x, qubo_refined[mid_row, :], color='#0082c9', label='QUBO Refined', linewidth=2.0)
    
    ax.set_title(f"Spatial Profile (Slice Center Line, Y={mid_row})", fontsize=10, fontweight="bold", color="#0f172a")
    ax.set_xlabel("Pixel Coordinate (X)", fontsize=8, color="#334155")
    ax.set_ylabel("Normalized Attenuation", fontsize=8, color="#334155")
    ax.legend(fontsize=8, loc='upper right', framealpha=0.95)
    ax.grid(True, linestyle="--", alpha=0.4, color="#cbd5e1")
    ax.tick_params(colors="#334155", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#cbd5e1")
    return plot_to_base64(fig)

def render_error_comparison_plot(gt_norm, qubo_refined):
    diff = np.abs(gt_norm - qubo_refined)
    fig, ax = plt.subplots(figsize=(4.5, 3.3))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    
    im = ax.imshow(diff, cmap="inferno", vmin=0.0, vmax=max(0.3, float(diff.max())))
    ax.set_title("Artifact Residual Error Map (|GT - QUBO|)", fontsize=10, fontweight="bold", color="#0f172a")
    ax.axis("off")
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8, colors="#334155")
    for spine in cbar.ax.spines.values():
        spine.set_color("#cbd5e1")
    return plot_to_base64(fig)

def render_metrics_bar_plot(raw_psnr, qubo_psnr, raw_ssim, qubo_ssim):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.0, 3.0))
    fig.patch.set_facecolor("#ffffff")
    ax1.set_facecolor("#ffffff")
    ax2.set_facecolor("#ffffff")
    
    # PSNR
    bars1 = ax1.bar(["QCVAE", "QUBO"], [raw_psnr, qubo_psnr], color=["#94a3b8", "#0082c9"], width=0.55)
    ax1.set_title("PSNR (dB)", fontsize=10, fontweight="bold", color="#0f172a")
    ax1.set_ylim(0, max(30, qubo_psnr * 1.3))
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 0.6, f"{yval:.1f} dB", ha='center', va='bottom', fontsize=8, fontweight='bold', color="#0f172a")
    ax1.tick_params(colors="#334155", labelsize=8)
    for spine in ax1.spines.values():
        spine.set_color("#cbd5e1")
    ax1.grid(axis='y', linestyle='--', alpha=0.4, color='#cbd5e1')
    
    # SSIM
    bars2 = ax2.bar(["QCVAE", "QUBO"], [raw_ssim, qubo_ssim], color=["#94a3b8", "#10b981"], width=0.55)
    ax2.set_title("SSIM Index", fontsize=10, fontweight="bold", color="#0f172a")
    ax2.set_ylim(0, 1.18)
    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2.0, yval + 0.03, f"{yval:.4f}", ha='center', va='bottom', fontsize=8, fontweight='bold', color="#0f172a")
    ax2.tick_params(colors="#334155", labelsize=8)
    for spine in ax2.spines.values():
        spine.set_color("#cbd5e1")
    ax2.grid(axis='y', linestyle='--', alpha=0.4, color='#cbd5e1')
    
    plt.tight_layout()
    return plot_to_base64(fig)

def render_sinogram_consistency_plot(sino_norm, qubo_refined):
    theta = np.linspace(0, 180, 25, endpoint=False)
    proj = radon(qubo_refined, theta=theta)
    proj_norm = (proj - proj.min()) / (proj.max() - proj.min() + 1e-8)
    diff = np.abs(sino_norm - proj_norm)
    
    fig, ax = plt.subplots(figsize=(4.5, 3.3))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    im = ax.imshow(diff, cmap="inferno", aspect="auto")
    ax.set_title("Projection Residual |R(I) - P|", fontsize=10, fontweight="bold", color="#0f172a")
    ax.set_xlabel("Projection Angle (25)", color="#334155", fontsize=8)
    ax.set_ylabel("Sensor (50)", color="#334155", fontsize=8)
    ax.tick_params(colors="#334155", labelsize=8)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8, colors="#334155")
    return plot_to_base64(fig)

@app.route("/")
def index():
    return render_template("index.html", error=model_error)

@app.route("/api/benchmark-samples", methods=["GET"])
def get_benchmark_samples():
    sino_dir = "processed_sinograms"
    gt_dir = "processed_ground_truth"
    
    if not (os.path.exists(sino_dir) and os.path.exists(gt_dir)):
        return jsonify({"samples": []})
        
    available_files = [f.replace("_sino.npy", "") for f in os.listdir(sino_dir) if f.endswith("_sino.npy")]
    available_files.sort()
    sample_indices = [0, 50, 100, 200, 300, 500, 1000]
    curated_choices = [available_files[min(i, len(available_files)-1)] for i in sample_indices]
    
    return jsonify({"samples": curated_choices})

@app.route("/api/reconstruct", methods=["POST"])
def api_reconstruct():
    if model_error:
        return jsonify({"error": model_error}), 500
        
    clean_cache()
    
    mode = request.form.get("mode", "benchmark")
    lambda_radon = float(request.form.get("lambda_radon", 0.12))
    iterations = int(request.form.get("iterations", 6))
    
    sinogram_input = None
    ground_truth = None
    slice_title = "Input"
    
    try:
        if mode == "benchmark":
            selected_id = request.form.get("sample_id")
            sino_dir = "processed_sinograms"
            gt_dir = "processed_ground_truth"
            
            sino_path = os.path.join(sino_dir, f"{selected_id}_sino.npy")
            gt_path = os.path.join(gt_dir, f"{selected_id}_gt.npy")
            
            if not os.path.exists(sino_path):
                return jsonify({"error": f"Sample {selected_id} not found."}), 400
                
            sinogram_input = np.load(sino_path)
            if os.path.exists(gt_path):
                ground_truth = np.load(gt_path)
            slice_title = selected_id

        elif mode == "upload_sinogram":
            if "file" not in request.files:
                return jsonify({"error": "No file uploaded."}), 400
            file = request.files["file"]
            if file.filename == "":
                return jsonify({"error": "Selected file is empty."}), 400
                
            filename = file.filename.lower()
            if filename.endswith(".npy"):
                sinogram_input = np.load(file)
            else:
                file_bytes = np.frombuffer(file.read(), dtype=np.uint8)
                img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    return jsonify({"error": "Could not decode uploaded image."}), 400
                sinogram_input = cv2.resize(img, (25, 50), interpolation=cv2.INTER_AREA).astype(np.float32)
            slice_title = file.filename

        elif mode == "simulate_ct":
            if "file" not in request.files:
                return jsonify({"error": "No file uploaded."}), 400
            file = request.files["file"]
            if file.filename == "":
                return jsonify({"error": "Selected file is empty."}), 400
                
            file_bytes = np.frombuffer(file.read(), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
            if img is None:
                return jsonify({"error": "Could not decode uploaded CT image."}), 400
                
            img_50 = cv2.resize(img, (50, 50), interpolation=cv2.INTER_AREA).astype(np.float32)
            ground_truth = (img_50 - img_50.min()) / (img_50.max() - img_50.min() + 1e-8)
            
            # Generate 25-projection sinogram (50% sparse-angle)
            theta_25 = np.linspace(0, 180, 25, endpoint=False)
            sinogram_input = radon(ground_truth, theta=theta_25)
            slice_title = f"Simulated: {file.filename}"

        else:
            return jsonify({"error": "Unknown mode."}), 400

        # Execute reconstruction
        sino_norm, raw_pred, qubo_refined = reconstruct_slice(
            sinogram_input, encoder, decoder, device,
            lambda_radon=lambda_radon, iterations=iterations
        )
        
        # Cache for downloading
        token = str(uuid.uuid4())
        reconstruction_cache[token] = {
            "qubo_refined": qubo_refined,
            "created": time.time(),
            "title": slice_title
        }

        # Calculate metrics & comparison plots
        metrics = None
        has_gt = ground_truth is not None
        gt_plot_b64 = None
        profile_plot_b64 = None
        error_map_b64 = None
        metrics_bar_b64 = None

        if has_gt:
            gt_norm = np.clip((ground_truth - ground_truth.min()) / (ground_truth.max() - ground_truth.min() + 1e-8), 0.0, 1.0)
            raw_psnr = float(compute_psnr(gt_norm, raw_pred, data_range=1.0))
            raw_ssim = float(compute_ssim(gt_norm, raw_pred, data_range=1.0))
            qubo_psnr = float(compute_psnr(gt_norm, qubo_refined, data_range=1.0))
            qubo_ssim = float(compute_ssim(gt_norm, qubo_refined, data_range=1.0))
            
            metrics = {
                "raw_psnr": round(raw_psnr, 2),
                "raw_ssim": round(raw_ssim, 4),
                "qubo_psnr": round(qubo_psnr, 2),
                "qubo_ssim": round(qubo_ssim, 4),
                "delta_psnr": round(qubo_psnr - raw_psnr, 2),
                "delta_ssim": round(qubo_ssim - raw_ssim, 4)
            }
            gt_plot_b64 = render_ct_plot(gt_norm)
            profile_plot_b64 = render_profile_comparison_plot(gt_norm, raw_pred, qubo_refined)
            error_map_b64 = render_error_comparison_plot(gt_norm, qubo_refined)
            metrics_bar_b64 = render_metrics_bar_plot(raw_psnr, qubo_psnr, raw_ssim, qubo_ssim)
        else:
            # When ground truth is unavailable, compute projection consistency against input sinogram
            theta_25 = np.linspace(0, 180, 25, endpoint=False)
            proj = radon(qubo_refined, theta=theta_25)
            proj_norm = (proj - proj.min()) / (proj.max() - proj.min() + 1e-8)
            proj_err = float(np.mean(np.abs(sino_norm - proj_norm)))
            consistency_pct = round(max(0.0, min(100.0, 100.0 * (1.0 - proj_err * 2))), 1)
            
            metrics = {
                "is_consistency_only": True,
                "consistency_score": consistency_pct,
                "projection_error": round(proj_err, 4)
            }
            error_map_b64 = render_sinogram_consistency_plot(sino_norm, qubo_refined)

        sino_b64 = render_sinogram_plot(sino_norm)
        raw_b64 = render_ct_plot(raw_pred)
        qubo_b64 = render_ct_plot(qubo_refined)

        return jsonify({
            "success": True,
            "title": slice_title,
            "token": token,
            "has_ground_truth": has_gt,
            "metrics": metrics,
            "images": {
                "sinogram": sino_b64,
                "raw_qcvae": raw_b64,
                "qubo_refined": qubo_b64,
                "ground_truth": gt_plot_b64,
                "profile_plot": profile_plot_b64,
                "error_map": error_map_b64,
                "metrics_bar": metrics_bar_b64
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/download/<token>/<file_type>", methods=["GET"])
def download_result(token, file_type):
    item = reconstruction_cache.get(token)
    if not item:
        return "File not found or expired.", 404
        
    arr = item["qubo_refined"]
    
    if file_type == "png":
        res_uint8 = (arr * 255).astype(np.uint8)
        success, encoded_img = cv2.imencode(".png", res_uint8)
        if not success:
            return "Encoding error", 500
        return send_file(
            io.BytesIO(encoded_img.tobytes()),
            mimetype="image/png",
            as_attachment=True,
            download_name="reconstructed_ct_qubo.png"
        )
    elif file_type == "npy":
        buf = io.BytesIO()
        np.save(buf, arr)
        buf.seek(0)
        return send_file(
            buf,
            mimetype="application/octet-stream",
            as_attachment=True,
            download_name="reconstructed_ct_qubo.npy"
        )
    else:
        return "Invalid file type.", 400

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Starting Quantum CT Reconstruction server on http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
