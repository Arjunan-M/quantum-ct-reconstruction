import pennylane as qml
import numpy as np
import torch
import torch.nn as nn

dev = qml.device("default.qubit", wires=1)

@qml.qnode(dev, interface="torch", diff_method="backprop")
def single_qubit_qconv_circuit(patch_inputs, weights):
    # Initialize in superposition on the Bloch sphere
    qml.Hadamard(wires=0)
    
    # 3 sequential data re-uploading units (L=3 for 3x3 kernel = 9 inputs)
    for l in range(3):
        theta = weights[l, :3]
        phi = weights[l, 3:]
        inp = patch_inputs[:, l*3 : (l+1)*3]
        
        beta  = theta[0] + inp[:, 0] * phi[0]
        gamma = theta[1] + inp[:, 1] * phi[1]
        delta = theta[2] + inp[:, 2] * phi[2]
        
        qml.RZ(beta, wires=0)
        qml.RY(gamma, wires=0)
        qml.RZ(delta, wires=0)
        
    return [
        qml.expval(qml.PauliX(0)),
        qml.expval(qml.PauliY(0)),
        qml.expval(qml.PauliZ(0))
    ]

class SingleQubitQuantumConv2d(nn.Module):
    def __init__(self, in_channels=1, out_channels=3, kernel_size=3, stride=2, padding=1):
        super().__init__()
        # 18 trainable parameters for 3 units of Rz-Ry-Rz
        self.quantum_weights = nn.Parameter(torch.randn(3, 6) * 0.2)
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.unfold = nn.Unfold(kernel_size=(kernel_size, kernel_size), 
                                stride=(stride, stride), 
                                padding=(padding, padding)) 
    def forward(self, x):
        # x: [Batch, 1, H, W] (e.g. [B, 1, 50, 25])
        orig_device = x.device
        B, C, H, W = x.shape
        patches = self.unfold(x)  # [B, 9, L_patches]
        L_patches = patches.shape[2]
        # Calculate output spatial dimensions
        H_out = (H + 2 * self.padding - self.kernel_size) // self.stride + 1
        W_out = (W + 2 * self.padding - self.kernel_size) // self.stride + 1
        # Reshape patches to [B * L_patches, 9] for parallel execution
        patches_flat = patches.permute(0, 2, 1).contiguous().view(-1, 9)
        # Bound inputs into [0, pi] for stable quantum rotations
        patches_scaled = torch.clamp(patches_flat, 0.0, 1.0) * float(np.pi)
        # Bridge to CPU for PennyLane default.qubit simulator compatibility
        patches_cpu = patches_scaled.to("cpu")
        weights_cpu = self.quantum_weights.to("cpu")
        exp_x, exp_y, exp_z = single_qubit_qconv_circuit(patches_cpu, weights_cpu)
        # Move outputs back to original device (CUDA or CPU)
        bloch_coords = torch.stack([
            exp_x.to(orig_device), 
            exp_y.to(orig_device), 
            exp_z.to(orig_device)
        ], dim=1).float() # [B*L, 3]
        # Reshape to 2D feature map [Batch, 3, H_out, W_out]
        out = bloch_coords.view(B, L_patches, 3).permute(0, 2, 1).contiguous()
        out = out.view(B, 3, H_out, W_out)
        return out

class SingleQubitQCVAE(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.latent_dim = latent_dim
        self.qconv = SingleQubitQuantumConv2d(in_channels=1, out_channels=3, 
                                             kernel_size=3, stride=2, padding=1)
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)) # Standardize to [B, 128, 4, 4] = 2048 dims
        )
        flat_dim = 128 * 4 * 4
        self.fc_mu = nn.Linear(flat_dim, latent_dim)
        self.fc_var = nn.Linear(flat_dim, latent_dim)
    def encode(self, sino_batch):
        # sino_batch: [B, 1, 50, 25]
        # Step 1: Quantum feature extraction via single-qubit data re-uploading
        q_features = self.qconv(sino_batch) # [B, 3, 25, 13]
        # Step 2: Multi-scale spatial convolution
        feat = self.encoder_conv(q_features) # [B, 128, 4, 4]
        flat_feat = feat.view(feat.size(0), -1) # [B, 2048]
        # Step 3: Latent Gaussian parameters
        mu = self.fc_mu(flat_feat)
        log_var = self.fc_var(flat_feat)
        return mu, log_var
    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std
    def forward(self, sino_batch):
        mu, log_var = self.encode(sino_batch)
        z = self.reparameterize(mu, log_var)
        return z, mu, log_var

if __name__ == "__main__":
    print("[INFO] Testing updated SingleQubitQCVAE on CPU and CUDA (if available)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SingleQubitQCVAE(latent_dim=64).to(device)
    x = torch.rand(2, 1, 50, 25, device=device)
    z, mu, log_var = model(x)
    print(f"[SUCCESS] Latent z shape: {z.shape} on {z.device}")
    loss = z.sum()
    loss.backward()
    print(f"[SUCCESS] Quantum weights grad shape: {model.qconv.quantum_weights.grad.shape} on {model.qconv.quantum_weights.grad.device}")
