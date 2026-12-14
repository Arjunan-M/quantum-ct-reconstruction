# Quantum CT Reconstruction: Detailed Project Guide

This guide describes what the repository actually runs: from a grayscale CT slice through sparse-view Radon projections, a single-qubit feature layer and variational autoencoder, to the final Radon-residual refinement. It also distinguishes implemented code from ideas mentioned in comments or earlier project descriptions.

## 1. What the system does

The model learns a mapping from a sparse sinogram to a normalized CT image:

```text
CT PNG slice
  -> grayscale, resize to 50 x 50, normalize to [0, 1]
  -> Radon transform at 25 angles -> sinogram 50 x 25
  -> per-sinogram min-max normalization
  -> overlapping 3 x 3 windows -> single-qubit circuit per window
  -> three Pauli expectation-value feature maps
  -> classical convolutional encoder
  -> Gaussian latent parameters mu and log-variance, each 64-D
  -> reparameterized sample z in R^64
  -> classical convolutional decoder -> CT image 50 x 50
  -> optional Radon-residual refinement and edge-preserving cleanup
```

The training target is the original resized and normalized CT image. The model is trained on paired examples `(sinogram, CT image)`; it does not receive the ground-truth CT during inference.

## 2. Input preparation and dimensions

### CT image preprocessing

`preprocess.py` walks the `CT-Scan/` directory and reads PNG files as grayscale. Each image is resized to `50 x 50` with anti-aliasing, then min-max normalized:

$$I_{norm} = \frac{I - I_{min}}{I_{max} - I_{min} + \varepsilon}.$$

Here, $I$ is the resized image and $\varepsilon$ is a small number that avoids division by zero. The normalized array is saved under `processed_ground_truth/`.

This is image-intensity normalization, not calibrated Hounsfield-unit conversion. The pipeline treats PNG pixel values as image intensities; it does not read DICOM metadata or preserve physical HU values.

### Sparse Radon transform

The code samples 25 angles uniformly from 0 degrees up to, but not including, 180 degrees:

$$\theta_k = \frac{180k}{25}, \qquad k=0,1,\ldots,24.$$

The angular spacing is $7.2^\circ$. The discrete Radon transform sums image values along lines at each angle. In `preprocess.py`, `skimage.transform.radon` uses its default `circle=True`; for a `50 x 50` image this produces a sinogram with 50 detector samples and 25 angles:

$$S \in \mathbb{R}^{50 \times 25}.$$

The preprocessing script saves this unnormalized sinogram in `processed_sinograms/`. `dataset.py` then normalizes each sinogram independently to `[0, 1]` before making a tensor of shape `[batch, 1, 50, 25]`. The matching target tensor has shape `[batch, 1, 50, 50]`.

Independent min-max normalization is convenient for the neural network, but it removes each sinogram's original absolute scale. Consequently, this pipeline should be understood as an image reconstruction experiment, not a quantitatively calibrated CT reconstruction system.

## 3. Quantum patch feature extraction

The implementation is in `quantum_circuit.py`, in `SingleQubitQuantumConv2d` and `SingleQubitQCVAE`.

### How many patches?

The quantum convolution uses a `3 x 3` window, stride 2, and padding 1. The number of output windows along each axis is

$$H_{out} = \left\lfloor\frac{H+2p-k}{s}\right\rfloor+1,\qquad
W_{out} = \left\lfloor\frac{W+2p-k}{s}\right\rfloor+1,$$

where $H=50$, $W=25$, $k=3$, $p=1$, and $s=2$. Therefore:

$$H_{out}=25,\qquad W_{out}=13,\qquad N_{patches}=25\cdot13=325.$$

So for a `50 x 25` sinogram, the implementation extracts **325 patches per image**, not 416. Neighboring windows overlap because each step is two pixels while the window is three pixels wide. Padding supplies zeros around the border.

### What happens to one patch?

Each patch contains nine normalized values. The code clamps each value into `[0, 1]` and scales it to `[0, pi]` for angle encoding. A single qubit starts in the equal superposition state

$$|+\rangle = H|0\rangle = \frac{|0\rangle+|1\rangle}{\sqrt{2}}.$$

The nine patch values are split into three groups of three. For each group $l=1,2,3$, the circuit forms three input-dependent angles:

$$\beta_l=\vartheta_{l,1}+x_{l,1}\phi_{l,1},\quad
\gamma_l=\vartheta_{l,2}+x_{l,2}\phi_{l,2},\quad
\delta_l=\vartheta_{l,3}+x_{l,3}\phi_{l,3},$$

then applies three rotations:

$$U_l(x_l)=R_z(\beta_l)R_y(\gamma_l)R_z(\delta_l).$$

The circuit therefore uses three data-reuploading blocks, each with six trainable values (three offsets $\vartheta$ and three scales $\phi$): 18 trainable quantum parameters in total. These weights are **shared across all patches**; the model does not learn a separate circuit for every location.

After all rotations, the circuit measures the expectation values of the three Pauli operators:

$$f(x)=\left(\langle\sigma_x\rangle,\langle\sigma_y\rangle,\langle\sigma_z\rangle\right),\qquad
\langle\sigma_a\rangle=\langle\psi|\sigma_a|\psi\rangle.$$

These are the three Bloch-vector coordinates of the final single-qubit state. In the code, a patch therefore produces **three real-valued features**, not one scalar feature and not a saved quantum-state vector. PennyLane simulates the circuit using `default.qubit`; this is differentiable simulation, not execution on quantum hardware.

For the whole sinogram the circuit layer returns a feature tensor of shape `[B, 3, 25, 13]`.

## 4. Encoder and 64-dimensional latent representation

After quantum feature extraction, the encoder applies the following classical layers. Convolution output sizes use the usual PyTorch convolution rules.

| Layer | Operation | Output shape (excluding batch) | Normalization / activation |
| --- | --- | --- | --- |
| Quantum feature layer | 3 x 3 single-qubit window, stride 2, padding 1 | `3 x 25 x 13` | Pauli expectation values; no extra activation or normalization |
| Classical conv 1 | `Conv2d(3, 32, 3, stride=2, padding=1)` | `32 x 13 x 7` | `BatchNorm2d(32)`, `LeakyReLU(0.2)` |
| Classical conv 2 | `Conv2d(32, 64, 3, stride=2, padding=1)` | `64 x 7 x 4` | `BatchNorm2d(64)`, `LeakyReLU(0.2)` |
| Classical conv 3 | `Conv2d(64, 128, 3, stride=1, padding=1)` | `128 x 7 x 4` | `BatchNorm2d(128)`, `LeakyReLU(0.2)` |
| Adaptive pool | `AdaptiveAvgPool2d((4, 4))` | `128 x 4 x 4` | None |
| Flatten | Flatten feature map | `2048` | None |
| Mean head | `Linear(2048, 64)` | `64` | None |
| Log-variance head | `Linear(2048, 64)` | `64` | None |

The last two layers produce the parameters of a diagonal Gaussian distribution for each input:

$$\mu=W_\mu h+b_\mu,\qquad
\log\sigma^2=W_{var}h+b_{var},$$

where $h\in\mathbb{R}^{2048}$ is the flattened convolutional feature vector. Each of $\mu$ and $\log\sigma^2$ has 64 values.

### Reparameterization

The code converts log-variance to standard deviation and samples

$$\sigma=\exp\left(\frac{1}{2}\log\sigma^2\right),\qquad
\epsilon\sim\mathcal{N}(0,I),\qquad
z=\mu+\sigma\odot\epsilon.$$

Here, $\odot$ means element-by-element multiplication. The random noise is independent standard normal noise. This form lets gradients pass through the sampling operation to the encoder parameters during training. The resulting vector $z$ has 64 dimensions.

It is important to separate the roles: the two learned linear heads map 2048 features to 64 mean values and 64 log-variance values; reparameterization samples one 64-D vector. The KL regularizer shapes the distribution during training. It is not an additional operation that directly reduces the vector dimension.

## 5. Decoder: latent vector back to a 50 x 50 image

The decoder is `ClassicalCTDecoder` in `train.py`. It is entirely classical. Its layer sequence is:

| Stage | Operation | Spatial shape | Channels | Normalization / activation |
| --- | --- | --- | --- | --- |
| Dense projection | `Linear(64, 128*7*7)`, then reshape | `7 x 7` | 128 | No activation after the linear layer |
| Upsample 1 | `ConvTranspose2d(128, 64, 4, stride=2, padding=1)` | `14 x 14` | 64 | BatchNorm, LeakyReLU(0.2) |
| Residual block 1 | Two `3 x 3` convolutions, identity skip | `14 x 14` | 64 | BatchNorm after both convolutions; LeakyReLU after first convolution and after skip addition |
| Upsample 2 | `ConvTranspose2d(64, 32, 4, stride=2, padding=1)` | `28 x 28` | 32 | BatchNorm, LeakyReLU(0.2) |
| Residual block 2 | Two `3 x 3` convolutions, identity skip | `28 x 28` | 32 | BatchNorm after both convolutions; LeakyReLU after first convolution and after skip addition |
| Upsample 3 | `ConvTranspose2d(32, 16, 4, stride=2, padding=1)` | `56 x 56` | 16 | BatchNorm, LeakyReLU(0.2) |
| Resize | Bilinear interpolation to `(50, 50)` | `50 x 50` | 16 | None |
| Image refinement 1 | `Conv2d(16, 16, 3, padding=1)` | `50 x 50` | 16 | LeakyReLU(0.2), no BatchNorm |
| Image refinement 2 | `Conv2d(16, 1, 3, padding=1)` | `50 x 50` | 1 | Sigmoid |

The residual block computes two convolutions and adds the original input before its final activation. Since its input and output have the same channel count and spatial dimensions, the skip addition is elementwise. The final sigmoid constrains pixel values to `[0, 1]`.

Thus the decoder does not directly upsample `64` values in one step. It first projects them to `128 x 7 x 7`, progressively upsamples to `56 x 56`, resizes to `50 x 50`, and applies two final convolutions.

## 6. Training objective and what “QIB loss” means here

`QCVAELoss` in `train.py` combines four reconstruction terms and a Gaussian KL term:

$$\mathcal{L}_{total}=\mathcal{L}_{MSE}+0.5\mathcal{L}_{L1}+0.4\mathcal{L}_{SSIM}+0.2\mathcal{L}_{edge}+0.0005\mathcal{L}_{KL}.$$

The coefficients above are the values used by the training pipeline. Their effects depend on the magnitude and reduction of each term.

### Pixel losses

For prediction $\hat I$ and target $I$, PyTorch's default mean reductions give

$$\mathcal{L}_{MSE}=\operatorname{mean}\left((\hat I-I)^2\right),\qquad
\mathcal{L}_{L1}=\operatorname{mean}\left(|\hat I-I|\right).$$

MSE penalizes larger pixel errors more strongly; L1 penalizes errors proportionally. Both compare pixels directly.

### Local structural similarity loss

The code computes local means, variances, and covariance using a uniform `7 x 7` averaging kernel. For each location, it forms the SSIM expression

$$SSIM=\frac{(2\mu_p\mu_t+C_1)(2\sigma_{pt}+C_2)}
{(\mu_p^2+\mu_t^2+C_1)(\sigma_p^2+\sigma_t^2+C_2)},$$

where subscripts $p$ and $t$ denote prediction and target, and $C_1=0.01^2$, $C_2=0.03^2$. The implemented loss is `clamp(1 - mean(SSIM map), 0, 1)`. This is a local structural penalty; it is not the scikit-image SSIM implementation used for reporting evaluation metrics.

### Sobel edge loss

Fixed horizontal and vertical Sobel filters are convolved with both images. The loss is the sum of the two mean absolute edge-map errors:

$$\mathcal{L}_{edge}=\operatorname{mean}(|G_x*\hat I-G_x*I|)+
\operatorname{mean}(|G_y*\hat I-G_y*I|).$$

This encourages predicted intensity transitions to align with target boundaries.

### KL regularizer and the QIB label

The encoder distribution is $q(z|x)=\mathcal{N}(\mu,\operatorname{diag}(\sigma^2))$ and the prior is $p(z)=\mathcal{N}(0,I)$. The code computes

$$\mathcal{L}_{KL}=\frac{1}{B}\sum_{b=1}^{B}\left[-\frac{1}{2}\sum_{j=1}^{64}
\left(1+\log\sigma_{bj}^2-\mu_{bj}^2-\sigma_{bj}^2\right)\right].$$

This encourages the learned latent distributions to stay near a unit Gaussian prior. It is the standard diagonal-Gaussian VAE KL term and is sometimes described in this project as a QIB regularizer.

**Implementation distinction:** the code does not calculate quantum mutual information, von Neumann entropy, $I(X;Z)$, or $I(Q;Z)$. It therefore does not implement the full information-bottleneck expression $I(X;Z)-\beta I(Q;Z)$ as a quantum information quantity. It implements a classical variational KL regularizer on the 64-D Gaussian latent distribution, attached to a model whose feature extractor includes a simulated quantum circuit. Calling it “QIB” is an interpretation/project label, not a literal computation of those mutual informations.

### Training loop

The default settings are 15 total epochs, batch size 16, learning rate `0.001`, and up to 2,000 uniformly sampled entries. `dataset.py` assigns complete patients—not individual slices—to deterministic 80/10/10 train, validation, and test partitions using seed `2025`. The optimizer is Adam with weight decay `1e-5`; a cosine scheduler decays the rate toward `1e-5`, and encoder/decoder gradients are clipped to norm 1.

The best validation-loss model is saved as `qcvae_research_checkpoint.pth`; resumable current weights and optimizer state are saved separately as `qcvae_research_checkpoint_latest.pth`. Each epoch is appended to `qcvae_research_checkpoint_history.csv`, including total loss and the unweighted MSE, L1, SSIM, edge, and KL terms for both training and validation. Validation PSNR, SSIM, and MAE are also logged. Training produces 300-dpi PNG and PDF learning curves (`*_training_curves.*`) and component-loss plots (`*_loss_components.*`). The filename prefix follows the checkpoint argument. Test evaluation is a separate command so the held-out test set is not repeatedly consulted while selecting epoch counts.

To extend the same run to 30 total epochs, use `python train.py --epochs 30`. This resumes from the latest checkpoint only if the saved patient split, batch size, and model configuration match; Adam moments are retained and a fresh cosine schedule starts at the supplied learning rate for the remaining epochs. Review validation curves before choosing an epoch count, then run `python evaluate_pipeline.py` once on the selected checkpoint. For a planned 15-vs-30 epoch comparison, train separate checkpoints with the same split seed and evaluate each after fixing the comparison; do not use repeated test results to tune the model. Select a different checkpoint name to start an independent run. The old `qcvae_checkpoint.pth` is not overwritten.

The checkpoint present in the repository predates this protocol: it has a final epoch-15 loss and SSIM but no epoch history or patient-split metadata. Its existing values are training-set values, not evidence that increasing epochs improves held-out accuracy. Train a new research checkpoint before drawing that conclusion.

## 7. What the “QUBO” refinement actually does

`qubo_solver.py` names the function `solve_qubo_radon_refinement`, and its comments call it QUBO-inspired. **It is not a literal QUBO implementation.** The code creates no binary variables, quadratic unconstrained binary objective matrix, or QUBO solver call. Instead, it applies a small number of continuous image updates based on Radon-transform residuals, then performs image cleanup.

Given an initial decoder image $I_0$, the implementation:

1. Clips the image to `[0, 1]` and creates a tissue mask from its intensity histogram using OpenCV's Otsu threshold, a conservative lower threshold, hole filling, and morphological closing.
2. If a sinogram of exactly `(50, num_angles)` is provided, min-max normalizes it and enters the iterative projection loop. If the shape check fails or no sinogram is supplied, it skips that loop.
3. At each iteration, computes a forward projection $R(I_t)$ at 25 uniformly spaced angles and independently min-max normalizes that projection.
4. Forms a residual $D_t=P_{norm}-R(I_t)_{norm}$, backprojects it using `iradon(..., filter_name="ramp")`, min-max normalizes the result, subtracts `0.5`, and updates:

$$I_{t+1}=\operatorname{clip}\left(I_t+\lambda\,g_t,0,1\right).$$

Here $g_t$ is that normalized, centered backprojection and $\lambda$ is the update multiplier (`0.10` by default in the solver; callers may supply another value). The default is six iterations.
5. Applies OpenCV bilateral filtering, then uses the initial tissue mask to preserve likely anatomy and attenuate or zero some background values.

The implementation is best called a **Radon-residual heuristic with mask-based and bilateral post-processing**. It is not gradient descent on a coded QUBO objective. Although the docstring mentions a total-variation term, the function does not compute TV. The backprojection is also not used as an explicitly derived exact adjoint-gradient calculation. In addition, independently rescaling the measured and estimated sinograms changes their scale before comparing them. For these reasons, the update is a heuristic consistency adjustment, not a strict minimizer of a stated physical data-fidelity objective.

The solver's defaults are `lambda_radon=0.10` and `iterations=6`. The Flask application supplies its own defaults (`0.12` and `6`) unless the request specifies values. `train.py` calls the solver without overrides, so that path uses `0.10`.

## 8. Is the objective derived from the base paper?

The source contains comments attributing data re-uploading/QIB ideas to one paper and projection consistency to another, but this repository does not include a bibliography, paper PDFs, equation numbers that can be checked against source publications, or a formal derivation. The claims in this section are therefore limited to what can be established from the implementation:

| Project element | What the code implements | What can safely be said about paper alignment |
| --- | --- | --- |
| Single-qubit data re-uploading | Hadamard initialization; three `RZ-RY-RZ` blocks; input-dependent rotation angles; trainable offsets/scales; three Pauli expectations | Conceptually resembles data re-uploading and single-qubit feature extraction. Exact equivalence to a paper's circuit, patch layout, or equations has not been verified here. |
| Variational latent loss | Diagonal Gaussian posterior and KL divergence to a standard normal prior | This is a standard VAE regularizer. The code does not calculate a quantum mutual-information QIB objective. |
| Radon refinement | Repeated normalized projection residual, ramp-filtered backprojection, clipped update, tissue mask and bilateral filter | It is projection-consistency-inspired. It does not encode and solve a binary QUBO, nor implement the docstring's TV term. |
| Composite reconstruction loss | Weighted MSE, L1, local SSIM, Sobel edge loss and KL | These are implemented project choices. The repo does not establish that this exact weighted sum or its coefficients are derived from a base paper. |

To make a defensible claim that a particular loss or equation is derived from a base paper, compare the paper's actual equation and assumptions with the code, and cite the full paper details. Until then, describe these components as paper-inspired rather than paper-derived or paper-identical.

## 9. Evaluation and application

`evaluate_pipeline.py` evaluates raw QCVAE output across the complete held-out test partition and applies Radon refinement only to a small set of one-per-patient visual examples. Inference uses the posterior mean for repeatable predictions. It writes per-slice and per-patient-mean PSNR/SSIM/MAE CSVs, a JSON summary, 300-dpi PNG/PDF patient-level metric distributions and reconstruction/error panels, plus a separate CSV for selected refined examples. Test performance is reported once after training; validation metrics, not test metrics, should guide epoch selection. Legacy checkpoints without matching patient-split metadata are explicitly marked exploratory and must not be presented as held-out results.

`app.py` is a Flask application, not a Streamlit app. It provides benchmark sample selection, sinogram upload, CT-image simulation, reconstruction, plots/metrics when ground truth is available, and PNG/NumPy downloads. It prefers `qcvae_research_checkpoint.pth`; if that file is absent, it falls back to `qcvae_checkpoint.pth` and prints a warning that this legacy model has no patient-disjoint test provenance. Inference uses the posterior mean for repeatable output. `app_streamlit_backup.py` is a separate legacy/backup interface.

## 10. Files and run order

| File | Responsibility |
| --- | --- |
| `preprocess.py` | Convert PNG slices to normalized `50 x 50` targets and 25-angle sinograms. |
| `dataset.py` | Pair saved arrays, normalize each sinogram, and create patient-disjoint data partitions. |
| `quantum_circuit.py` | Simulated single-qubit patch feature layer and variational encoder. |
| `train.py` | Decoder, composite loss, training/validation history, checkpointing, and learning-curve figures. |
| `qubo_solver.py` | Radon-residual heuristic, mask/filter post-processing, and metric visualization helper. |
| `evaluate_pipeline.py` | Multi-sample checkpoint evaluation and figure generation. |
| `app.py` | Flask user interface and reconstruction API. |

Typical run order:

```bash
python preprocess.py
python train.py --epochs 15
python evaluate_pipeline.py
python app.py
```

For a longer continuation, run `python train.py --epochs 30`. Compare validation loss/PSNR/SSIM across epochs; do not assume higher epoch counts improve test accuracy. After choosing the epoch count, run `python evaluate_pipeline.py` once; the test set is held out by patient. Record the split seed and checkpoint when preparing paper figures.

The application runs at `http://127.0.0.1:5000` by default. It can use another port via the `PORT` environment variable. `processed_ground_truth/`, `processed_sinograms/`, and a compatible research or legacy checkpoint must exist for the corresponding workflows.

Dependencies used by the project include PyTorch, PennyLane, NumPy, OpenCV, Matplotlib, SciPy, scikit-image, and Flask. Install a PyTorch build appropriate for the machine (CPU or the installed CUDA version), then install the remaining packages in the active Python environment. PennyLane's `default.qubit` is a software simulator; the quantum convolution currently moves patch data and circuit weights to CPU for circuit evaluation, so it may be a runtime bottleneck even when the classical model is on a GPU.

## 11. Formula and variable glossary

| Symbol | Meaning |
| --- | --- |
| $I$ | Target or current reconstructed image, normalized to `[0, 1]`. |
| $S$ or $P$ | Sinogram: detector readings/sums indexed by detector position and projection angle. |
| $\theta$ | Projection angle. |
| $R(I)$ | Radon forward projection of image $I$. |
| $x$ | A flattened `3 x 3` sinogram patch (nine values). |
| $\vartheta,\phi$ | Trainable rotation offsets and data scaling parameters. |
| $\sigma_x,\sigma_y,\sigma_z$ | Pauli operators; their expected values form a three-number Bloch feature. |
| $h$ | Flattened encoder feature vector of length 2,048. |
| $\mu,\log\sigma^2$ | Encoder outputs parameterizing the 64-D Gaussian latent distribution. |
| $z$ | Reparameterized 64-D latent sample passed to the decoder. |
| $\epsilon$ | Standard-normal random vector used by reparameterization. |
| $\lambda$ | Multiplier on the heuristic Radon-residual update; not the KL coefficient. |
| $\beta$ | KL coefficient in the training loss, set to `0.0005`. |

The symbols $\lambda$ and $\beta$ have different jobs: $\lambda$ controls optional post-training refinement; $\beta$ weights the latent KL penalty during training.
