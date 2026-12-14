import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset

class QuantumCTDataset(Dataset):
    def __init__(self, base_dir=".", max_samples=None):
        self.gt_dir = os.path.join(base_dir, "processed_ground_truth")
        self.sino_dir = os.path.join(base_dir, "processed_sinograms")
        
        # Gather all matching unique matrix IDs
        all_files = [f.replace("_gt.npy", "") for f in os.listdir(self.gt_dir) if f.endswith("_gt.npy")]
        all_files.sort()
        
        if max_samples is not None and max_samples > 0 and max_samples < len(all_files):
            # Sample uniformly across the entire dataset for maximum patient diversity
            rng = np.random.RandomState(42)
            indices = np.linspace(0, len(all_files) - 1, max_samples, dtype=int)
            self.file_list = [all_files[i] for i in indices]
        else:
            self.file_list = all_files
        
    def __len__(self):
        return len(self.file_list)
        
    def __getitem__(self, idx):
        file_id = self.file_list[idx]
        
        # Load the pre-processed numpy arrays
        gt_img = np.load(os.path.join(self.gt_dir, f"{file_id}_gt.npy"))
        sinogram = np.load(os.path.join(self.sino_dir, f"{file_id}_sino.npy"))
        
        # Normalize sinogram to [0, 1] for stable quantum rotation angle embedding
        s_min, s_max = sinogram.min(), sinogram.max()
        if s_max - s_min > 1e-8:
            sinogram = (sinogram - s_min) / (s_max - s_min)
        else:
            sinogram = np.zeros_like(sinogram)
        
        # Ensure GT is clamped in [0, 1]
        gt_img = np.clip(gt_img, 0.0, 1.0)
        
        # Convert to PyTorch tensors (adds channel dimension: 1x50x50 and 1x50x25)
        return {
            "gt": torch.tensor(gt_img, dtype=torch.float32).unsqueeze(0),
            "sino": torch.tensor(sinogram, dtype=torch.float32).unsqueeze(0),
            "id": file_id
        }

def get_ct_dataloader(batch_size=16, shuffle=True, max_samples=None):
    dataset = QuantumCTDataset(max_samples=max_samples)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, pin_memory=True if torch.cuda.is_available() else False)


def get_ct_splits(max_samples=None, seed=2025, train_ratio=0.8, val_ratio=0.1):
    """Return deterministic, patient-disjoint train, validation, and test subsets."""
    if not 0 < train_ratio < 1 or not 0 < val_ratio < 1:
        raise ValueError("train_ratio and val_ratio must be between 0 and 1.")
    if train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio + val_ratio must be less than 1.")

    dataset = QuantumCTDataset(max_samples=max_samples)
    patient_to_indices = {}
    for index, file_id in enumerate(dataset.file_list):
        patient_id = file_id.rsplit("_slice_", 1)[0]
        patient_to_indices.setdefault(patient_id, []).append(index)

    patient_ids = np.asarray(sorted(patient_to_indices))
    if len(patient_ids) < 3:
        raise ValueError(
            "At least three patients are required for patient-disjoint "
            "train/validation/test splits."
        )

    rng = np.random.RandomState(seed)
    shuffled_patients = rng.permutation(patient_ids)
    test_count = max(1, int(round(len(patient_ids) * (1 - train_ratio - val_ratio))))
    val_count = max(1, int(round(len(patient_ids) * val_ratio)))
    if test_count + val_count >= len(patient_ids):
        raise ValueError("The requested split ratios leave no patients for training.")

    test_patients = set(shuffled_patients[:test_count])
    val_patients = set(shuffled_patients[test_count:test_count + val_count])
    train_patients = set(shuffled_patients[test_count + val_count:])

    def indices_for(patients):
        return [
            index
            for patient_id in sorted(patients)
            for index in patient_to_indices[patient_id]
        ]

    train_indices = indices_for(train_patients)
    val_indices = indices_for(val_patients)
    test_indices = indices_for(test_patients)
    if not train_indices or not val_indices or not test_indices:
        raise ValueError("The split produced an empty dataset partition.")

    return (
        Subset(dataset, train_indices),
        Subset(dataset, val_indices),
        Subset(dataset, test_indices),
    )


if __name__ == "__main__":
    print("[INFO] Testing dataset with uniform sampling...")
    ds = QuantumCTDataset(max_samples=2000)
    print(f"[SUCCESS] Sampled {len(ds)} items from {ds.file_list[0]} to {ds.file_list[-1]}")
