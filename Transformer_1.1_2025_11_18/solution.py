# solution.py
import os
import sys
import numpy as np
import torch
import torch.nn as nn
from typing import Optional

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(CURRENT_DIR)

from utils import DataPoint

# Enforce deterministic behavior (required by competition rules)
torch.use_deterministic_algorithms(True, warn_only=True)
torch.manual_seed(42)
np.random.seed(42)

# ----------------------------
# PatchTST Model (must exactly match training architecture)
# ----------------------------
class PatchTST(nn.Module):
    def __init__(self, input_dim, patch_len=16, stride=8, d_model=64, nhead=4, num_layers=2, input_len=96):
        super().__init__()
        self.input_dim = input_dim
        self.patch_len = patch_len
        self.stride = stride
        self.input_len = input_len
        self.num_patches = (input_len - patch_len) // stride + 1
        
        self.patch_embedding = nn.Linear(patch_len * input_dim, d_model)
        self.pos_encoding = self._build_pe(self.num_patches, d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, batch_first=True,
            dim_feedforward=128, dropout=0.05, activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.predictor = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, input_dim)
        )

    def _build_pe(self, max_len, d_model):
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe

    def forward(self, x):
        B, L, N = x.shape
        patches = []
        for i in range(0, L - self.patch_len + 1, self.stride):
            patches.append(x[:, i:i+self.patch_len, :])
        patches = torch.stack(patches, dim=1)
        B, P, PL, N = patches.shape
        patches_flat = patches.view(B, P, PL * N)
        embedded = self.patch_embedding(patches_flat)
        embedded = embedded + self.pos_encoding[:P].to(embedded.device)
        transformed = self.transformer(embedded)
        return self.predictor(transformed[:, -1, :])

# ----------------------------
# PredictionModel — Required by Wunder Challenge
# ----------------------------
class PredictionModel:
    def __init__(self):
        self.current_seq_ix = None
        self.history = []
        self.warmup_buffer = []
        self.current_mean = None
        self.current_std = None

        # Load model artifacts (must be in same directory as solution.py)
        config_path = os.path.join(CURRENT_DIR, "config.pth")
        weights_path = os.path.join(CURRENT_DIR, "transformer_weights.pth")

        if not os.path.exists(config_path) or not os.path.exists(weights_path):
            raise FileNotFoundError(
                "Model files missing. Include 'config.pth' and 'transformer_weights.pth' in your submission zip."
            )

        # Load securely (PyTorch security best practice)
        config = torch.load(config_path, map_location="cpu", weights_only=True)
        self.input_dim = config["input_dim"]
        self.input_len = config["input_len"]
        patch_len = config.get("patch_len", 16)
        stride = config.get("stride", 8)

        # Initialize and load model
        self.model = PatchTST(
            input_dim=self.input_dim,
            patch_len=patch_len,
            stride=stride,
            d_model=64,
            nhead=4,
            num_layers=2,
            input_len=self.input_len
        )
        self.model.load_state_dict(
            torch.load(weights_path, map_location="cpu", weights_only=True)
        )
        self.model.eval()

    def predict(self, data_point: DataPoint) -> Optional[np.ndarray]:
        # Reset all state when sequence changes
        if self.current_seq_ix != data_point.seq_ix:
            self.current_seq_ix = data_point.seq_ix
            self.history = []
            self.warmup_buffer = []
            self.current_mean = None
            self.current_std = None

        # Warm-up phase: steps 0–99 (collect stats, no prediction)
        if data_point.step_in_seq < 100:
            self.warmup_buffer.append(data_point.state.copy())
            if len(self.warmup_buffer) == 100:
                warmup_data = np.stack(self.warmup_buffer)  # (100, N)
                self.current_mean = np.mean(warmup_data, axis=0)
                self.current_std = np.std(warmup_data, axis=0) + 1e-8
                self.warmup_buffer = []  # free memory
            return None

        # After warm-up, store history for prediction
        self.history.append(data_point.state.copy())

        # Only predict when required (steps 101–1000)
        if not data_point.need_prediction:
            return None

        # Safety fallback
        if self.current_mean is None or self.current_std is None:
            return np.zeros(self.input_dim, dtype=np.float32)

        # Get last `input_len` steps (pad if needed)
        recent = self.history[-self.input_len:]
        if len(recent) < self.input_len:
            pad = [np.zeros(self.input_dim, dtype=np.float32)] * (self.input_len - len(recent))
            recent = pad + recent

        # Normalize → predict → denormalize
        recent_norm = [(s - self.current_mean) / self.current_std for s in recent]
        with torch.no_grad():
            x = torch.tensor(np.stack(recent_norm), dtype=torch.float32).unsqueeze(0)
            pred_norm = self.model(x).squeeze(0).numpy()
            prediction = pred_norm * self.current_std + self.current_mean

        return prediction

# ----------------------------
# Optional: Local test (not run in scoring)
# ----------------------------
if __name__ == "__main__":
    test_file = os.path.join(CURRENT_DIR, "..", "datasets", "train.parquet")
    if not os.path.exists(test_file):
        print("Local test skipped: train.parquet not found.")
        sys.exit(0)

    from utils import ScorerStepByStep
    print("🧪 Running local evaluation...")
    model = PredictionModel()
    scorer = ScorerStepByStep(test_file)
    results = scorer.score(model)
    print(f"✅ Local R²: {results['mean_r2']:.6f} | Features: {len(scorer.features)}")