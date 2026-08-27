"""Multi-task learning model and loss for phase prediction.

Predicts, from alloy composition + processing conditions:
- 4 binary logits: does each phase (ferrite, pearlite, bainite, martensite)
  form at all?
- 8 temperatures: the start/finish transformation temperature for each of
  the 4 phases.

hidden1/hidden2 are exposed as constructor arguments (rather than hardcoded)
so a single model definition can produce both the original notebook's
64/32 network and the enlarged 128/64 network used in the comparison.
"""
import numpy as np
import torch
import torch.nn as nn

N_PHASES = 4
N_TEMPS = 8
PHASE_TEMP_PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7)]

# Auto-detect: use the GPU if this machine has a CUDA-enabled PyTorch build
# and a visible GPU, otherwise fall back to CPU. Note: at this model's size
# (a few thousand parameters, batch size 32) the GPU is not guaranteed to
# be faster -- per-batch kernel-launch and host<->device transfer overhead
# can outweigh the tiny amount of actual compute. See flow.md for the
# measured comparison.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MTLModel(nn.Module):
    def __init__(self, input_dim, hidden1=64, hidden2=32, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.BatchNorm1d(hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, N_PHASES + N_TEMPS),
        )

    def forward(self, x):
        return self.net(x)

    def predict_numpy(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.eval()
        device = next(self.parameters()).device
        with torch.no_grad():
            out = self(torch.tensor(X, device=device)).cpu().numpy()
        proba = 1 / (1 + np.exp(-out[:, :N_PHASES]))
        temps = out[:, N_PHASES:]
        return proba, temps


class PhysicsInformedLoss(nn.Module):
    """L_cls (phase existence) + lambda1 * L_reg (masked, confidence-weighted
    temperature MSE) + lambda2 * L_phys (start-after-finish penalty, in
    scaled temperature units -- see README for why this penalty is largely
    inert on this dataset and turning metallurgy into input features works
    better).

    reg_confidence (optional, (batch, 4)) down-weights L_reg per phase per
    row -- see src.data.add_regression_confidence for what it represents
    and why. Passing None (the default) reproduces the original,
    unweighted loss exactly. L_phys is left unweighted: it's about
    internal start>finish consistency, not about how much to trust the
    temperature reading itself."""

    def __init__(self, lambda1=1.0, lambda2=0.1, pos_weight=None):
        super().__init__()
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(self, output, y_phase, y_temp, reg_confidence=None):
        logits = output[:, :N_PHASES]
        temps_hat = output[:, N_PHASES:]

        l_cls = self.bce(logits, y_phase)

        l_reg = 0.0
        l_phys = 0.0
        for i, (start_idx, end_idx) in enumerate(PHASE_TEMP_PAIRS):
            diff = (temps_hat[:, start_idx] - y_temp[:, start_idx]) ** 2 + (
                temps_hat[:, end_idx] - y_temp[:, end_idx]
            ) ** 2
            weight = y_phase[:, i] if reg_confidence is None else y_phase[:, i] * reg_confidence[:, i]
            l_reg = l_reg + (weight * diff).mean()

            constraint = torch.clamp(temps_hat[:, end_idx] - temps_hat[:, start_idx], min=0)
            l_phys = l_phys + (y_phase[:, i] * constraint).mean()

        return l_cls + self.lambda1 * l_reg + self.lambda2 * l_phys
