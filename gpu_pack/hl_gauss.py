import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class HLGaussLoss(nn.Module):
    """
    Histogram Loss with Gaussian targets (HL-Gauss) — Farebrother et al. (ICML 2024),
    "Stop Regressing: Training Value Functions via Classification for Scalable Deep RL".

    Substitui regressão MSE escalar por classificação categórica suave sobre `num_bins`
    intervalos em `[min_val, max_val]`, desbloqueando estabilidade de gradiente e escala
    para redes maiores em RL.
    """

    def __init__(
        self,
        min_val: float = -1.0,
        max_val: float = 1.0,
        num_bins: int = 51,
        sigma_ratio: float = 0.75,
    ):
        super().__init__()
        self.min_val = float(min_val)
        self.max_val = float(max_val)
        self.num_bins = int(num_bins)
        bin_width = (self.max_val - self.min_val) / self.num_bins
        self.sigma = float(sigma_ratio) * bin_width

        support = torch.linspace(self.min_val, self.max_val, self.num_bins + 1)
        centers = 0.5 * (support[:-1] + support[1:])
        self.register_buffer("support", support)
        self.register_buffer("centers", centers)

    def transform_to_probs(self, target: torch.Tensor) -> torch.Tensor:
        """Converte alvos escalares [...] em distribuições categóricas suaves [..., num_bins]."""
        target = target.clamp(self.min_val, self.max_val).unsqueeze(-1)
        cdf = 0.5 * (1.0 + torch.erf((self.support - target) / (math.sqrt(2.0) * self.sigma)))
        probs = (cdf[..., 1:] - cdf[..., :-1]).clamp(min=0.0)
        return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    def transform_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """Recupera o valor escalar esperado E[V] = sum_k softmax(logits)_k * center_k."""
        probs = F.softmax(logits.float(), dim=-1)
        return (probs * self.centers.to(probs.device)).sum(dim=-1)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target_probs = self.transform_to_probs(target.float().to(logits.device))
        log_probs = F.log_softmax(logits.float(), dim=-1)
        return -(target_probs * log_probs).sum(dim=-1).mean()
