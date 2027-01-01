"""
Batched CFR+ (Counterfactual Regret Minimization+) solver for zero-sum matrix games on CPU/GPU.
"""
import torch


def batched_cfr_plus(payoff: torch.Tensor, iters: int = 24):
    """
    Solve N independent K x M zero-sum matrix games simultaneously using CFR+ with linear averaging.

    Args:
        payoff: Float tensor [N, K, M] from the row player's perspective.
        iters: Number of CFR+ iterations.

    Returns:
        row_strat: [N, K] mixed strategy for row player.
        col_strat: [N, M] mixed strategy for column player.
        eq_val:    [N] expected equilibrium value under (row_strat, col_strat).
    """
    N, K, M = payoff.shape
    dev = payoff.device
    reg_r = torch.zeros((N, K), device=dev, dtype=torch.float32)
    reg_c = torch.zeros((N, M), device=dev, dtype=torch.float32)
    sum_r = torch.zeros((N, K), device=dev, dtype=torch.float32)
    sum_c = torch.zeros((N, M), device=dev, dtype=torch.float32)
    p = payoff.float()

    for t in range(1, iters + 1):
        sr = reg_r.sum(dim=-1, keepdim=True)
        pi_r = torch.where(sr > 1e-8, reg_r / sr.clamp_min(1e-8), torch.full_like(reg_r, 1.0 / K))
        sc = reg_c.sum(dim=-1, keepdim=True)
        pi_c = torch.where(sc > 1e-8, reg_c / sc.clamp_min(1e-8), torch.full_like(reg_c, 1.0 / M))

        u_r = torch.bmm(p, pi_c.unsqueeze(-1)).squeeze(-1)
        v_r = (pi_r * u_r).sum(dim=-1, keepdim=True)
        reg_r = (reg_r + (u_r - v_r)).clamp_min(0.0)

        u_c = -torch.bmm(pi_r.unsqueeze(1), p).squeeze(1)
        v_c = (pi_c * u_c).sum(dim=-1, keepdim=True)
        reg_c = (reg_c + (u_c - v_c)).clamp_min(0.0)

        w = float(t)
        sum_r.add_(pi_r, alpha=w)
        sum_c.add_(pi_c, alpha=w)

    row_strat = sum_r / sum_r.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    col_strat = sum_c / sum_c.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    eq_val = torch.bmm(row_strat.unsqueeze(1), torch.bmm(p, col_strat.unsqueeze(-1))).squeeze(-1).squeeze(-1)
    return row_strat, col_strat, eq_val
