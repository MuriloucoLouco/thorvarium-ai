"""
ThorStrat — Recurrent Long-Horizon Strategic Architecture for Thorvarium 2.

Key architectural differences from ThorNet (v7-v10):
  1. Cross-turn recurrent strategic memory (GRUCell, h_t in R^{d_model}) carried from Turn 1 -> T,
     empirically justified by Phase 0 Exp 3 (+3.12 pp opponent next-zone prediction on T4+).
  2. Residual gated injection of h_t into the pooled board representation (initialized near zero
     so warm-starting from ThorNet-v10 preserves ~1800 Elo micro-execution on iteration 0).
  3. Training-only 4-turn future auxiliary heads (aux_hp_4t, aux_alive_4t) predicting HP diff and
     ship survival 4 turns ahead (Phase 0 Exp 2: +50% stronger outcome signal than H=1).
  4. Designed for full-episode PPO (gamma=0.99, pure terminal +1/-1 reward, zero 1-turn 8x8 matrix).
"""
from __future__ import annotations

import json
import math
import os
import struct

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from thornet import (
    TOKENS,
    FEAT_DIM_V10,
    MOVE_BINS,
    TGT_BINS,
    LEAD_BINS,
    WEP_BINS,
    PLAN_BINS,
    EDGE_DIM_V10,
    compute_edge_features,
    TransformerBlockPreLN,
    hl_gauss_targets,
)


def hl_gauss_expected(v_logits: torch.Tensor) -> torch.Tensor:
    n_bins = v_logits.shape[-1]
    bw = 2.0 / n_bins
    centers = -1.0 + (torch.arange(n_bins, device=v_logits.device, dtype=v_logits.dtype) + 0.5) * bw
    probs = F.softmax(v_logits, dim=-1)
    return (probs * centers).sum(dim=-1)


class ThorStrat(nn.Module):
    def __init__(
        self,
        in_dim: int = FEAT_DIM_V10,
        d_model: int = 96,
        n_layers: int = 2,
        n_heads: int = 4,
        ff_dim: int = 256,
        coord_dim: int = 64,
        value_bins: int = 51,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.ff_dim = ff_dim
        self.coord_dim = coord_dim
        self.value_bins = value_bins

        # Entity encoder (shared layout with ThorNet-v10 for clean warm-start)
        self.in_proj = nn.Linear(in_dim, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        self.slot_emb = nn.Parameter(torch.randn(1, TOKENS, d_model) * 0.02)

        self.blocks = nn.ModuleList([
            TransformerBlockPreLN(d_model=d_model, n_heads=n_heads, ff_dim=ff_dim)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

        # Edge bias (12 physics channels -> per-layer per-head bias, matching ThorNet-v10)
        self.edge_fc1 = nn.Linear(EDGE_DIM_V10, 32)
        self.edge_fc2 = nn.Linear(32, n_layers * n_heads)

        # Cross-turn recurrent strategic memory (GRUCell + residual injection)
        self.strat_gru = nn.GRUCell(d_model, d_model)
        self.strat_proj = nn.Linear(d_model, d_model)
        # Initialize strat_proj to zeros so warm-start from v10 is exact at step 0
        nn.init.zeros_(self.strat_proj.weight)
        nn.init.zeros_(self.strat_proj.bias)

        # 8-intention strategic plan head conditioned on recurrent g_eff
        self.plan_head = nn.Linear(d_model, PLAN_BINS)
        self.plan_emb = nn.Embedding(PLAN_BINS, coord_dim)

        # Factored AR 3-ship action decoder
        self.move_emb = nn.Embedding(MOVE_BINS, coord_dim)
        self.tgt_emb = nn.Embedding(TGT_BINS, coord_dim)
        self.lead_emb = nn.Embedding(LEAD_BINS, coord_dim)
        self.wep_emb = nn.Embedding(WEP_BINS, coord_dim)

        self.ship_fuse = nn.Linear(d_model * 2 + coord_dim, d_model)
        self.move_head = nn.Linear(d_model, MOVE_BINS)
        self.tgt_head = nn.Linear(d_model, TGT_BINS)
        self.lead_head = nn.Linear(d_model, LEAD_BINS)
        self.wep_head = nn.Linear(d_model, WEP_BINS)

        # HL-Gauss 51-bin value head
        self.val_fc1 = nn.Linear(d_model, d_model)
        self.val_fc2 = nn.Linear(d_model, value_bins)

        # Training-only 4-turn horizon auxiliary heads (not exported to C++)
        self.aux_hp_4t = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.aux_alive_4t = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 6),
        )

    def init_hidden(self, batch_size: int, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.zeros((batch_size, self.d_model), device=device, dtype=dtype)

    def encode(self, obs: torch.Tensor, h_prev: torch.Tensor | None = None):
        """
        obs: [B, 12, 28]
        h_prev: [B, d_model] or None (defaults to zeros)
        Returns: (tok_enc [B, 12, D], g_eff [B, D], h_next [B, D], plan_logits [B, 8], v_logits [B, 51])
        """
        B = obs.shape[0]
        if h_prev is None:
            h_prev = self.init_hidden(B, device=obs.device, dtype=obs.dtype)

        x = F.gelu(self.in_norm(self.in_proj(obs))) + self.slot_emb
        ef = compute_edge_features(obs, v10_physics=True)
        eb = self.edge_fc2(F.gelu(self.edge_fc1(ef)))  # [B, 12, 12, L*H]
        edge_biases = eb.view(B, TOKENS, TOKENS, self.n_layers, self.n_heads).permute(3, 0, 4, 1, 2).contiguous()

        # Key-padding mask for inactive slots
        key_inactive = (obs[:, :, 0] <= 0.5)
        any_active = (~key_inactive).any(dim=-1, keepdim=True)
        key_mask = torch.where(any_active, key_inactive, torch.zeros_like(key_inactive))
        edge_biases = edge_biases + key_mask.to(edge_biases.dtype).view(1, B, 1, 1, TOKENS) * (-1e4)

        for l_idx, blk in enumerate(self.blocks):
            x = blk(x, attn_bias=edge_biases[l_idx])
        x = self.final_norm(x)

        active_w = obs[:, :, 0:1].clamp(0.0, 1.0)
        g_raw = (x * active_w).sum(dim=1) / active_w.sum(dim=1).clamp_min(1.0)  # [B, D]

        # Recurrent strategic memory update
        h_next = self.strat_gru(g_raw.float(), h_prev.float()).to(g_raw.dtype)
        g_eff = g_raw + self.strat_proj(h_next)

        plan_logits = self.plan_head(g_eff)
        v_logits = self.val_fc2(F.gelu(self.val_fc1(g_eff)))
        return x, g_eff, h_next, plan_logits, v_logits

    def value_from_logits(self, v_logits: torch.Tensor) -> torch.Tensor:
        return hl_gauss_expected(v_logits)

    def ship_logits(self, tok_enc: torch.Tensor, g_eff: torch.Tensor, s_idx: int, ctx: torch.Tensor):
        h = F.gelu(self.ship_fuse(torch.cat([tok_enc[:, s_idx], g_eff, ctx], dim=-1)))
        return self.move_head(h), self.tgt_head(h), self.lead_head(h), self.wep_head(h)

    def _masked_tgt_logits(self, tl: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        enemy_alive = obs[:, 3:6, 0] > 0.5  # [B, 3]
        any_alive = enemy_alive.any(dim=-1, keepdim=True)
        mask = torch.where(any_alive, enemy_alive, torch.ones_like(enemy_alive))
        return tl.masked_fill(~mask, -1e4)

    def sample_actions(self, obs: torch.Tensor, h_prev: torch.Tensor | None = None, temperature: float = 1.0, greedy: bool = False):
        """
        Samples (or greedily decodes) 3-ship actions + strategic plan, returning:
          acts: [B, 3, 4] (move, tgt, lead, wep)
          plan_idx: [B]
          logp: [B] (sum of log-probs over plan + alive ships' move/tgt/lead/wep)
          val: [B] (expected HL-Gauss value in [-1, 1])
          h_next: [B, D]
        """
        B = obs.shape[0]
        tok_enc, g_eff, h_next, plan_logits, v_logits = self.encode(obs, h_prev)
        val = self.value_from_logits(v_logits)

        inv_t = 1.0 / max(1e-4, temperature)
        pl_lp = F.log_softmax(plan_logits * inv_t, dim=-1)
        if greedy:
            plan_idx = plan_logits.argmax(dim=-1)
        else:
            plan_idx = torch.multinomial(pl_lp.exp(), 1).squeeze(-1)
        total_lp = pl_lp.gather(-1, plan_idx.unsqueeze(-1)).squeeze(-1)

        ctx = self.plan_emb(plan_idx)
        acts = torch.zeros((B, 3, 4), device=obs.device, dtype=torch.long)

        for s in range(3):
            ml, tl, ll, wl = self.ship_logits(tok_enc, g_eff, s, ctx)
            tl = self._masked_tgt_logits(tl, obs)
            alive = (obs[:, s, 0] > 0.5).float()

            m_lp = F.log_softmax(ml * inv_t, dim=-1)
            t_lp = F.log_softmax(tl * inv_t, dim=-1)
            l_lp = F.log_softmax(ll * inv_t, dim=-1)
            w_lp = F.log_softmax(wl * inv_t, dim=-1)

            if greedy:
                am = ml.argmax(dim=-1)
                at = tl.argmax(dim=-1)
                al = ll.argmax(dim=-1)
                aw = wl.argmax(dim=-1)
            else:
                am = torch.multinomial(m_lp.exp(), 1).squeeze(-1)
                at = torch.multinomial(t_lp.exp(), 1).squeeze(-1)
                al = torch.multinomial(l_lp.exp(), 1).squeeze(-1)
                aw = torch.multinomial(w_lp.exp(), 1).squeeze(-1)

            acts[:, s, 0] = am
            acts[:, s, 1] = at
            acts[:, s, 2] = al
            acts[:, s, 3] = aw

            step_lp = (
                m_lp.gather(-1, am.unsqueeze(-1)).squeeze(-1)
                + t_lp.gather(-1, at.unsqueeze(-1)).squeeze(-1)
                + l_lp.gather(-1, al.unsqueeze(-1)).squeeze(-1)
                + w_lp.gather(-1, aw.unsqueeze(-1)).squeeze(-1)
            )
            total_lp = total_lp + alive * step_lp
            ctx = ctx + alive.unsqueeze(-1) * (
                self.move_emb(am) + self.tgt_emb(at) + self.lead_emb(al) + self.wep_emb(aw)
            )

        return acts, plan_idx, total_lp, val, h_next

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        h_prev: torch.Tensor,
        acts: torch.Tensor,
        plan_idx: torch.Tensor,
        ref_net: "ThorStrat | None" = None,
    ):
        """
        Evaluates log-prob, entropy, HL-Gauss value logits, 4-turn aux predictions, and optional KL vs ref_net.
        obs: [B, 12, 28], h_prev: [B, D], acts: [B, 3, 4], plan_idx: [B]
        """
        tok_enc, g_eff, h_next, plan_logits, v_logits = self.encode(obs, h_prev)
        pl_lp = F.log_softmax(plan_logits, dim=-1)
        pl_p = pl_lp.exp()
        total_lp = pl_lp.gather(-1, plan_idx.unsqueeze(-1)).squeeze(-1)
        total_ent = -(pl_p * pl_lp).sum(dim=-1)

        kl_div = torch.zeros_like(total_lp)
        if ref_net is not None:
            with torch.no_grad():
                r_tok, r_g, _, r_pl, _ = ref_net.encode(obs, None)
                r_pl_lp = F.log_softmax(r_pl, dim=-1)
                r_ctx = ref_net.plan_emb(plan_idx)
            kl_div = kl_div + (pl_p * (pl_lp - r_pl_lp)).sum(dim=-1)

        ctx = self.plan_emb(plan_idx)
        for s in range(3):
            ml, tl, ll, wl = self.ship_logits(tok_enc, g_eff, s, ctx)
            tl = self._masked_tgt_logits(tl, obs)
            alive = (obs[:, s, 0] > 0.5).float()

            am, at, al, aw = acts[:, s, 0], acts[:, s, 1], acts[:, s, 2], acts[:, s, 3]
            m_lp, t_lp, l_lp, w_lp = (
                F.log_softmax(ml, dim=-1),
                F.log_softmax(tl, dim=-1),
                F.log_softmax(ll, dim=-1),
                F.log_softmax(wl, dim=-1),
            )
            step_lp = (
                m_lp.gather(-1, am.unsqueeze(-1)).squeeze(-1)
                + t_lp.gather(-1, at.unsqueeze(-1)).squeeze(-1)
                + l_lp.gather(-1, al.unsqueeze(-1)).squeeze(-1)
                + w_lp.gather(-1, aw.unsqueeze(-1)).squeeze(-1)
            )
            step_ent = (
                -(m_lp.exp() * m_lp).sum(dim=-1)
                - (t_lp.exp() * t_lp).sum(dim=-1)
                - (l_lp.exp() * l_lp).sum(dim=-1)
                - (w_lp.exp() * w_lp).sum(dim=-1)
            )
            total_lp = total_lp + alive * step_lp
            total_ent = total_ent + alive * step_ent

            if ref_net is not None:
                with torch.no_grad():
                    rml, rtl, rll, rwl = ref_net.ship_logits(r_tok, r_g, s, r_ctx)
                    rtl = ref_net._masked_tgt_logits(rtl, obs)
                    rm_lp = F.log_softmax(rml, dim=-1)
                    rt_lp = F.log_softmax(rtl, dim=-1)
                    rl_lp = F.log_softmax(rll, dim=-1)
                    rw_lp = F.log_softmax(rwl, dim=-1)
                    r_ctx = r_ctx + alive.unsqueeze(-1) * (
                        ref_net.move_emb(am) + ref_net.tgt_emb(at) + ref_net.lead_emb(al) + ref_net.wep_emb(aw)
                    )
                step_kl = (
                    (m_lp.exp() * (m_lp - rm_lp)).sum(dim=-1)
                    + (t_lp.exp() * (t_lp - rt_lp)).sum(dim=-1)
                    + (l_lp.exp() * (l_lp - rl_lp)).sum(dim=-1)
                    + (w_lp.exp() * (w_lp - rw_lp)).sum(dim=-1)
                )
                kl_div = kl_div + alive * step_kl

            ctx = ctx + alive.unsqueeze(-1) * (
                self.move_emb(am) + self.tgt_emb(at) + self.lead_emb(al) + self.wep_emb(aw)
            )

        aux_hp = torch.tanh(self.aux_hp_4t(g_eff).squeeze(-1))
        aux_alive = self.aux_alive_4t(g_eff)
        return total_lp, total_ent, v_logits, aux_hp, aux_alive, kl_div, h_next

    def load_warmstart_from_v10_bin(self, v10_json_path: str):
        """Loads all shared encoder/edge/plan/AR/value weights from an exported ThorNet-v10 binary."""
        with open(v10_json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        bin_path = os.path.join(os.path.dirname(os.path.abspath(v10_json_path)), meta["bin_file"])
        raw = np.fromfile(bin_path, dtype=np.float32)
        off = 0

        def take(tensor: torch.Tensor):
            nonlocal off
            n = tensor.numel()
            arr = torch.from_numpy(raw[off : off + n].copy()).view_as(tensor)
            tensor.copy_(arr)
            off += n

        with torch.no_grad():
            take(self.slot_emb)
            take(self.in_proj.weight); take(self.in_proj.bias)
            take(self.in_norm.weight); take(self.in_norm.bias)
            for blk in self.blocks:
                take(blk.norm1.weight); take(blk.norm1.bias)
                take(blk.qkv.weight); take(blk.qkv.bias)
                take(blk.proj.weight); take(blk.proj.bias)
                take(blk.norm2.weight); take(blk.norm2.bias)
                take(blk.fc1.weight); take(blk.fc1.bias)
                take(blk.fc2.weight); take(blk.fc2.bias)
            take(self.final_norm.weight); take(self.final_norm.bias)
            take(self.move_emb.weight); take(self.tgt_emb.weight)
            take(self.lead_emb.weight); take(self.wep_emb.weight)
            take(self.ship_fuse.weight); take(self.ship_fuse.bias)
            take(self.move_head.weight); take(self.move_head.bias)
            take(self.tgt_head.weight); take(self.tgt_head.bias)
            take(self.lead_head.weight); take(self.lead_head.bias)
            take(self.wep_head.weight); take(self.wep_head.bias)
            take(self.val_fc1.weight); take(self.val_fc1.bias)
            take(self.val_fc2.weight); take(self.val_fc2.bias)
            take(self.edge_fc1.weight); take(self.edge_fc1.bias)
            take(self.edge_fc2.weight); take(self.edge_fc2.bias)
            take(self.plan_head.weight); take(self.plan_head.bias)
            take(self.plan_emb.weight)
            # Keep strat_proj zeroed so step 0 behavior == exact ThorNet-v10!
            self.strat_proj.weight.zero_()
            self.strat_proj.bias.zero_()
        assert off == raw.size, f"Warmstart size mismatch: consumed {off} vs {raw.size}"

    def export_binary(self, json_path: str, meta: dict | None = None) -> int:
        """Exports flat float32 weights matching C++17 ThorStratCPP::load()."""
        os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
        bin_path = os.path.splitext(json_path)[0] + ".bin"
        tensors = [
            self.slot_emb,
            self.in_proj.weight, self.in_proj.bias,
            self.in_norm.weight, self.in_norm.bias,
        ]
        for blk in self.blocks:
            tensors.extend([
                blk.norm1.weight, blk.norm1.bias,
                blk.qkv.weight, blk.qkv.bias,
                blk.proj.weight, blk.proj.bias,
                blk.norm2.weight, blk.norm2.bias,
                blk.fc1.weight, blk.fc1.bias,
                blk.fc2.weight, blk.fc2.bias,
            ])
        tensors.extend([
            self.final_norm.weight, self.final_norm.bias,
            self.move_emb.weight, self.tgt_emb.weight,
            self.lead_emb.weight, self.wep_emb.weight,
            self.ship_fuse.weight, self.ship_fuse.bias,
            self.move_head.weight, self.move_head.bias,
            self.tgt_head.weight, self.tgt_head.bias,
            self.lead_head.weight, self.lead_head.bias,
            self.wep_head.weight, self.wep_head.bias,
            self.val_fc1.weight, self.val_fc1.bias,
            self.val_fc2.weight, self.val_fc2.bias,
            self.edge_fc1.weight, self.edge_fc1.bias,
            self.edge_fc2.weight, self.edge_fc2.bias,
            self.plan_head.weight, self.plan_head.bias,
            self.plan_emb.weight,
            # Recurrent strategic memory block (appended cleanly at end)
            self.strat_gru.weight_ih, self.strat_gru.bias_ih,
            self.strat_gru.weight_hh, self.strat_gru.bias_hh,
            self.strat_proj.weight, self.strat_proj.bias,
        ])
        flat = np.concatenate([t.detach().float().cpu().numpy().ravel() for t in tensors]).astype(np.float32)
        flat.tofile(bin_path)
        payload = {
            "arch": "thorstrat",
            "version": 1,
            "bin_file": os.path.basename(bin_path),
            "param_count": int(flat.size),
            "cfg": {
                "in_dim": self.in_dim,
                "d_model": self.d_model,
                "n_layers": self.n_layers,
                "n_heads": self.n_heads,
                "ff_dim": self.ff_dim,
                "coord_dim": self.coord_dim,
                "value_bins": self.value_bins,
                "plan_bins": PLAN_BINS,
            },
            "meta": meta or {},
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return int(flat.size)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    net = ThorStrat()
    v10_p = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "thornet_v10_fast.json"))
    if os.path.exists(v10_p):
        net.load_warmstart_from_v10_bin(v10_p)
        print(f"Warmstarted ThorStrat from {v10_p} OK!")
    x = torch.zeros((2, TOKENS, FEAT_DIM_V10))
    x[:, :6, 0] = 1.0
    acts, pl, lp, v, h1 = net.sample_actions(x)
    print(f"Forward OK: acts={tuple(acts.shape)} plan={tuple(pl.shape)} val={v.tolist()} h_next={tuple(h1.shape)}")
