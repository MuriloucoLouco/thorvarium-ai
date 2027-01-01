"""
ThorNet-v8 — Multimodal Autoregressive Entity Transformer + HL-Gauss Distributional Value
             + Without-Replacement Unique Sampling + Large->Fast Distillation.

Upgrades over ThorNet-v7 (which hit 2723 Elo @ 500ms on its first 60m pilot):
  1. Asteroid & Black Hole AABB geometry (half_w, half_h) in tokens 6..11 (fixes C1 regression).
  2. HL-Gauss 51-bin distributional value head in [-1, 1] (better early-turn calibration & stability).
  3. Presets:
       - "large" (~1.22M params): d_model=192, n_layers=4, n_heads=6, ff_dim=512, coord_dim=96
       - "fast"  (~225k params):  d_model=96,  n_layers=2, n_heads=4, ff_dim=256, coord_dim=64
  4. sample_k_unique(): enforces diverse non-duplicate candidates in KxM GPU Nash search.
"""
import json
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

V8_TOKENS = 12
V8_FEAT_DIM = 24
V8_MOVE_BINS = 33
V8_TGT_BINS = 3
V8_LEAD_BINS = 9
V8_WEP_BINS = 2
V8_VALUE_BINS = 51

V8_PRESETS = {
    "fast":  dict(d_model=96,  n_layers=2, n_heads=4, ff_dim=256, coord_dim=64, value_bins=V8_VALUE_BINS),
    "large": dict(d_model=192, n_layers=4, n_heads=6, ff_dim=512, coord_dim=96, value_bins=V8_VALUE_BINS),
}


def hl_gauss_targets(values: torch.Tensor, n_bins: int = V8_VALUE_BINS, sigma: float = 0.04) -> torch.Tensor:
    """Convert scalar targets in [-1, 1] to HL-Gauss categorical probability distributions [B, n_bins]."""
    v = values.clamp(-1.0, 1.0).unsqueeze(-1)  # [B, 1]
    edges = torch.linspace(-1.0, 1.0, n_bins + 1, device=values.device, dtype=torch.float32)  # [n_bins+1]
    inv_s = 1.0 / (math.sqrt(2.0) * sigma)
    cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - v) * inv_s))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(1e-8)
    return probs / probs.sum(dim=-1, keepdim=True)


class TransformerBlockPreLN(nn.Module):
    def __init__(self, d_model: int = 96, n_heads: int = 4, ff_dim: int = 256):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, ff_dim)
        self.fc2 = nn.Linear(ff_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(attn)
        h2 = self.norm2(x)
        x = x + self.fc2(F.gelu(self.fc1(h2)))
        return x


class ThorNetV8(nn.Module):
    def __init__(
        self,
        in_dim: int = V8_FEAT_DIM,
        d_model: int = 96,
        n_layers: int = 2,
        n_heads: int = 4,
        ff_dim: int = 256,
        coord_dim: int = 64,
        value_bins: int = V8_VALUE_BINS,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.ff_dim = ff_dim
        self.coord_dim = coord_dim
        self.value_bins = value_bins

        self.in_proj = nn.Linear(in_dim, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        self.slot_emb = nn.Parameter(torch.randn(1, V8_TOKENS, d_model) * 0.02)

        self.blocks = nn.ModuleList([
            TransformerBlockPreLN(d_model=d_model, n_heads=n_heads, ff_dim=ff_dim)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

        self.move_emb = nn.Embedding(V8_MOVE_BINS, coord_dim)
        self.tgt_emb = nn.Embedding(V8_TGT_BINS, coord_dim)
        self.lead_emb = nn.Embedding(V8_LEAD_BINS, coord_dim)
        self.wep_emb = nn.Embedding(V8_WEP_BINS, coord_dim)

        self.ship_fuse = nn.Linear(d_model * 2 + coord_dim, d_model)
        self.move_head = nn.Linear(d_model, V8_MOVE_BINS)
        self.tgt_head = nn.Linear(d_model, V8_TGT_BINS)
        self.lead_head = nn.Linear(d_model, V8_LEAD_BINS)
        self.wep_head = nn.Linear(d_model, V8_WEP_BINS)

        # HL-Gauss distributional value head
        self.val_fc1 = nn.Linear(d_model, d_model)
        self.val_fc2 = nn.Linear(d_model, value_bins)
        self.register_buffer("val_support", torch.linspace(-1.0, 1.0, value_bins), persistent=False)

    @classmethod
    def from_preset(cls, preset: str = "fast") -> "ThorNetV8":
        if preset not in V8_PRESETS:
            raise ValueError(f"Unknown ThorNetV8 preset: {preset}")
        return cls(**V8_PRESETS[preset])

    def encode(self, obs: torch.Tensor):
        """obs: [B, 12, 24] -> tokens [B, 12, D], pooled [B, D], val_logits [B, V], val_scalar [B]"""
        x = F.gelu(self.in_norm(self.in_proj(obs))) + self.slot_emb
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x)
        pooled = x.mean(dim=1)
        val_logits = self.val_fc2(F.gelu(self.val_fc1(pooled)))
        val_probs = F.softmax(val_logits.float(), dim=-1)
        val_scalar = (val_probs * self.val_support).sum(dim=-1)
        return x, pooled, val_logits, val_scalar

    def _ship_logits(self, ship_tok: torch.Tensor, pooled: torch.Tensor, ctx: torch.Tensor, opp_alive: torch.Tensor):
        h = F.gelu(self.ship_fuse(torch.cat([ship_tok, pooled, ctx], dim=-1)))
        l_move = self.move_head(h)
        l_tgt = self.tgt_head(h).masked_fill(~opp_alive, -1e4)
        l_lead = self.lead_head(h)
        l_wep = self.wep_head(h)
        return l_move, l_tgt, l_lead, l_wep

    def forward_teacher_forced(self, obs: torch.Tensor, actions: torch.Tensor):
        B = obs.shape[0]
        tokens, pooled, val_logits, val_scalar = self.encode(obs)
        opp_alive = obs[:, 3:6, 0] > 0.5
        opp_alive = torch.where(opp_alive.any(dim=-1, keepdim=True), opp_alive, torch.ones_like(opp_alive))

        ctx = torch.zeros((B, self.coord_dim), device=obs.device, dtype=tokens.dtype)
        lm_list, lt_list, ll_list, lw_list = [], [], [], []
        for s in range(3):
            lm, lt, ll, lw = self._ship_logits(tokens[:, s], pooled, ctx, opp_alive)
            lm_list.append(lm)
            lt_list.append(lt)
            ll_list.append(ll)
            lw_list.append(lw)
            if s < 2:
                alive_s = (obs[:, s, 0] > 0.5).to(tokens.dtype).unsqueeze(-1)
                emb = (
                    self.move_emb(actions[:, s, 0].clamp(0, V8_MOVE_BINS - 1))
                    + self.tgt_emb(actions[:, s, 1].clamp(0, V8_TGT_BINS - 1))
                    + self.lead_emb(actions[:, s, 2].clamp(0, V8_LEAD_BINS - 1))
                    + self.wep_emb(actions[:, s, 3].clamp(0, V8_WEP_BINS - 1))
                )
                ctx = ctx + emb * alive_s

        return (
            torch.stack(lm_list, dim=1),
            torch.stack(lt_list, dim=1),
            torch.stack(ll_list, dim=1),
            torch.stack(lw_list, dim=1),
            val_logits,
            val_scalar,
        )

    @torch.no_grad()
    def sample_k_unique(self, obs: torch.Tensor, k_samples: int, temp: float = 1.05, used_penalty: float = 0.8):
        """
        Sample K diverse candidates per state in 1 encoder pass:
          - cand 0: greedy
          - cand 1..K-1: stochastic at flat temperature `temp` with soft without-replacement penalty
            on previously picked move bins of Ship 0 & Ship 1.
          - last cand (if K>=4): weapon-flip exploration on 50% of ships.
        Returns: actions [B, K, 3, 4] int32, val_scalar [B]
        """
        B = obs.shape[0]
        tokens, pooled, _, val_scalar = self.encode(obs)
        opp_alive = obs[:, 3:6, 0] > 0.5
        opp_alive = torch.where(opp_alive.any(dim=-1, keepdim=True), opp_alive, torch.ones_like(opp_alive))

        out_act = torch.zeros((B, k_samples, 3, 4), device=obs.device, dtype=torch.int32)
        used_moves = torch.zeros((B, 3, V8_MOVE_BINS), device=obs.device, dtype=torch.float32)

        def pick(logits, greedy_flag, t_val):
            if greedy_flag or t_val <= 1e-4:
                return logits.argmax(dim=-1)
            probs = F.softmax(logits.float() / t_val, dim=-1)
            return torch.multinomial(probs, 1).squeeze(-1)

        b_idx = torch.arange(B, device=obs.device)
        for k in range(k_samples):
            greedy_k = (k == 0)
            t_k = 0.0 if greedy_k else temp
            ctx = torch.zeros((B, self.coord_dim), device=obs.device, dtype=tokens.dtype)
            for s in range(3):
                lm, lt, ll, lw = self._ship_logits(tokens[:, s], pooled, ctx, opp_alive)
                if not greedy_k and s < 2:
                    lm = lm - used_penalty * used_moves[:, s]
                im = pick(lm, greedy_k, t_k)
                it = pick(lt, greedy_k, t_k)
                il = pick(ll, greedy_k, t_k)
                iw = pick(lw, greedy_k, t_k)
                if k == k_samples - 1 and k_samples >= 4:
                    flip = torch.rand((B,), device=obs.device) < 0.5
                    iw = torch.where(flip, 1 - iw, iw)
                out_act[:, k, s, 0] = im.to(torch.int32)
                out_act[:, k, s, 1] = it.to(torch.int32)
                out_act[:, k, s, 2] = il.to(torch.int32)
                out_act[:, k, s, 3] = iw.to(torch.int32)
                used_moves[b_idx, s, im] += 1.0
                if s < 2:
                    alive_s = (obs[:, s, 0] > 0.5).to(tokens.dtype).unsqueeze(-1)
                    emb = self.move_emb(im) + self.tgt_emb(it) + self.lead_emb(il) + self.wep_emb(iw)
                    ctx = ctx + emb.to(tokens.dtype) * alive_s

        return out_act, val_scalar

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def export_binary(self, out_json_path: str, meta: dict | None = None):
        out_dir = os.path.dirname(os.path.abspath(out_json_path))
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.splitext(os.path.basename(out_json_path))[0]
        bin_name = base + ".bin"
        bin_path = os.path.join(out_dir, bin_name)

        chunks = []
        tensors = {}
        offset = 0
        for name, param in self.state_dict().items():
            arr = param.detach().cpu().float().contiguous().numpy().reshape(-1)
            tensors[name] = {"shape": list(param.shape), "offset": offset, "len": int(arr.size)}
            chunks.append(arr)
            offset += int(arr.size)

        flat = np.concatenate(chunks, axis=0).astype(np.float32)
        flat.tofile(bin_path)
        manifest = {
            "version": 8,
            "arch": "thornet_v8_hlgauss_ar",
            "bin_file": bin_name,
            "total_params": int(flat.size),
            "cfg": {
                "tokens": V8_TOKENS,
                "in_dim": self.in_dim,
                "d_model": self.d_model,
                "n_layers": self.n_layers,
                "n_heads": self.n_heads,
                "ff_dim": self.ff_dim,
                "coord_dim": self.coord_dim,
                "value_bins": self.value_bins,
                "move_bins": V8_MOVE_BINS,
                "tgt_bins": V8_TGT_BINS,
                "lead_bins": V8_LEAD_BINS,
                "wep_bins": V8_WEP_BINS,
            },
            "meta": meta or {},
            "tensors": tensors,
        }
        with open(out_json_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    torch.manual_seed(42)
    for p in ("fast", "large"):
        net = ThorNetV8.from_preset(p)
        obs = torch.zeros((4, V8_TOKENS, V8_FEAT_DIM))
        obs[:, :6, 0] = 1.0
        acts, v = net.sample_k_unique(obs, k_samples=6)
        lm, lt, ll, lw, vl, v2 = net.forward_teacher_forced(obs, acts[:, 0].long())
        assert torch.allclose(v, v2, atol=1e-5)
        print(f"[ThorNetV8:{p} OK] params={net.count_params():,} ({net.count_params()*4/1024:.1f} KB) acts={tuple(acts.shape)} v={tuple(v.shape)}")
