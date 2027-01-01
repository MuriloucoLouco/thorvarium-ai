"""
Unified ThorNet architecture (supports both v7 scalar-tanh value and v8 HL-Gauss 51-bin value).

Architecture:
  - Input:  [B, 12, 24] entity tokens (3 own ships + 3 enemy ships + 5 asteroids + 1 black hole)
  - Trunk:  Linear(24 -> D) + LayerNorm + GELU + slot_emb -> N x Pre-LN Multi-Head Self-Attention
  - Policy: Autoregressive 3-ship decoder (Ship 0 -> Ship 1 -> Ship 2) with cumulative context ctx:
              move (33 polar bins), target (3 HP-sorted enemies), lead (9 radial 85px offsets), weapon (2)
  - Value:  Scalar tanh (value_bins == 1, v7) OR HL-Gauss categorical distribution (value_bins == 51, v8)
"""
import json
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TOKENS = 12
FEAT_DIM = 24
MOVE_BINS = 33
TGT_BINS = 3
LEAD_BINS = 9
WEP_BINS = 2

PRESETS = {
    "fast":  dict(d_model=96,  n_layers=2, n_heads=4, ff_dim=256, coord_dim=64),
    "large": dict(d_model=192, n_layers=4, n_heads=6, ff_dim=512, coord_dim=96),
}


def hl_gauss_targets(values: torch.Tensor, n_bins: int = 51, sigma: float = 0.04) -> torch.Tensor:
    """Convert scalar targets in [-1, 1] to HL-Gauss categorical distributions [B, n_bins]."""
    v = values.clamp(-1.0, 1.0).unsqueeze(-1)
    edges = torch.linspace(-1.0, 1.0, n_bins + 1, device=values.device, dtype=torch.float32)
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
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class ThorNet(nn.Module):
    def __init__(
        self,
        in_dim: int = FEAT_DIM,
        d_model: int = 96,
        n_layers: int = 2,
        n_heads: int = 4,
        ff_dim: int = 256,
        coord_dim: int = 64,
        value_bins: int = 51,
        version: int = 8,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.ff_dim = ff_dim
        self.coord_dim = coord_dim
        self.value_bins = value_bins
        self.version = version

        self.in_proj = nn.Linear(in_dim, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        self.slot_emb = nn.Parameter(torch.randn(1, TOKENS, d_model) * 0.02)

        self.blocks = nn.ModuleList([
            TransformerBlockPreLN(d_model=d_model, n_heads=n_heads, ff_dim=ff_dim)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

        self.move_emb = nn.Embedding(MOVE_BINS, coord_dim)
        self.tgt_emb = nn.Embedding(TGT_BINS, coord_dim)
        self.lead_emb = nn.Embedding(LEAD_BINS, coord_dim)
        self.wep_emb = nn.Embedding(WEP_BINS, coord_dim)

        self.ship_fuse = nn.Linear(d_model * 2 + coord_dim, d_model)
        self.move_head = nn.Linear(d_model, MOVE_BINS)
        self.tgt_head = nn.Linear(d_model, TGT_BINS)
        self.lead_head = nn.Linear(d_model, LEAD_BINS)
        self.wep_head = nn.Linear(d_model, WEP_BINS)

        self.val_fc1 = nn.Linear(d_model, d_model)
        self.val_fc2 = nn.Linear(d_model, value_bins)
        if value_bins > 1:
            self.register_buffer("val_support", torch.linspace(-1.0, 1.0, value_bins), persistent=False)

    @classmethod
    def from_preset(cls, preset: str = "fast", version: int = 8) -> "ThorNet":
        if preset not in PRESETS:
            raise ValueError(f"Unknown ThorNet preset: {preset}")
        vb = 1 if version == 7 else 51
        return cls(**PRESETS[preset], value_bins=vb, version=version)

    @classmethod
    def load_from_export(cls, json_path: str) -> "ThorNet":
        with open(json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        bin_path = os.path.join(os.path.dirname(os.path.abspath(json_path)), meta["bin_file"])
        flat = np.fromfile(bin_path, dtype=np.float32)
        c = meta["cfg"]
        ver = int(meta.get("version", 7))
        vb = int(c.get("value_bins", 1 if ver == 7 else 51))
        net = cls(
            in_dim=c["in_dim"], d_model=c["d_model"], n_layers=c["n_layers"],
            n_heads=c["n_heads"], ff_dim=c["ff_dim"], coord_dim=c["coord_dim"],
            value_bins=vb, version=ver,
        ).eval()
        sd = {}
        for name, info in meta["tensors"].items():
            off, ln, shape = info["offset"], info["len"], info["shape"]
            sd[name] = torch.from_numpy(flat[off:off + ln].copy()).view(*shape)
        net.load_state_dict(sd, strict=True)
        return net

    def encode(self, obs: torch.Tensor):
        x = F.gelu(self.in_norm(self.in_proj(obs))) + self.slot_emb
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x)
        pooled = x.mean(dim=1)
        val_logits = self.val_fc2(F.gelu(self.val_fc1(pooled)))
        if self.value_bins == 1:
            val_scalar = torch.tanh(val_logits).squeeze(-1)
        else:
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
            lm_list.append(lm); lt_list.append(lt); ll_list.append(ll); lw_list.append(lw)
            if s < 2:
                alive_s = (obs[:, s, 0] > 0.5).to(tokens.dtype).unsqueeze(-1)
                emb = (
                    self.move_emb(actions[:, s, 0].clamp(0, MOVE_BINS - 1))
                    + self.tgt_emb(actions[:, s, 1].clamp(0, TGT_BINS - 1))
                    + self.lead_emb(actions[:, s, 2].clamp(0, LEAD_BINS - 1))
                    + self.wep_emb(actions[:, s, 3].clamp(0, WEP_BINS - 1))
                )
                ctx = ctx + emb * alive_s

        return (
            torch.stack(lm_list, dim=1), torch.stack(lt_list, dim=1),
            torch.stack(ll_list, dim=1), torch.stack(lw_list, dim=1),
            val_logits, val_scalar,
        )

    @torch.no_grad()
    def sample_k_unique(self, obs: torch.Tensor, k_samples: int, temp: float = 1.05, used_penalty: float = 0.8):
        B = obs.shape[0]
        tokens, pooled, _, val_scalar = self.encode(obs)
        opp_alive = obs[:, 3:6, 0] > 0.5
        opp_alive = torch.where(opp_alive.any(dim=-1, keepdim=True), opp_alive, torch.ones_like(opp_alive))

        out_act = torch.zeros((B, k_samples, 3, 4), device=obs.device, dtype=torch.int32)
        used_moves = torch.zeros((B, 3, MOVE_BINS), device=obs.device, dtype=torch.float32)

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
                if not greedy_k and s < 2 and used_penalty > 0.0:
                    lm = lm - used_penalty * used_moves[:, s]
                im, it, il, iw = pick(lm, greedy_k, t_k), pick(lt, greedy_k, t_k), pick(ll, greedy_k, t_k), pick(lw, greedy_k, t_k)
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

        chunks, tensors, offset = [], {}, 0
        for name, param in self.state_dict().items():
            arr = param.detach().cpu().float().contiguous().numpy().reshape(-1)
            tensors[name] = {"shape": list(param.shape), "offset": offset, "len": int(arr.size)}
            chunks.append(arr)
            offset += int(arr.size)

        flat = np.concatenate(chunks, axis=0).astype(np.float32)
        flat.tofile(bin_path)
        manifest = {
            "version": self.version,
            "arch": "thornet_v8_hlgauss_ar" if self.version >= 8 else "thornet_v7_multimodal_ar",
            "bin_file": bin_name,
            "total_params": int(flat.size),
            "cfg": {
                "tokens": TOKENS, "in_dim": self.in_dim, "d_model": self.d_model,
                "n_layers": self.n_layers, "n_heads": self.n_heads, "ff_dim": self.ff_dim,
                "coord_dim": self.coord_dim, "value_bins": self.value_bins,
                "move_bins": MOVE_BINS, "tgt_bins": TGT_BINS,
                "lead_bins": LEAD_BINS, "wep_bins": WEP_BINS,
            },
            "meta": meta or {},
            "tensors": tensors,
        }
        with open(out_json_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
