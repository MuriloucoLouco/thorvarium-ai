"""
Unified ThorNet architecture supporting:
  - v7:  Entity Transformer (12x24) + Autoregressive 3-ship multimodal policy + scalar tanh value
  - v8:  + HL-Gauss 51-bin value distribution + C1 asteroid AABB geometry
  - v9:  + Pairwise Edge-Biased Relational Attention (12x12x10 geometry & k>=1 asteroid LOS),
         masked active-token pooling, medium preset, and training-only KataGo auxiliary heads
  - v10: + 12x28 inputs (side, is_ship3, ship3_alive, edge_dist, k>=1 asteroid cover fix),
         key-padding attention mask (no wasted attention on empty tokens),
         12-channel Physics Edge-Biased Attention (exact Nash EXPO_T damage + pincer angle),
         8-intention Strategic Plan Head conditioning the 3-ship AR decoder,
         and aligned HL-Gauss bin centers (sigma = 0.75 * bin_width).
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
FEAT_DIM_V10 = 28
EDGE_DIM_V9 = 10
EDGE_DIM_V10 = 12
EDGE_HID = 32
PLAN_BINS = 8
MOVE_BINS = 33
TGT_BINS = 3
LEAD_BINS = 9
WEP_BINS = 2

ARENA_HW = 310.0  # ARENA_WIDTH / 2 (620 / 2)
ARENA_HH = 235.0  # ARENA_HEIGHT / 2 (470 / 2)
ARENA_DIAG = 778.0
GRENADE_RADIUS = 70.0
EMP_RADIUS = 110.0

PRESETS = {
    "fast":   dict(d_model=96,  n_layers=2, n_heads=4, ff_dim=256, coord_dim=64),
    "medium": dict(d_model=144, n_layers=3, n_heads=6, ff_dim=384, coord_dim=80),
    "large":  dict(d_model=192, n_layers=4, n_heads=6, ff_dim=512, coord_dim=96),
}

# Static 12x12 relation-type matrix: +1 ally-ally / enemy-enemy, -1 ally-enemy, 0 obstacle
_REL_MAT = torch.zeros((TOKENS, TOKENS), dtype=torch.float32)
_REL_MAT[0:3, 0:3] = 1.0
_REL_MAT[3:6, 3:6] = 1.0
_REL_MAT[0:3, 3:6] = -1.0
_REL_MAT[3:6, 0:3] = -1.0

# Exact Nash damage per shot [weapon 0..8][target_model 0..5][dist 40..520 step 40] (matches engine/native/core/expo_table.hpp)
_EXPO_T_NP = np.zeros((9, 6, 13), dtype=np.float32)
_EXPO_T_NP[1] = [
    [0]*13,
    [10.6, 9.1, 9.1, 5.4, 8.1, 1.5, 0.0, 0.0, 4.8, 6.8, 9.7, 10.1, 6.7],
    [11.0, 9.6, 10.0, 8.2, 5.0, 3.0, 0.0, 6.0, 5.3, 5.3, 9.7, 11.0, 10.6],
    [14.1, 12.8, 12.8, 13.1, 9.7, 15.2, 15.7, 16.3, 16.7, 16.9, 16.5, 16.6, 14.2],
    [15.6, 14.6, 13.8, 9.6, 17.0, 15.8, 14.6, 11.0, 16.6, 15.2, 17.4, 18.4, 15.9],
    [31.7, 28.3, 29.8, 33.9, 34.9, 34.3, 33.2, 32.8, 33.3, 32.9, 33.1, 32.3, 31.8],
]
_EXPO_T_NP[2] = [
    [0]*13,
    [300.0, 99.9, 57.5, 40.9, 31.9, 13.0, 13.2, 0.0, 26.1, 24.4, 22.8, 10.4, 0.0],
    [300.0, 125.0, 75.0, 44.4, 36.7, 24.1, 30.1, 31.8, 30.0, 28.0, 26.9, 27.4, 13.1],
    [300.0, 150.0, 100.0, 71.2, 53.2, 55.0, 45.8, 40.2, 39.1, 36.4, 33.7, 32.7, 26.2],
    [300.0, 262.4, 137.5, 93.7, 87.5, 77.5, 63.8, 55.0, 51.4, 46.2, 41.7, 42.7, 33.3],
    [300.0, 300.0, 300.0, 150.0, 150.0, 125.0, 112.5, 93.7, 87.5, 87.5, 87.5, 67.5, 52.5],
]
_EXPO_T_NP[3] = [
    [0]*13,
    [112.5, 37.5, 27.1, 21.1, 17.2, 16.4, 15.5, 6.7, 0.0, 0.0, 0.0, 0.0, 0.0],
    [120.9, 53.5, 32.1, 25.9, 22.1, 18.1, 20.4, 21.1, 18.2, 0.0, 0.0, 0.0, 0.0],
    [179.0, 70.0, 46.8, 30.8, 25.6, 25.0, 22.5, 21.2, 21.8, 18.7, 0.0, 0.0, 0.0],
    [184.4, 91.6, 54.2, 42.7, 36.7, 31.9, 27.2, 24.6, 23.4, 20.8, 20.1, 8.3, 0.0],
    [212.6, 105.0, 76.7, 59.7, 46.4, 39.8, 37.3, 29.2, 29.1, 26.4, 24.9, 22.5, 17.5],
]
_EXPO_T_NP[8] = [
    [0]*13,
    [43.1, 29.4, 24.6, 23.2, 21.0, 19.9, 18.7, 17.9, 17.8, 17.5, 17.9, 18.0, 18.1],
    [51.7, 32.1, 27.7, 27.3, 25.1, 23.2, 23.6, 21.9, 21.4, 22.1, 21.4, 20.9, 20.8],
    [58.1, 37.6, 32.0, 30.8, 28.8, 27.9, 27.0, 26.5, 26.4, 26.5, 26.4, 25.9, 25.6],
    [62.4, 48.6, 40.6, 39.7, 40.2, 37.8, 37.6, 36.7, 36.3, 36.1, 35.4, 35.9, 36.1],
    [99.9, 66.6, 66.7, 65.1, 63.1, 62.2, 61.7, 61.3, 60.0, 60.4, 60.1, 59.8, 59.3],
]
_EXPO_T = torch.from_numpy(_EXPO_T_NP)


def hl_gauss_targets(values: torch.Tensor, n_bins: int = 51, sigma: float | None = None) -> torch.Tensor:
    """Convert scalar targets in [-1, 1] to HL-Gauss categorical distributions [B, n_bins]."""
    if sigma is None:
        sigma = 0.75 * (2.0 / n_bins)
    v = values.clamp(-1.0, 1.0).unsqueeze(-1)
    edges = torch.linspace(-1.0, 1.0, n_bins + 1, device=values.device, dtype=torch.float32)
    inv_s = 1.0 / (math.sqrt(2.0) * sigma)
    cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - v) * inv_s))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(1e-8)
    return probs / probs.sum(dim=-1, keepdim=True)


def compute_edge_features(obs: torch.Tensor, v10_physics: bool = False) -> torch.Tensor:
    """
    Compute pairwise 12x12x(10|12) relational geometry & Nash physics tensor directly from obs.
    Matches V7NetCPP::compute_edge_features in engine/native/nn/thornet_cpp.hpp exactly.
    """
    B = obs.shape[0]
    device = obs.device
    active = (obs[:, :, 0] > 0.5).float()  # [B, 12]
    both_active = active.unsqueeze(2) * active.unsqueeze(1)  # [B, 12, 12]

    x_px = obs[:, :, 5] * ARENA_HW  # [B, 12]
    y_px = obs[:, :, 6] * ARENA_HH  # [B, 12]

    dx_px = x_px.unsqueeze(1) - x_px.unsqueeze(2)  # [B, 12, 12]: j - i
    dy_px = y_px.unsqueeze(1) - y_px.unsqueeze(2)  # [B, 12, 12]: j - i
    dist_px = torch.sqrt(dx_px * dx_px + dy_px * dy_px + 1e-8)

    dx_n = (dx_px / (2.0 * ARENA_HW)) * both_active
    dy_n = (dy_px / (2.0 * ARENA_HH)) * both_active
    dist_n = (dist_px / ARENA_DIAG) * both_active
    inv_d = torch.where(dist_px > 1e-3, 1.0 / dist_px, torch.zeros_like(dist_px))
    cos_th = (dx_px * inv_d) * both_active
    sin_th = (dy_px * inv_d) * both_active

    in_gren = ((dist_px <= GRENADE_RADIUS).float()) * both_active
    in_emp = ((dist_px <= EMP_RADIUS).float()) * both_active
    rel = _REL_MAT.to(device=device, dtype=obs.dtype).unsqueeze(0).expand(B, -1, -1) * both_active

    # Exact segment-AABB intersection against colliding asteroids k=1..4 (tokens 7..10; token 6 is ast0)
    los_blocked = torch.zeros((B, TOKENS, TOKENS), device=device, dtype=obs.dtype)
    ast_act = active[:, 7:11]  # [B, 4]
    if ast_act.any():
        ax = x_px[:, 7:11]
        ay = y_px[:, 7:11]
        ahw = obs[:, 7:11, 3] * ARENA_HW + 6.0
        ahh = obs[:, 7:11, 4] * ARENA_HH + 6.0
        xmin = (ax - ahw).view(B, 1, 1, 4)
        xmax = (ax + ahw).view(B, 1, 1, 4)
        ymin = (ay - ahh).view(B, 1, 1, 4)
        ymax = (ay + ahh).view(B, 1, 1, 4)

        sx = x_px[:, :6].unsqueeze(2).unsqueeze(-1)
        sy = y_px[:, :6].unsqueeze(2).unsqueeze(-1)
        sdx = dx_px[:, :6, :6].unsqueeze(-1)
        sdy = dy_px[:, :6, :6].unsqueeze(-1)

        x_par = sdx.abs() < 1e-6
        safe_sdx = torch.where(x_par, torch.ones_like(sdx), sdx)
        tx1 = (xmin - sx) / safe_sdx
        tx2 = (xmax - sx) / safe_sdx
        tx_lo = torch.where(x_par, torch.where((sx >= xmin) & (sx <= xmax), torch.zeros_like(tx1), torch.full_like(tx1, 2.0)), torch.minimum(tx1, tx2))
        tx_hi = torch.where(x_par, torch.where((sx >= xmin) & (sx <= xmax), torch.ones_like(tx1), torch.full_like(tx1, -1.0)), torch.maximum(tx1, tx2))

        y_par = sdy.abs() < 1e-6
        safe_sdy = torch.where(y_par, torch.ones_like(sdy), sdy)
        ty1 = (ymin - sy) / safe_sdy
        ty2 = (ymax - sy) / safe_sdy
        ty_lo = torch.where(y_par, torch.where((sy >= ymin) & (sy <= ymax), torch.zeros_like(ty1), torch.full_like(ty1, 2.0)), torch.minimum(ty1, ty2))
        ty_hi = torch.where(y_par, torch.where((sy >= ymin) & (sy <= ymax), torch.ones_like(ty1), torch.full_like(ty1, -1.0)), torch.maximum(ty1, ty2))

        tmin = torch.maximum(torch.zeros_like(tx_lo), torch.maximum(tx_lo, ty_lo))
        tmax = torch.minimum(torch.ones_like(tx_hi), torch.minimum(tx_hi, ty_hi))
        hit_any = ((tmax >= tmin) & (ast_act.view(B, 1, 1, 4) > 0.5)).any(dim=-1).float()
        los_blocked[:, :6, :6] = hit_any * both_active[:, :6, :6]

    base = [dx_n, dy_n, dist_n, cos_th, sin_th, los_blocked, in_gren, in_emp, rel, both_active]
    if not v10_physics:
        return torch.stack(base, dim=-1)

    # Channel 10: Exact interpolated Nash damage (i -> j) / 300.0 for offensive ship-to-ship pairs
    nash_dmg = torch.zeros((B, TOKENS, TOKENS), device=device, dtype=obs.dtype)
    expo = _EXPO_T.to(device=device, dtype=obs.dtype)
    # Infer target chassis model 1..5 from max_hp = obs[:, :6, 3] * 1200
    mhp = obs[:, :6, 3] * 1200.0  # [B, 6]
    t_mod = torch.where(mhp <= 450.0, 1, torch.where(mhp <= 650.0, 2, torch.where(mhp <= 850.0, 3, torch.where(mhp <= 1050.0, 4, 5))))  # [B, 6]
    d6 = dist_px[:, :6, :6]  # [B, 6, 6]
    u = ((d6 - 40.0) / 40.0).clamp(0.0, 11.999)
    k0 = u.long()
    fr = u - k0.to(obs.dtype)
    tm_exp = t_mod.unsqueeze(1).expand(B, 6, 6)  # [B, 6, 6]
    los6 = los_blocked[:, :6, :6] > 0.5
    best_dmg = torch.zeros((B, 6, 6), device=device, dtype=obs.dtype)
    for w_id in (1, 2, 3, 8):
        has_w = (obs[:, :6, 12 + w_id] > 0.5).unsqueeze(2)  # [B, 6, 1]
        v0 = expo[w_id][tm_exp, k0]
        v1 = expo[w_id][tm_exp, k0 + 1]
        val = (1.0 - fr) * v0 + fr * v1
        if w_id in (2, 3):
            val = torch.where(los6, torch.zeros_like(val), val)
        val = torch.where(has_w, val, torch.zeros_like(val))
        best_dmg = torch.maximum(best_dmg, val)
    shooter_ok = ((obs[:, :6, 11] < 0.5).float()).unsqueeze(2)  # not disabled
    enemy_pair = (_REL_MAT[:6, :6].to(device=device, dtype=obs.dtype) < -0.5).unsqueeze(0).float()
    nash_dmg[:, :6, :6] = (best_dmg / 300.0) * shooter_ok * enemy_pair * both_active[:, :6, :6]

    # Channel 11: Allied pincer crossfire angle around enemy centroid (normalized to 60 deg)
    pincer = torch.zeros((B, TOKENS, TOKENS), device=device, dtype=obs.dtype)
    en_act = active[:, 3:6]  # [B, 3]
    en_den = en_act.sum(dim=-1, keepdim=True).clamp_min(1.0)
    ecx = (x_px[:, 3:6] * en_act).sum(dim=-1, keepdim=True) / en_den  # [B, 1]
    ecy = (y_px[:, 3:6] * en_act).sum(dim=-1, keepdim=True) / en_den  # [B, 1]
    vx = x_px[:, :3] - ecx  # [B, 3]
    vy = y_px[:, :3] - ecy
    vn = torch.sqrt(vx * vx + vy * vy + 1e-8)
    ux, uy = vx / vn, vy / vn
    cos_p = (ux.unsqueeze(2) * ux.unsqueeze(1) + uy.unsqueeze(2) * uy.unsqueeze(1)).clamp(-1.0, 1.0)
    ang_p = torch.acos(cos_p)  # [B, 3, 3] in [0, pi]
    ang_eff = torch.minimum(ang_p, math.pi - ang_p)  # crossfire angle in [0, pi/2]
    eye3 = torch.eye(3, device=device, dtype=obs.dtype).unsqueeze(0)
    pincer[:, :3, :3] = (ang_eff / (60.0 * math.pi / 180.0)).clamp(0.0, 1.0) * (1.0 - eye3) * both_active[:, :3, :3]

    return torch.stack(base + [nash_dmg, pincer], dim=-1)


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

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor | None = None) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        attn = attn.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(attn)
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class ThorNet(nn.Module):
    def __init__(
        self,
        in_dim: int | None = None,
        d_model: int = 96,
        n_layers: int = 2,
        n_heads: int = 4,
        ff_dim: int = 256,
        coord_dim: int = 64,
        value_bins: int = 51,
        version: int = 10,
    ):
        super().__init__()
        if in_dim is None:
            in_dim = FEAT_DIM_V10 if version >= 10 else FEAT_DIM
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
            if version >= 10:
                # Exact HL-Gauss bin centers: -1 + (k + 0.5) * (2 / n_bins)
                half_w = 1.0 / value_bins
                sup = torch.linspace(-1.0 + half_w, 1.0 - half_w, value_bins)
            else:
                sup = torch.linspace(-1.0, 1.0, value_bins)
            self.register_buffer("val_support", sup, persistent=False)

        if version >= 9:
            e_dim = EDGE_DIM_V10 if version >= 10 else EDGE_DIM_V9
            self.edge_fc1 = nn.Linear(e_dim, EDGE_HID)
            self.edge_fc2 = nn.Linear(EDGE_HID, n_layers * n_heads)
            if version >= 10:
                self.plan_head = nn.Linear(d_model, PLAN_BINS)
                self.plan_emb = nn.Embedding(PLAN_BINS, coord_dim)
            # Training-only auxiliary heads (excluded from .bin export -> 0 ms CPU overhead)
            self.aux_dmg_head = nn.Linear(d_model, 1)
            self.aux_kill_head = nn.Linear(d_model, 1)
            self.aux_opp_fuse = nn.Linear(d_model * 2, d_model)
            self.aux_opp_move = nn.Linear(d_model, MOVE_BINS)
            self.aux_opp_tgt = nn.Linear(d_model, TGT_BINS)
            self.aux_opp_lead = nn.Linear(d_model, LEAD_BINS)
            self.aux_opp_wep = nn.Linear(d_model, WEP_BINS)

    @classmethod
    def from_preset(cls, preset: str = "fast", version: int = 10) -> "ThorNet":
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
        net.load_state_dict(sd, strict=(ver < 9))
        return net

    def encode(self, obs: torch.Tensor):
        B = obs.shape[0]
        edge_biases = None
        if self.version >= 9:
            e = compute_edge_features(obs, v10_physics=(self.version >= 10))
            eb = self.edge_fc2(F.gelu(self.edge_fc1(e)))  # [B, 12, 12, L*H]
            edge_biases = eb.view(B, TOKENS, TOKENS, self.n_layers, self.n_heads).permute(3, 0, 4, 1, 2).contiguous()
            if self.version >= 10:
                # Key-padding mask: prevent attention to empty/inactive tokens (fixes 10-19% wasted attention)
                key_inactive = (obs[:, :, 0] <= 0.5)  # [B, 12]
                any_active = (~key_inactive).any(dim=-1, keepdim=True)
                key_mask = torch.where(any_active, key_inactive, torch.zeros_like(key_inactive))
                pad_bias = key_mask.to(edge_biases.dtype).view(1, B, 1, 1, TOKENS) * (-1e4)
                edge_biases = edge_biases + pad_bias

        x = F.gelu(self.in_norm(self.in_proj(obs))) + self.slot_emb
        for l_idx, blk in enumerate(self.blocks):
            x = blk(x, attn_bias=edge_biases[l_idx] if edge_biases is not None else None)
        x = self.final_norm(x)

        if self.version >= 9:
            act_mask = (obs[:, :, 0] > 0.5).to(x.dtype).unsqueeze(-1)
            denom = act_mask.sum(dim=1).clamp_min(1.0)
            pooled = (x * act_mask).sum(dim=1) / denom
        else:
            pooled = x.mean(dim=1)

        val_logits = self.val_fc2(F.gelu(self.val_fc1(pooled)))
        if self.value_bins == 1:
            val_scalar = torch.tanh(val_logits).squeeze(-1)
        else:
            val_probs = F.softmax(val_logits.float(), dim=-1)
            val_scalar = (val_probs * self.val_support).sum(dim=-1)
        return x, pooled, val_logits, val_scalar

    def get_init_ctx(self, pooled: torch.Tensor, plan_id: torch.Tensor | None = None):
        B = pooled.shape[0]
        if self.version < 10:
            return torch.zeros((B, self.coord_dim), device=pooled.device, dtype=pooled.dtype), None
        plan_logits = self.plan_head(pooled)  # [B, 8]
        if plan_id is None:
            plan_id = plan_logits.argmax(dim=-1)
        ctx = self.plan_emb(plan_id.clamp(0, PLAN_BINS - 1)).to(pooled.dtype)
        return ctx, plan_logits

    def forward_aux(self, tokens: torch.Tensor, pooled: torch.Tensor):
        """Training-only auxiliary heads: next-turn damage/kill [B, 6] + opponent policy [B, 3, *]."""
        ship_toks = tokens[:, :6]
        pred_dmg = torch.sigmoid(self.aux_dmg_head(ship_toks).squeeze(-1))
        pred_kill = self.aux_kill_head(ship_toks).squeeze(-1)

        opp_toks = tokens[:, 3:6]
        p_exp = pooled.unsqueeze(1).expand(-1, 3, -1)
        h_opp = F.gelu(self.aux_opp_fuse(torch.cat([opp_toks, p_exp], dim=-1)))
        return (
            pred_dmg,
            pred_kill,
            self.aux_opp_move(h_opp),
            self.aux_opp_tgt(h_opp),
            self.aux_opp_lead(h_opp),
            self.aux_opp_wep(h_opp),
        )

    def _ship_logits(self, ship_tok: torch.Tensor, pooled: torch.Tensor, ctx: torch.Tensor, opp_alive: torch.Tensor):
        h = F.gelu(self.ship_fuse(torch.cat([ship_tok, pooled, ctx], dim=-1)))
        l_move = self.move_head(h)
        l_tgt = self.tgt_head(h).masked_fill(~opp_alive, -1e4)
        l_lead = self.lead_head(h)
        l_wep = self.wep_head(h)
        return l_move, l_tgt, l_lead, l_wep

    def forward_teacher_forced(self, obs: torch.Tensor, actions: torch.Tensor, return_tokens: bool = False):
        tokens, pooled, val_logits, val_scalar = self.encode(obs)
        lm, lt, ll, lw = self.policy_logits_from_encoded(obs, tokens, pooled, actions)
        out = (lm, lt, ll, lw, val_logits, val_scalar)
        if return_tokens:
            return (*out, tokens, pooled)
        return out

    def policy_logits_from_encoded(
        self,
        obs: torch.Tensor,
        tokens: torch.Tensor,
        pooled: torch.Tensor,
        actions: torch.Tensor,
        plan_id: torch.Tensor | None = None,
    ):
        """Decode teacher-forced policy logits reusing already-encoded tokens & pooled."""
        opp_alive = obs[:, 3:6, 0] > 0.5
        opp_alive = torch.where(opp_alive.any(dim=-1, keepdim=True), opp_alive, torch.ones_like(opp_alive))

        ctx, _ = self.get_init_ctx(pooled, plan_id=plan_id)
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
        )

    @torch.no_grad()
    def sample_k_unique(
        self,
        obs: torch.Tensor,
        k_samples: int,
        temp: float = 1.05,
        used_penalty: float = 0.8,
        stratified: bool = False,
    ):
        B = obs.shape[0]
        tokens, pooled, _, val_scalar = self.encode(obs)
        opp_alive = obs[:, 3:6, 0] > 0.5
        opp_alive = torch.where(opp_alive.any(dim=-1, keepdim=True), opp_alive, torch.ones_like(opp_alive))

        out_act = torch.zeros((B, k_samples, 3, 4), device=obs.device, dtype=torch.int32)
        used_moves = torch.zeros((B, 3, MOVE_BINS), device=obs.device, dtype=torch.float32)
        plan_logits = self.plan_head(pooled) if self.version >= 10 else None

        def pick(logits, greedy_flag, t_val):
            if greedy_flag or t_val <= 1e-4:
                return logits.argmax(dim=-1)
            probs = F.softmax(logits.float() / t_val, dim=-1)
            return torch.multinomial(probs, 1).squeeze(-1)

        b_idx = torch.arange(B, device=obs.device)
        hi_start = max(2, (k_samples * 5) // 8)
        for k in range(k_samples):
            greedy_k = (k == 0)
            if greedy_k:
                t_k, pen_k = 0.0, 0.0
            elif stratified and k >= hi_start:
                t_k, pen_k = temp * 1.4, used_penalty * 1.5
            else:
                t_k, pen_k = temp, used_penalty
            if plan_logits is not None:
                pid = pick(plan_logits, greedy_k, max(0.8, t_k))
                ctx = self.plan_emb(pid).to(tokens.dtype)
            else:
                ctx = torch.zeros((B, self.coord_dim), device=obs.device, dtype=tokens.dtype)
            for s in range(3):
                lm, lt, ll, lw = self._ship_logits(tokens[:, s], pooled, ctx, opp_alive)
                if not greedy_k and s < 2 and pen_k > 0.0:
                    lm = lm - pen_k * used_moves[:, s]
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

    def count_params(self, include_aux: bool = False) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if include_aux or not n.startswith("aux_"))

    def export_binary(self, out_json_path: str, meta: dict | None = None):
        out_dir = os.path.dirname(os.path.abspath(out_json_path))
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.splitext(os.path.basename(out_json_path))[0]
        bin_name = base + ".bin"
        bin_path = os.path.join(out_dir, bin_name)

        chunks, tensors, offset = [], {}, 0
        for name, param in self.state_dict().items():
            if name.startswith("aux_"):
                continue
            arr = param.detach().cpu().float().contiguous().numpy().reshape(-1)
            tensors[name] = {"shape": list(param.shape), "offset": offset, "len": int(arr.size)}
            chunks.append(arr)
            offset += int(arr.size)

        flat = np.concatenate(chunks, axis=0).astype(np.float32)
        flat.tofile(bin_path)
        arch_name = (
            "thornet_v10_nash_plan_ar" if self.version >= 10
            else ("thornet_v9_rel_hlgauss_ar" if self.version >= 9
                  else ("thornet_v8_hlgauss_ar" if self.version >= 8 else "thornet_v7_multimodal_ar"))
        )
        manifest = {
            "version": self.version,
            "arch": arch_name,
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
