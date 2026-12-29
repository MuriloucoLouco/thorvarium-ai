import torch
import torch.nn as nn
from torch.distributions import Categorical


class ThorvariumAlphaStarNet(nn.Module):
    """
    Arquitetura Entity Self-Attention GPU-ready (estilo AlphaStar / OpenAI Five):
      - Entrada: 12 tokens de entidade [B, 12, 16] (3 próprias + 3 inimigas + até 5 asteroides + 1 extra)
      - Slot embedding aprendível + máscara automática de padding quando token[0] == 0
      - 3 camadas Multi-Head Self-Attention (d_model=128, n_heads=4, ~424k params)
      - Actor Head conjunta (3 naves próprias):
          * move_head: 32 bins polares
          * tgt_head: 3 alvos (mascarados para inimigos vivos)
          * wep_head: 2 slots (arma1 / arma2)
          * aim_head: 9 modos de mira preditiva (direta, 3x velocity lead, 4x anti-strafe, anti-kite)
      - Mascaramento de log_prob e entropia para naves próprias mortas (zero ruído de gradiente)
      - Critic Head: valor de estado V(s) sobre pooling das entidades ativas
    """

    def __init__(self, feat_dim: int = 20, d_model: int = 160, n_heads: int = 4, n_layers: int = 4, move_bins: int = 64):
        super().__init__()
        self.feat_dim = feat_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.move_bins = move_bins
        self.in_proj = nn.Sequential(
            nn.Linear(feat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.slot_emb = nn.Parameter(torch.randn(1, 12, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.move_head = nn.Linear(d_model, move_bins)
        self.tgt_head = nn.Linear(d_model, 3)
        self.wep_head = nn.Linear(d_model, 2)
        self.aim_head = nn.Linear(d_model, 9)
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, obs: torch.Tensor):
        pad_mask = obs[:, :, 0] < 0.5
        all_pad = pad_mask.all(dim=1)
        if all_pad.any():
            pad_mask = pad_mask.clone()
            pad_mask[all_pad, 0] = False

        h = self.in_proj(obs) + self.slot_emb
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        h = self.out_norm(h)

        own_h = h[:, :3, :]
        move_logits = self.move_head(own_h).float()
        tgt_logits = self.tgt_head(own_h).float()
        wep_logits = self.wep_head(own_h).float()
        aim_logits = self.aim_head(own_h).float()

        enemy_alive = obs[:, 3:6, 0] > 0.5
        any_enemy = enemy_alive.any(dim=1, keepdim=True)
        safe_enemy = torch.where(any_enemy, enemy_alive, torch.ones_like(enemy_alive))
        tgt_logits = tgt_logits.masked_fill(~safe_enemy.unsqueeze(1), -1e4)

        active = (~pad_mask).float().unsqueeze(-1)
        pooled = (h * active).sum(dim=1) / active.sum(dim=1).clamp(min=1.0)
        val = self.value_head(pooled).squeeze(-1).float()
        return move_logits, tgt_logits, wep_logits, aim_logits, val

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        _, _, _, _, v = self.forward(obs)
        return v

    def act(self, obs: torch.Tensor):
        ml, tl, wl, al, v = self.forward(obs)
        dm, dt, dw, da = Categorical(logits=ml), Categorical(logits=tl), Categorical(logits=wl), Categorical(logits=al)
        am, at, aw, aa = dm.sample(), dt.sample(), dw.sample(), da.sample()
        own_alive = (obs[:, :3, 0] > 0.5).float()
        logp = ((dm.log_prob(am) + dt.log_prob(at) + dw.log_prob(aw) + da.log_prob(aa)) * own_alive).sum(dim=-1)
        return torch.stack([am, at, aw, aa], dim=-1), logp, v

    def evaluate(self, obs: torch.Tensor, actions: torch.Tensor):
        ml, tl, wl, al, v = self.forward(obs)
        dm, dt, dw, da = Categorical(logits=ml), Categorical(logits=tl), Categorical(logits=wl), Categorical(logits=al)
        am, at, aw, aa = actions[:, :, 0], actions[:, :, 1], actions[:, :, 2], actions[:, :, 3]
        own_alive = (obs[:, :3, 0] > 0.5).float()
        logp = ((dm.log_prob(am) + dt.log_prob(at) + dw.log_prob(aw) + da.log_prob(aa)) * own_alive).sum(dim=-1)
        ent = ((dm.entropy() + dt.entropy() + dw.entropy() + da.entropy()) * own_alive).sum(dim=-1)
        return logp, ent, v
