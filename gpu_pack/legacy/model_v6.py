import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from gpu_pack.hl_gauss import HLGaussLoss


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class SwiGLUBlock(nn.Module):
    """Pre-RMSNorm Multi-Head Self-Attention + SwiGLU FFN (padrão moderno 2024-2026)."""

    def __init__(self, d_model: int, n_heads: int, ff_mult: float = 2.5):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.0, batch_first=True)
        self.norm2 = RMSNorm(d_model)
        ff_hidden = int(round(d_model * ff_mult / 32)) * 32
        self.w_gate = nn.Linear(d_model, ff_hidden, bias=False)
        self.w_up = nn.Linear(d_model, ff_hidden, bias=False)
        self.w_down = nn.Linear(ff_hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + attn_out
        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


MODEL_PRESETS = {
    # ~780k params — aluno ultrarrápido (~0.18 ms/eval em CPU AVX2, mesma velocidade do v5!)
    "fast": dict(d_model=128, n_heads=4, n_layers=4, q_dim=64),
    # ~3.73M params — professor AlphaZero ideal para Kaggle / Modal L40S
    "small": dict(d_model=224, n_heads=7, n_layers=6),
    # ~7.5M params — ideal para Modal A100/L40S 12h (Tier 2)
    "medium": dict(d_model=320, n_heads=8, n_layers=8),
    # ~20M params — ideal para H100 / multi-GPU 24-36h (Tier 3)
    "large": dict(d_model=512, n_heads=8, n_layers=10),
}


class ThorvariumV6Net(nn.Module):
    """
    Arquitetura AlphaZero / Student-of-Games v6 para Thorvarium 2:
      1. Backbone Transformer moderno (Pre-RMSNorm + SwiGLU, presets 2.2M / 7.5M / 20M params)
      2. Coordenação Autoregressiva das 3 naves (ship 0 -> ship 1 -> ship 2)
      3. Cabeça de Valor Distribucional HL-Gauss (51 bins em [-1, 1], Farebrother ICML 2024)
      4. Crítico Bilinear de Ação-Valor Q(s, a_my, a_opp):
           Codifica planos conjuntos das 3 naves em embeddings e(a_my), e(a_opp) e prevê
           uma matriz de payoff inteira [B, K, M] em 1 único forward pass!
      5. Cabeças Auxiliares KataGo (aux_hp, aux_opp_move, aux_len) para representação densa.
    """

    def __init__(
        self,
        feat_dim: int = 20,
        d_model: int = 224,
        n_heads: int = 7,
        n_layers: int = 6,
        move_bins: int = 64,
        value_bins: int = 51,
        q_dim: int = 96,
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.move_bins = move_bins
        self.value_bins = value_bins
        self.q_dim = q_dim

        self.in_proj = nn.Sequential(
            nn.Linear(feat_dim, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
        )
        self.slot_emb = nn.Parameter(torch.randn(1, 12, d_model) * 0.02)
        self.blocks = nn.ModuleList([SwiGLUBlock(d_model, n_heads) for _ in range(n_layers)])
        self.out_norm = RMSNorm(d_model)

        # Coordenação autoregressiva (ship 0 -> ship 1 -> ship 2)
        self.coord_move_emb = nn.Embedding(move_bins, 24)
        self.coord_tgt_emb = nn.Embedding(3, 8)
        self.coord_wep_emb = nn.Embedding(2, 4)
        self.coord_aim_emb = nn.Embedding(9, 12)
        self.coord_proj = nn.Linear(48, d_model)

        # Cabeças de política por nave
        self.move_head = nn.Linear(d_model, move_bins)
        self.tgt_head = nn.Linear(d_model, 3)
        self.wep_head = nn.Linear(d_model, 2)
        self.aim_head = nn.Linear(d_model, 9)

        # Cabeça de Valor Distribucional HL-Gauss (51 bins em [-1, 1])
        self.hl_gauss = HLGaussLoss(min_val=-1.0, max_val=1.0, num_bins=value_bins)
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, value_bins),
        )

        # Crítico Bilinear de Ação-Valor Q(s, a_my, a_opp) -> matriz [B, K, M] em 1 pass!
        self.q_state_proj = nn.Linear(d_model, q_dim)
        self.q_my_proj = nn.Sequential(nn.Linear(48 * 3 + q_dim, q_dim), nn.SiLU(), nn.Linear(q_dim, q_dim))
        self.q_opp_proj = nn.Sequential(nn.Linear(48 * 3 + q_dim, q_dim), nn.SiLU(), nn.Linear(q_dim, q_dim))
        self.q_my_bias = nn.Linear(q_dim, 1)
        self.q_opp_bias = nn.Linear(q_dim, 1)

        # Cabeças auxiliares estilo KataGo
        self.aux_hp_head = nn.Linear(d_model, 1)
        self.aux_opp_move_head = nn.Linear(d_model, 16)
        self.aux_len_head = nn.Linear(d_model, 1)

    @classmethod
    def from_preset(cls, preset: str = "small", **kwargs):
        if preset not in MODEL_PRESETS:
            raise ValueError(f"Preset desconhecido: {preset}. Opções: {list(MODEL_PRESETS)}")
        cfg = {**MODEL_PRESETS[preset], **kwargs}
        return cls(**cfg)

    def encode(self, obs: torch.Tensor):
        pad_mask = obs[:, :, 0] < 0.5
        all_pad = pad_mask.all(dim=1)
        if all_pad.any():
            pad_mask = pad_mask.clone()
            pad_mask[all_pad, 0] = False

        h = self.in_proj(obs) + self.slot_emb
        for blk in self.blocks:
            h = blk(h, key_padding_mask=pad_mask)
        h = self.out_norm(h)

        active = (~pad_mask).float().unsqueeze(-1)
        pooled = (h * active).sum(dim=1) / active.sum(dim=1).clamp(min=1.0)
        val_logits = self.value_head(pooled).float()
        val_scalar = self.hl_gauss.transform_from_logits(val_logits)
        return h, pooled, val_logits, val_scalar

    def _safe_enemy_mask(self, obs: torch.Tensor):
        enemy_alive = obs[:, 3:6, 0] > 0.5
        any_enemy = enemy_alive.any(dim=1, keepdim=True)
        return torch.where(any_enemy, enemy_alive, torch.ones_like(enemy_alive))

    def _embed_ship_action(self, am, at, aw, aa):
        return torch.cat(
            [
                self.coord_move_emb(am),
                self.coord_tgt_emb(at),
                self.coord_wep_emb(aw),
                self.coord_aim_emb(aa),
            ],
            dim=-1,
        )

    def _ship_logits(self, h_ship: torch.Tensor, safe_enemy: torch.Tensor):
        ml = self.move_head(h_ship).float()
        tl = self.tgt_head(h_ship).float().masked_fill(~safe_enemy, -1e4)
        wl = self.wep_head(h_ship).float()
        al = self.aim_head(h_ship).float()
        return ml, tl, wl, al

    def embed_team_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """actions: [..., 3, 4] (int64) -> [..., 144]"""
        e = self._embed_ship_action(
            actions[..., 0].clamp(0, self.move_bins - 1),
            actions[..., 1].clamp(0, 2),
            actions[..., 2].clamp(0, 1),
            actions[..., 3].clamp(0, 8),
        )
        return e.reshape(*actions.shape[:-2], 48 * 3)

    def predict_q_matrix(self, pooled: torch.Tensor, my_actions: torch.Tensor, opp_actions: torch.Tensor) -> torch.Tensor:
        """
        Prevê a matriz de payoff Q(s, a_my, a_opp) em [-1, 1] para TODOS os K x M pares
        em 1 único forward pass!
          pooled:      [B, d_model]
          my_actions:  [B, K, 3, 4]
          opp_actions: [B, M, 3, 4]
        Retorna: [B, K, M]
        """
        B, K = my_actions.shape[0], my_actions.shape[1]
        M = opp_actions.shape[1]
        hs = self.q_state_proj(pooled)  # [B, q_dim]

        em = self.embed_team_actions(my_actions)  # [B, K, 144]
        eo = self.embed_team_actions(opp_actions)  # [B, M, 144]

        u = self.q_my_proj(torch.cat([em, hs.unsqueeze(1).expand(B, K, -1)], dim=-1))  # [B, K, q_dim]
        v = self.q_opp_proj(torch.cat([eo, hs.unsqueeze(1).expand(B, M, -1)], dim=-1))  # [B, M, q_dim]

        # Interação bilinear escalada + vieses marginais
        scale = self.q_dim ** -0.5
        bilin = torch.bmm(u, v.transpose(1, 2)) * scale  # [B, K, M]
        raw = bilin + self.q_my_bias(u) - self.q_opp_bias(v).transpose(1, 2)
        return torch.tanh(raw.float())

    @torch.no_grad()
    def sample_k_actions(self, obs: torch.Tensor, k_samples: int = 4, temp: float = 1.0):
        """
        Amostra K ações conjuntas diversas (sendo k=0 greedy argmax e k>=1 amostradas com temperatura)
        para alimentar o Sampled Gumbel / Nash Search em lote na GPU.
        Retorna: actions [B, K, 3, 4], logp [B, K], val_scalar [B], pooled [B, d_model]
        """
        h, pooled, _, val_scalar = self.encode(obs)
        safe_enemy = self._safe_enemy_mask(obs)
        own_alive = (obs[:, :3, 0] > 0.5).float()
        B = obs.shape[0]

        all_acts = []
        all_logp = []
        used_moves = torch.zeros((B, 3, self.move_bins), device=obs.device, dtype=torch.bool)
        temp_ladder = (0.0, 0.55, 0.85, 1.15, 1.45, 1.75)
        for s_idx in range(k_samples):
            t_eff = temp * temp_ladder[min(s_idx, len(temp_ladder) - 1)] if s_idx > 0 else 0.0
            div_ship = (s_idx - 1) % 3 if s_idx > 0 else -1
            ctx = torch.zeros_like(h[:, 0, :])
            acts_k = []
            lp_k_tot = torch.zeros(B, device=obs.device, dtype=torch.float32)
            for ship in range(3):
                hk = h[:, ship, :] + ctx
                ml, tl, wl, al = self._ship_logits(hk, safe_enemy)
                if t_eff <= 1e-4:
                    am = ml.argmax(dim=-1)
                    at = tl.argmax(dim=-1)
                    aw = wl.argmax(dim=-1)
                    aa = al.argmax(dim=-1)
                else:
                    # Amostragem sem reposição na nave div_ship (garante K/K candidatos distintos sem ruído uniforme!)
                    pm = F.softmax(ml / t_eff, dim=-1)
                    if ship == div_ship:
                        pm_masked = pm.masked_fill(used_moves[:, ship, :], 0.0)
                        pm_sum = pm_masked.sum(dim=-1, keepdim=True)
                        pm = torch.where(pm_sum > 1e-8, pm_masked / pm_sum.clamp(min=1e-8), pm)
                    am = Categorical(probs=pm).sample()
                    at = Categorical(logits=tl / t_eff).sample()
                    aw = Categorical(logits=wl / t_eff).sample()
                    aa = Categorical(logits=al / t_eff).sample()
                # Log-prob sempre sob a política real (temp=1.0)
                dm, dt, dw, da = Categorical(logits=ml), Categorical(logits=tl), Categorical(logits=wl), Categorical(logits=al)
                lp_s = dm.log_prob(am) + dt.log_prob(at) + dw.log_prob(aw) + da.log_prob(aa)
                lp_k_tot = lp_k_tot + lp_s * own_alive[:, ship]
                used_moves[:, ship, :].scatter_(1, am.unsqueeze(-1), True)
                acts_k.append(torch.stack([am, at, aw, aa], dim=-1))
                if ship < 2:
                    ctx = ctx + self.coord_proj(self._embed_ship_action(am, at, aw, aa)) * own_alive[:, ship].unsqueeze(-1)
            all_acts.append(torch.stack(acts_k, dim=1))
            all_logp.append(lp_k_tot)

        return torch.stack(all_acts, dim=1), torch.stack(all_logp, dim=1), val_scalar, pooled

    def log_prob_actions(self, obs: torch.Tensor, actions: torch.Tensor, h: torch.Tensor | None = None):
        """
        Calcula log_prob e entropia de ações [B, 3, 4] ou [B, K, 3, 4] sob a política autoregressiva.
        """
        if h is None:
            h, _, _, _ = self.encode(obs)
        safe_enemy = self._safe_enemy_mask(obs)
        own_alive = (obs[:, :3, 0] > 0.5).float()

        squeeze_k = False
        if actions.dim() == 3:
            actions = actions.unsqueeze(1)
            squeeze_k = True

        B, K = actions.shape[0], actions.shape[1]
        h_exp = h.unsqueeze(1).expand(B, K, 12, self.d_model).reshape(B * K, 12, self.d_model)
        se_exp = safe_enemy.unsqueeze(1).expand(B, K, 3).reshape(B * K, 3)
        oa_exp = own_alive.unsqueeze(1).expand(B, K, 3).reshape(B * K, 3)
        act_flat = actions.reshape(B * K, 3, 4)

        ctx = torch.zeros_like(h_exp[:, 0, :])
        logp = torch.zeros(B * K, device=obs.device, dtype=torch.float32)
        ent = torch.zeros(B * K, device=obs.device, dtype=torch.float32)
        for ship in range(3):
            hk = h_exp[:, ship, :] + ctx
            ml, tl, wl, al = self._ship_logits(hk, se_exp)
            dm, dt, dw, da = Categorical(logits=ml), Categorical(logits=tl), Categorical(logits=wl), Categorical(logits=al)
            am, at, aw, aa = act_flat[:, ship, 0], act_flat[:, ship, 1], act_flat[:, ship, 2], act_flat[:, ship, 3]
            logp = logp + (dm.log_prob(am) + dt.log_prob(at) + dw.log_prob(aw) + da.log_prob(aa)) * oa_exp[:, ship]
            ent = ent + (dm.entropy() + dt.entropy() + dw.entropy() + da.entropy()) * oa_exp[:, ship]
            if ship < 2:
                ctx = ctx + self.coord_proj(self._embed_ship_action(am, at, aw, aa)) * oa_exp[:, ship].unsqueeze(-1)

        logp = logp.view(B, K)
        ent = ent.view(B, K)
        if squeeze_k:
            return logp.squeeze(1), ent.squeeze(1)
        return logp, ent
