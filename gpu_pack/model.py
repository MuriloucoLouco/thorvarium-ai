import torch
import torch.nn as nn
from torch.distributions import Categorical


class ThorvariumAlphaStarNet(nn.Module):
    """
    Arquitetura Entity Self-Attention v4 (AlphaStar + KataGo Aux Heads + Coordenação Autoregressiva):
      - Entrada: 12 tokens de entidade [B, 12, 20] (3 próprias + 3 inimigas + 5 asteroides + 1 Buraco Negro)
      - 4 camadas Pre-LN Multi-Head Self-Attention (d_model=160, n_heads=4, ~880k params)
      - Coordenação Autoregressiva das 3 Naves (ship 0 -> ship 1 -> ship 2):
          Cada nave enxerga um embedding compacto da ação escolhida pelas naves aliadas anteriores
          (focus fire coordenado, anti-overkill e anti-colisão; +~7k params, <0.03 ms em C++).
      - Cabeças Auxiliares estilo KataGo (usadas apenas no treino, 0 FLOPs em inferência C++/JS):
          * aux_hp_head: prevê HP normalizado das 6 naves em T+3
          * aux_opp_move_head: prevê setor direcional (16 bins) do movimento inimigo no próximo turno
          * aux_len_head: prevê duração restante da partida (turnos / 32)
      - Critic Head: valor de estado V(s) sobre pooling das entidades ativas.
    """

    def __init__(
        self,
        feat_dim: int = 20,
        d_model: int = 160,
        n_heads: int = 4,
        n_layers: int = 4,
        move_bins: int = 64,
        use_coord: bool = True,
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.move_bins = move_bins
        self.use_coord = use_coord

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

        # Coordenação autoregressiva leve entre as 3 naves (ship 0 -> ship 1 -> ship 2)
        if use_coord:
            self.coord_move_emb = nn.Embedding(move_bins, 16)
            self.coord_tgt_emb = nn.Embedding(3, 8)
            self.coord_wep_emb = nn.Embedding(2, 4)
            self.coord_aim_emb = nn.Embedding(9, 8)
            self.coord_proj = nn.Linear(36, d_model)

        self.move_head = nn.Linear(d_model, move_bins)
        self.tgt_head = nn.Linear(d_model, 3)
        self.wep_head = nn.Linear(d_model, 2)
        self.aim_head = nn.Linear(d_model, 9)
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

        # Cabeças auxiliares estilo KataGo (descartadas na exportação .bin -> custo zero em runtime!)
        self.aux_hp_head = nn.Linear(d_model, 1)
        self.aux_opp_move_head = nn.Linear(d_model, 16)
        self.aux_len_head = nn.Linear(d_model, 1)

    def encode(self, obs: torch.Tensor):
        pad_mask = obs[:, :, 0] < 0.5
        all_pad = pad_mask.all(dim=1)
        if all_pad.any():
            pad_mask = pad_mask.clone()
            pad_mask[all_pad, 0] = False

        h = self.in_proj(obs) + self.slot_emb
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        h = self.out_norm(h)

        active = (~pad_mask).float().unsqueeze(-1)
        pooled = (h * active).sum(dim=1) / active.sum(dim=1).clamp(min=1.0)
        val = self.value_head(pooled).squeeze(-1).float()
        return h, pooled, val

    def _safe_enemy_mask(self, obs: torch.Tensor):
        enemy_alive = obs[:, 3:6, 0] > 0.5
        any_enemy = enemy_alive.any(dim=1, keepdim=True)
        return torch.where(any_enemy, enemy_alive, torch.ones_like(enemy_alive))

    def _coord_delta(self, am, at, aw, aa, alive_mask):
        emb = torch.cat(
            [
                self.coord_move_emb(am),
                self.coord_tgt_emb(at),
                self.coord_wep_emb(aw),
                self.coord_aim_emb(aa),
            ],
            dim=-1,
        )
        return self.coord_proj(emb) * alive_mask.unsqueeze(-1)

    def _ship_logits(self, h_ship: torch.Tensor, safe_enemy: torch.Tensor):
        ml = self.move_head(h_ship).float()
        tl = self.tgt_head(h_ship).float().masked_fill(~safe_enemy, -1e4)
        wl = self.wep_head(h_ship).float()
        al = self.aim_head(h_ship).float()
        return ml, tl, wl, al

    def forward(self, obs: torch.Tensor):
        """Forward paralelo (sem contexto autoregressivo; compatível com v2/v3 e inspeção rápida)."""
        h, _, val = self.encode(obs)
        own_h = h[:, :3, :]
        safe_enemy = self._safe_enemy_mask(obs)
        move_logits = self.move_head(own_h).float()
        tgt_logits = self.tgt_head(own_h).float().masked_fill(~safe_enemy.unsqueeze(1), -1e4)
        wep_logits = self.wep_head(own_h).float()
        aim_logits = self.aim_head(own_h).float()
        return move_logits, tgt_logits, wep_logits, aim_logits, val

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        _, _, v = self.encode(obs)
        return v

    def act(self, obs: torch.Tensor):
        h, _, v = self.encode(obs)
        safe_enemy = self._safe_enemy_mask(obs)
        own_alive = (obs[:, :3, 0] > 0.5).float()

        if not self.use_coord:
            ml, tl, wl, al = (
                self.move_head(h[:, :3, :]).float(),
                self.tgt_head(h[:, :3, :]).float().masked_fill(~safe_enemy.unsqueeze(1), -1e4),
                self.wep_head(h[:, :3, :]).float(),
                self.aim_head(h[:, :3, :]).float(),
            )
            dm, dt, dw, da = Categorical(logits=ml), Categorical(logits=tl), Categorical(logits=wl), Categorical(logits=al)
            am, at, aw, aa = dm.sample(), dt.sample(), dw.sample(), da.sample()
            logp = ((dm.log_prob(am) + dt.log_prob(at) + dw.log_prob(aw) + da.log_prob(aa)) * own_alive).sum(dim=-1)
            return torch.stack([am, at, aw, aa], dim=-1), logp, v

        ctx = torch.zeros_like(h[:, 0, :])
        acts = []
        logp_total = torch.zeros(obs.shape[0], device=obs.device, dtype=torch.float32)
        for k in range(3):
            hk = h[:, k, :] + ctx
            ml, tl, wl, al = self._ship_logits(hk, safe_enemy)
            dm, dt, dw, da = Categorical(logits=ml), Categorical(logits=tl), Categorical(logits=wl), Categorical(logits=al)
            am, at, aw, aa = dm.sample(), dt.sample(), dw.sample(), da.sample()
            lp_k = dm.log_prob(am) + dt.log_prob(at) + dw.log_prob(aw) + da.log_prob(aa)
            logp_total = logp_total + lp_k * own_alive[:, k]
            acts.append(torch.stack([am, at, aw, aa], dim=-1))
            if k < 2:
                ctx = ctx + self._coord_delta(am, at, aw, aa, own_alive[:, k])

        return torch.stack(acts, dim=1), logp_total, v

    def evaluate(self, obs: torch.Tensor, actions: torch.Tensor, return_aux: bool = False):
        h, pooled, v = self.encode(obs)
        safe_enemy = self._safe_enemy_mask(obs)
        own_alive = (obs[:, :3, 0] > 0.5).float()

        if not self.use_coord:
            ml = self.move_head(h[:, :3, :]).float()
            tl = self.tgt_head(h[:, :3, :]).float().masked_fill(~safe_enemy.unsqueeze(1), -1e4)
            wl = self.wep_head(h[:, :3, :]).float()
            al = self.aim_head(h[:, :3, :]).float()
            dm, dt, dw, da = Categorical(logits=ml), Categorical(logits=tl), Categorical(logits=wl), Categorical(logits=al)
            am, at, aw, aa = actions[:, :, 0], actions[:, :, 1], actions[:, :, 2], actions[:, :, 3]
            logp = ((dm.log_prob(am) + dt.log_prob(at) + dw.log_prob(aw) + da.log_prob(aa)) * own_alive).sum(dim=-1)
            ent = ((dm.entropy() + dt.entropy() + dw.entropy() + da.entropy()) * own_alive).sum(dim=-1)
        else:
            ctx = torch.zeros_like(h[:, 0, :])
            logp = torch.zeros(obs.shape[0], device=obs.device, dtype=torch.float32)
            ent = torch.zeros(obs.shape[0], device=obs.device, dtype=torch.float32)
            for k in range(3):
                hk = h[:, k, :] + ctx
                ml, tl, wl, al = self._ship_logits(hk, safe_enemy)
                dm, dt, dw, da = Categorical(logits=ml), Categorical(logits=tl), Categorical(logits=wl), Categorical(logits=al)
                am, at, aw, aa = actions[:, k, 0], actions[:, k, 1], actions[:, k, 2], actions[:, k, 3]
                lp_k = dm.log_prob(am) + dt.log_prob(at) + dw.log_prob(aw) + da.log_prob(aa)
                ent_k = dm.entropy() + dt.entropy() + dw.entropy() + da.entropy()
                logp = logp + lp_k * own_alive[:, k]
                ent = ent + ent_k * own_alive[:, k]
                if k < 2:
                    ctx = ctx + self._coord_delta(am, at, aw, aa, own_alive[:, k])

        if not return_aux:
            return logp, ent, v

        aux_hp = torch.sigmoid(self.aux_hp_head(h[:, :6, :]).squeeze(-1).float())
        aux_opp_move = self.aux_opp_move_head(h[:, 3:6, :]).float()
        aux_len = torch.sigmoid(self.aux_len_head(pooled).squeeze(-1).float())
        return logp, ent, v, aux_hp, aux_opp_move, aux_len
