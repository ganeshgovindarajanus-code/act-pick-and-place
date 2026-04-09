"""
model.py
Action Chunking with Transformers (ACT) – Zhao et al. 2023
https://arxiv.org/abs/2304.13705

Architecture
------------
Training
    CVAE Encoder:   (obs_t, a_{t:t+k})  →  (μ, σ)  →  z  (reparameterisation)
    Transformer:    (obs_t, z)          →  â_{t:t+k}

Inference
    z = 0  (mean of prior)
    Transformer:    (obs_t, 0)          →  â_{t:t+k}

Temporal ensemble (optional, improves smoothness):
    At each real step t, execute a weighted average of the overlapping
    predictions from previous steps.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Positional encoding (sinusoidal)
# ---------------------------------------------------------------------------

class SinusoidalPE(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)   # (max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, d_model)"""
        return x + self.pe[: x.size(1)]


# ---------------------------------------------------------------------------
# CVAE Encoder
# ---------------------------------------------------------------------------

class CVAEEncoder(nn.Module):
    """
    Encodes (obs, action_chunk) → (μ, log σ²).
    Uses a Transformer whose CLS token output feeds the linear heads.
    """

    def __init__(self, obs_dim: int, action_dim: int,
                 chunk_size: int, d_model: int,
                 nhead: int, num_layers: int, latent_dim: int,
                 dropout: float = 0.1):
        super().__init__()
        self.chunk_size  = chunk_size
        self.d_model     = d_model

        self.obs_proj    = nn.Linear(obs_dim,    d_model)
        self.action_proj = nn.Linear(action_dim, d_model)
        self.cls_token   = nn.Parameter(torch.zeros(1, 1, d_model))

        # Position embeddings: [CLS | obs | a_0 … a_{k-1}]
        self.pos_embed   = nn.Embedding(chunk_size + 2, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)

        self.mu_head     = nn.Linear(d_model, latent_dim)
        self.logvar_head = nn.Linear(d_model, latent_dim)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, obs: torch.Tensor, actions: torch.Tensor):
        """
        obs     : (B, obs_dim)
        actions : (B, chunk_size, action_dim)
        Returns : mu (B, latent_dim), logvar (B, latent_dim)
        """
        B = obs.shape[0]
        cls    = self.cls_token.expand(B, -1, -1)             # (B, 1, D)
        o_tok  = self.obs_proj(obs).unsqueeze(1)              # (B, 1, D)
        a_tok  = self.action_proj(actions)                    # (B, k, D)

        seq    = torch.cat([cls, o_tok, a_tok], dim=1)        # (B, k+2, D)
        pos    = torch.arange(seq.size(1), device=obs.device)
        seq    = seq + self.pos_embed(pos)

        out    = self.encoder(seq)                            # (B, k+2, D)
        cls_out = out[:, 0]                                   # (B, D)

        return self.mu_head(cls_out), self.logvar_head(cls_out)


# ---------------------------------------------------------------------------
# ACT Model
# ---------------------------------------------------------------------------

class ACT(nn.Module):
    """
    Full ACT model.

    Parameters
    ----------
    obs_dim, action_dim, chunk_size : task-specific sizes
    d_model, nhead, num_encoder_layers, num_decoder_layers, latent_dim :
        architecture hyper-parameters (see configs/config.yaml)
    """

    def __init__(self,
                 obs_dim:            int,
                 action_dim:         int,
                 chunk_size:         int   = 20,
                 d_model:            int   = 256,
                 nhead:              int   = 8,
                 num_encoder_layers: int   = 4,
                 num_decoder_layers: int   = 7,
                 latent_dim:         int   = 32,
                 dropout:            float = 0.1):
        super().__init__()
        self.chunk_size  = chunk_size
        self.latent_dim  = latent_dim
        self.action_dim  = action_dim

        # ── CVAE encoder ──────────────────────────────────────────────
        self.cvae_encoder = CVAEEncoder(
            obs_dim, action_dim, chunk_size, d_model,
            nhead, num_encoder_layers, latent_dim, dropout)

        # ── Transformer decoder (action generator) ────────────────────
        # memory tokens: [obs_token, z_token]
        self.obs_proj    = nn.Linear(obs_dim,   d_model)
        self.z_proj      = nn.Linear(latent_dim, d_model)

        # Learned action queries
        self.action_queries = nn.Embedding(chunk_size, d_model)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model, nhead, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_decoder_layers)

        self.action_head = nn.Linear(d_model, action_dim)
        self.pe          = SinusoidalPE(d_model)

        self._init_decoder_weights()

    def _init_decoder_weights(self):
        for m in [self.obs_proj, self.z_proj, self.action_head]:
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
        nn.init.normal_(self.action_queries.weight, std=0.02)

    # ------------------------------------------------------------------

    @staticmethod
    def reparameterise(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    # ------------------------------------------------------------------

    def _decode(self, obs: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """
        obs : (B, obs_dim)
        z   : (B, latent_dim)
        Returns predicted action chunk (B, chunk_size, action_dim)
        """
        B = obs.shape[0]

        obs_tok = self.obs_proj(obs).unsqueeze(1)   # (B, 1, D)
        z_tok   = self.z_proj(z).unsqueeze(1)       # (B, 1, D)
        memory  = torch.cat([obs_tok, z_tok], dim=1) # (B, 2, D)

        queries = self.action_queries.weight          # (k, D)
        queries = queries.unsqueeze(0).expand(B, -1, -1)  # (B, k, D)
        queries = self.pe(queries)

        decoded  = self.decoder(queries, memory)     # (B, k, D)
        actions  = self.action_head(decoded)         # (B, k, action_dim)
        return actions

    # ------------------------------------------------------------------

    def forward(self, obs: torch.Tensor,
                actions: torch.Tensor | None = None):
        """
        Training   : pass obs + actions  → pred_actions, mu, logvar
        Inference  : pass obs only       → pred_actions, mu=0, logvar=0
        """
        if actions is not None:
            mu, logvar = self.cvae_encoder(obs, actions)
            z          = self.reparameterise(mu, logvar)
        else:
            B      = obs.shape[0]
            mu     = torch.zeros(B, self.latent_dim, device=obs.device)
            logvar = torch.zeros(B, self.latent_dim, device=obs.device)
            z      = mu

        pred_actions = self._decode(obs, z)
        return pred_actions, mu, logvar

    # ------------------------------------------------------------------

    @torch.no_grad()
    def infer(self, obs: torch.Tensor) -> torch.Tensor:
        """Inference-only shortcut. obs can be unbatched (obs_dim,)."""
        unbatched = obs.dim() == 1
        if unbatched:
            obs = obs.unsqueeze(0)
        pred, _, _ = self.forward(obs)
        if unbatched:
            pred = pred.squeeze(0)
        return pred   # (chunk_size, action_dim) or (B, chunk_size, action_dim)


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def act_loss(pred_actions:  torch.Tensor,
             target_actions: torch.Tensor,
             mu:            torch.Tensor,
             logvar:        torch.Tensor,
             kl_weight:     float = 10.0,
             l1_weight:     float = 1.0):
    """
    ACT training loss = L1_reconstruction + β·KL_divergence

    Shapes
    ------
    pred_actions, target_actions : (B, chunk_size, action_dim)
    mu, logvar                   : (B, latent_dim)
    """
    # L1 reconstruction loss
    l1 = F.l1_loss(pred_actions, target_actions)

    # KL divergence  D_KL( q(z|obs,a) || N(0,I) )
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    total = l1_weight * l1 + kl_weight * kl
    return total, l1, kl
