"""DreamTeam4D: structured social-context forecasting of group 3D motion.

Input  : observed per-player SMPL motion ``[B, P, T_obs, 147]``
         (24 x 6D joint rotations = 144, followed by a normalized root translation = 3),
         plus a per-player ground-plane gaze direction ``[B, P, T_obs, 2]``.
Output : forecast motion ``[B, P, T_fut, 147]`` in the same representation.

Keypoint datasets without SMPL (e.g. Wusi) use ``pose_representation="keypoints"``: the pose
part is then ``J x 3`` root-relative joint positions (``pose_dim = 3J``) and the decoder's
facing direction comes from left / right joint pairs instead of the root rotation.

Encoder
    1. Per-player temporal self-motion encoder (separate pose / translation projections
       followed by a Transformer encoder).
    2. Per-frame structured social context: two cross-player attention branches,
       a *local* branch biased by relative position and distance, and a *gaze* branch
       biased by how directly each player looks at every other player. The branches
       are gated and fused back into each player's token.
    3. Post-context temporal Transformer; the sequence is mean-pooled to
       ``T_obs / temporal_factor`` memory tokens plus one summary token per player.

Decoder
    Autoregressive Transformer decoder. Every step runs causal self-attention,
    cross-attention to the player's encoder memory, and the same local + gaze
    structured social context across players, using the positions and root
    orientations predicted so far. After each layer's social context, a latent
    variable ``z`` (conditional VAE) adds a residual update to every player's token:
    ``z`` comes from the learned prior ``p(z | h)`` at inference and from the
    posterior ``q(z | h, future)`` during training. A regression head predicts
    per-step pose and translation residuals.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


POSE_DIM = 24 * 6
TRANS_DIM = 3
MOTION_DIM = POSE_DIM + TRANS_DIM
ROOT_ORIENT_DIM = 6
GAZE_DIM = 2


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def _split_heads(x: torch.Tensor, num_heads: int) -> torch.Tensor:
    """[N, P, H] -> [N, heads, P, H // heads]."""
    n, p, h = x.shape
    return x.reshape(n, p, num_heads, h // num_heads).permute(0, 2, 1, 3)


def _inverse_softplus(value: float) -> float:
    return math.log(math.expm1(value))


def _safe_key_padding_mask(mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """Unmask one key in rows that are fully masked so softmax stays finite."""
    if mask is None:
        return None
    mask = mask.bool()
    fully_masked = mask.all(dim=1)
    if fully_masked.any():
        mask = mask.clone()
        mask[fully_masked, 0] = False
    return mask


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class CrossAttentionDecoderBlock(nn.Module):
    """Pre-LN decoder layer: causal self-attention -> cross-attention -> FFN."""

    def __init__(self, hidden_dim: int, num_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        t = x.size(1)
        causal_mask = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.norm1(x)
        x = x + self.self_attn(h, h, h, attn_mask=causal_mask, need_weights=False)[0]
        h = self.norm2(x)
        mask = _safe_key_padding_mask(memory_key_padding_mask)
        x = x + self.cross_attn(h, memory, memory, key_padding_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.norm3(x))


class _BiasedPlayerAttention(nn.Module):
    """Multi-head attention across players with an additive pairwise logit bias."""

    def __init__(self, hidden_dim: int, num_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.norm_q = nn.LayerNorm(hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)

    def _attend(
        self,
        tokens: torch.Tensor,
        biases: tuple,
        pair_invalid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n, p, _ = tokens.shape
        q = _split_heads(self.q_proj(self.norm_q(tokens)), self.num_heads)
        k = _split_heads(self.k_proj(tokens), self.num_heads)
        v = _split_heads(self.v_proj(tokens), self.num_heads)
        logits = torch.einsum("nhid,nhjd->nhij", q, k) / math.sqrt(self.head_dim)
        for bias in biases:  # [N, heads or 1, P, P]
            logits = logits + bias

        row_all_invalid = pair_invalid.all(dim=-1)
        safe_pair_invalid = pair_invalid.clone()
        if row_all_invalid.any():
            safe_pair_invalid[row_all_invalid, 0] = False
        logits = logits.masked_fill(safe_pair_invalid.unsqueeze(1), torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits, dim=-1).masked_fill(pair_invalid.unsqueeze(1), 0.0)
        weights = self.dropout(weights)

        context = torch.einsum("nhij,nhjd->nhid", weights, v)
        context = self.out_proj(context.permute(0, 2, 1, 3).reshape(n, p, self.hidden_dim))
        return context.masked_fill(row_all_invalid.unsqueeze(-1), 0.0), weights


class LocalPlayerAttention(_BiasedPlayerAttention):
    """Local branch: bias = learned projection of relative position - d^2 / (2 sigma^2)."""

    def __init__(self, hidden_dim: int, num_heads: int = 8, dropout: float = 0.1, sigma_local_init: float = 1.0) -> None:
        super().__init__(hidden_dim, num_heads, dropout)
        self.rel_pos_proj = nn.Linear(2, num_heads)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.log_sigma_local = nn.Parameter(torch.tensor(math.log(max(float(sigma_local_init), 1e-3))))

    def forward(
        self,
        tokens: torch.Tensor,
        relative_position: torch.Tensor,
        distance: torch.Tensor,
        pair_invalid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sigma = self.log_sigma_local.exp().clamp_min(1e-3)
        relative_bias = self.rel_pos_proj(relative_position).permute(0, 3, 1, 2)
        distance_bias = (-distance.square() / (2.0 * sigma.square())).unsqueeze(1)
        return self._attend(tokens, (relative_bias, distance_bias), pair_invalid)


class GazePlayerAttention(_BiasedPlayerAttention):
    """Gaze branch: bias = beta_angle * cos(gaze, bearing) - beta_distance * distance."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        beta_angle_init: float = 1.0,
        beta_distance_init: float = 0.1,
    ) -> None:
        super().__init__(hidden_dim, num_heads, dropout)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.beta_angle_raw = nn.Parameter(torch.tensor(_inverse_softplus(max(float(beta_angle_init), 1e-3))))
        self.beta_distance_raw = nn.Parameter(torch.tensor(_inverse_softplus(max(float(beta_distance_init), 1e-3))))

    def forward(
        self,
        tokens: torch.Tensor,
        gaze_alignment: torch.Tensor,
        distance: torch.Tensor,
        pair_invalid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bias = F.softplus(self.beta_angle_raw) * gaze_alignment - F.softplus(self.beta_distance_raw) * distance
        return self._attend(tokens, (bias.unsqueeze(1),), pair_invalid)


class DecoderLatentLayer(nn.Module):
    """Conditional-VAE residual on decoder tokens.

    ``h`` -> ``h + f([z, h])`` with ``z ~ q(z | h, h_future)`` when the future token is given
    (training) and ``z ~ p(z | h)`` otherwise, with the prior's standard deviation scaled by
    ``temperature`` (0 = prior mean).
    """

    def __init__(self, hidden_dim: int, latent_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.posterior_enc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, latent_dim * 2),
        )
        self.prior_enc = nn.Linear(hidden_dim, latent_dim * 2)
        self.z_decoder = nn.Sequential(
            nn.Linear(latent_dim + hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim),
        )
        nn.init.normal_(self.z_decoder[-1].weight, std=1e-3)
        nn.init.zeros_(self.z_decoder[-1].bias)

    def forward(
        self, h: torch.Tensor, future: Optional[torch.Tensor] = None, temperature: float = 0.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """h, future: [N, H] -> (updated h [N, H], KL(q || p) averaged over entries)."""
        mu_p, logvar_p = self.prior_enc(h).chunk(2, dim=-1)
        if future is not None:
            mu_q, logvar_q = self.posterior_enc(torch.cat([h, future], dim=-1)).chunk(2, dim=-1)
            z = mu_q + torch.randn_like(mu_q) * (0.5 * logvar_q).exp()
            kl = 0.5 * (
                logvar_p - logvar_q - 1.0 + (logvar_q - logvar_p).exp() + (mu_q - mu_p).square() * (-logvar_p).exp()
            ).mean()
        else:
            z = mu_p
            if temperature > 0:
                z = z + torch.randn_like(mu_p) * (0.5 * logvar_p).exp() * temperature
            kl = h.new_zeros(())
        return h + self.z_decoder(torch.cat([z, h], dim=-1)), kl


def _pairwise_geometry(position: torch.Tensor, gaze: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """position, gaze: [N, P, 2] -> relative position [N,P,P,2], distance [N,P,P], gaze alignment [N,P,P]."""
    relative_position = position.unsqueeze(1) - position.unsqueeze(2)
    distance = relative_position.norm(dim=-1).clamp_min(1e-6)
    bearing = relative_position / distance.unsqueeze(-1)
    gaze_alignment = (gaze.unsqueeze(2) * bearing).sum(dim=-1)
    return relative_position, distance, gaze_alignment


# ---------------------------------------------------------------------------
# DreamTeam4D
# ---------------------------------------------------------------------------


class DreamTeam4D(nn.Module):
    def __init__(
        self,
        input_steps: int = 150,
        future_steps: int = 50,
        hidden_dim: int = 512,
        num_heads: int = 8,
        dropout: float = 0.1,
        pre_context_encoder_layers: int = 3,
        post_context_encoder_layers: int = 4,
        num_decoder_layers: int = 3,
        temporal_factor: int = 4,
        max_seq_len: int = 512,
        sigma_local_init: float = 1.0,
        beta_angle_init: float = 1.0,
        beta_distance_init: float = 0.1,
        latent_dim: int = 32,
        pose_representation: str = "smpl",
        pose_dim: int = POSE_DIM,
        facing_left_joints: Sequence[int] = (),
        facing_right_joints: Sequence[int] = (),
    ) -> None:
        super().__init__()
        if pose_representation not in {"smpl", "keypoints"}:
            raise ValueError(f"pose_representation must be 'smpl' or 'keypoints', got {pose_representation!r}")
        if pose_representation == "smpl" and int(pose_dim) != POSE_DIM:
            raise ValueError(f"SMPL poses are {POSE_DIM}-D (24 x 6D), got pose_dim={pose_dim}")
        if pose_representation == "keypoints" and (int(pose_dim) % 3 or not facing_left_joints or not facing_right_joints):
            raise ValueError("keypoints need pose_dim = 3 x joints and facing_left_joints / facing_right_joints")
        self.pose_representation = pose_representation
        self.pose_dim = int(pose_dim)
        self.motion_dim = self.pose_dim + TRANS_DIM
        self.facing_left_joints = tuple(int(j) for j in facing_left_joints)
        self.facing_right_joints = tuple(int(j) for j in facing_right_joints)
        self.input_steps = int(input_steps)
        self.future_steps = int(future_steps)
        self.hidden_dim = h = int(hidden_dim)
        self.temporal_factor = int(temporal_factor)
        self.memory_steps = self.input_steps // self.temporal_factor
        n_dec = max(1, int(num_decoder_layers))

        def local_attn() -> LocalPlayerAttention:
            return LocalPlayerAttention(h, num_heads, dropout, sigma_local_init)

        def gaze_attn() -> GazePlayerAttention:
            return GazePlayerAttention(h, num_heads, dropout, beta_angle_init, beta_distance_init)

        def fusion_mlp() -> nn.Sequential:
            mlp = nn.Sequential(nn.Linear(h * 3, h * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(h * 2, h))
            nn.init.normal_(mlp[-1].weight, std=1e-3)
            nn.init.zeros_(mlp[-1].bias)
            return mlp

        def temporal_encoder(num_layers: int, final_norm: bool) -> nn.TransformerEncoder:
            layer = nn.TransformerEncoderLayer(
                d_model=h, nhead=num_heads, dim_feedforward=h * 4,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            )
            return nn.TransformerEncoder(
                layer, num_layers=int(num_layers), norm=nn.LayerNorm(h) if final_norm else None, enable_nested_tensor=False,
            )

        # Decoder step tokens and regression head.
        self.frame_pose_token_proj = nn.Linear(self.pose_dim, h)
        self.frame_trans_token_proj = nn.Linear(TRANS_DIM, h)
        self.frame_dpose_token_proj = nn.Linear(self.pose_dim, h)
        self.frame_dtrans_token_proj = nn.Linear(TRANS_DIM, h)
        self.frame_token_merge = nn.Linear(h * 4, h)
        self.regressor_head = nn.Sequential(
            nn.Linear(h + self.pose_dim * 2 + TRANS_DIM * 2, h), nn.GELU(), nn.LayerNorm(h), nn.Dropout(dropout),
            nn.Linear(h, h), nn.GELU(), nn.LayerNorm(h), nn.Dropout(dropout),
        )
        self.decpose = nn.Linear(h, self.pose_dim)
        self.dectrans = nn.Linear(h, TRANS_DIM)

        # Encoder stage 2: structured social context.
        self.local_attn = local_attn()
        self.gaze_attn = gaze_attn()
        self.local_gate = nn.Linear(h * 2, h)
        self.gaze_gate = nn.Linear(h * 2, h)
        self.fusion_mlp = fusion_mlp()
        self.fusion_norm = nn.LayerNorm(h)

        # Encoder stage 3: post-context temporal encoder.
        self.post_context_pos_enc = SinusoidalPositionalEncoding(h, max_len=max_seq_len)
        self.post_context_temporal_encoder = temporal_encoder(post_context_encoder_layers, final_norm=True)

        # Decoder.
        self.frame_pos_enc = SinusoidalPositionalEncoding(h, max_len=max_seq_len)
        self.decoder_layers = nn.ModuleList([CrossAttentionDecoderBlock(h, num_heads, dropout) for _ in range(n_dec)])
        self.dec_local_attn = nn.ModuleList([local_attn() for _ in range(n_dec)])
        self.dec_gaze_attn = nn.ModuleList([gaze_attn() for _ in range(n_dec)])
        self.dec_local_gate = nn.ModuleList([nn.Linear(h * 2, h) for _ in range(n_dec)])
        self.dec_gaze_gate = nn.ModuleList([nn.Linear(h * 2, h) for _ in range(n_dec)])
        self.dec_fusion_mlp = nn.ModuleList([fusion_mlp() for _ in range(n_dec)])
        self.dec_fusion_norm = nn.ModuleList([nn.LayerNorm(h) for _ in range(n_dec)])
        self.dec_cvae = nn.ModuleList([DecoderLatentLayer(h, int(latent_dim), dropout) for _ in range(n_dec)])
        self.gt_feat_proj = nn.Linear(self.motion_dim, h)   # future motion -> token, for the posterior

        # Encoder stage 1: per-player self-motion encoder.
        self.pose_proj = nn.Linear(self.pose_dim, h)
        self.trans_proj = nn.Linear(TRANS_DIM, h)
        self.frame_merge_proj = nn.Linear(h * 2, h)
        self.sep_pos_enc = SinusoidalPositionalEncoding(h, max_len=max_seq_len)
        self.sep_feature_encoder = temporal_encoder(pre_context_encoder_layers, final_norm=False)

        self._tf_feat: Optional[torch.Tensor] = None
        self._tf_mask: Optional[torch.Tensor] = None

    @classmethod
    def from_config(cls, model_cfg: dict, input_steps: int, future_steps: int) -> "DreamTeam4D":
        keys = (
            "hidden_dim", "num_heads", "dropout", "pre_context_encoder_layers",
            "post_context_encoder_layers", "num_decoder_layers", "temporal_factor",
            "max_seq_len", "sigma_local_init", "beta_angle_init", "beta_distance_init", "latent_dim",
            "pose_representation", "pose_dim", "facing_left_joints", "facing_right_joints",
        )
        return cls(input_steps=input_steps, future_steps=future_steps, **{k: model_cfg[k] for k in keys if k in model_cfg})

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _temporal_transformer(
        tokens: torch.Tensor,
        invalid_mask: Optional[torch.Tensor],
        positional_encoding: nn.Module,
        encoder: nn.Module,
    ) -> torch.Tensor:
        """Encode [BP, T, H] while handling players that are padded for the whole window."""
        tokens = positional_encoding(tokens)
        if invalid_mask is None:
            return encoder(tokens)
        mask = invalid_mask.bool()
        tokens = tokens.masked_fill(mask.unsqueeze(-1), 0.0)
        fully_invalid = mask.all(dim=1)
        safe_mask = mask
        if fully_invalid.any():
            safe_mask = mask.clone()
            safe_mask[fully_invalid, 0] = False
        encoded = encoder(tokens, src_key_padding_mask=safe_mask).masked_fill(mask.unsqueeze(-1), 0.0)
        if fully_invalid.any():
            encoded = encoded.clone()
            encoded[fully_invalid] = 0.0
        return encoded

    @staticmethod
    def _last_valid(sequence: torch.Tensor, invalid_mask: Optional[torch.Tensor]) -> torch.Tensor:
        """Last valid element of each [BP, T, H] row (zeros if none)."""
        if invalid_mask is None:
            return sequence[:, -1]
        bp, t, _ = sequence.shape
        positions = torch.arange(t, device=sequence.device).expand(bp, -1)
        last = positions.masked_fill(invalid_mask.bool(), -1).max(dim=1).values
        result = sequence[torch.arange(bp, device=sequence.device), last.clamp_min(0)]
        return result.masked_fill(last.lt(0).unsqueeze(-1), 0.0)

    @staticmethod
    def _pool_memory(
        sequence: torch.Tensor,
        invalid_mask: Optional[torch.Tensor],
        output_steps: int,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Mask-aware adaptive mean pooling [B, P, T, H] -> [B, P, C, H]."""
        b, p, t, h = sequence.shape
        flat = sequence.reshape(b * p, t, h).transpose(1, 2)
        if invalid_mask is None:
            pooled = F.adaptive_avg_pool1d(flat, output_steps).transpose(1, 2)
            return pooled.reshape(b, p, output_steps, h), None
        valid = (~invalid_mask.bool().reshape(b * p, t)).to(flat.dtype).unsqueeze(1)
        numerator = F.adaptive_avg_pool1d(flat * valid, output_steps)
        denominator = F.adaptive_avg_pool1d(valid, output_steps)
        pooled = (numerator / denominator.clamp_min(1e-6)).transpose(1, 2)
        pooled_invalid = denominator.squeeze(1).eq(0)
        pooled = pooled.masked_fill(pooled_invalid.unsqueeze(-1), 0.0)
        return pooled.reshape(b, p, output_steps, h), pooled_invalid.reshape(b, p, output_steps)

    @staticmethod
    def _rot6d_to_gaze(r6d: torch.Tensor) -> torch.Tensor:
        """Root 6D rotation [..., 6] -> unit ground-plane (x, z) facing direction [..., 2]."""
        col0 = F.normalize(r6d[..., :3], dim=-1)
        b = r6d[..., 3:6]
        col1 = F.normalize(b - (b * col0).sum(-1, keepdim=True) * col0, dim=-1)
        forward = torch.linalg.cross(col0, col1)
        return F.normalize(forward[..., [0, 2]], dim=-1)

    def _pose_to_gaze(self, pose: torch.Tensor) -> torch.Tensor:
        """Decoder pose state [N, pose_dim] -> unit ground-plane facing direction [N, 2]."""
        if self.pose_representation == "smpl":
            return self._rot6d_to_gaze(pose[:, :ROOT_ORIENT_DIM])
        joints = pose.reshape(pose.shape[0], -1, 3)
        across = joints[:, list(self.facing_left_joints)].sum(1) - joints[:, list(self.facing_right_joints)].sum(1)
        return F.normalize(torch.stack([-across[:, 2], across[:, 0]], dim=-1), dim=-1)

    def _social_fusion(
        self,
        tokens: torch.Tensor,
        position: torch.Tensor,
        gaze: torch.Tensor,
        invalid: torch.Tensor,
        gaze_invalid: torch.Tensor,
        local_attn: LocalPlayerAttention,
        gaze_attn: GazePlayerAttention,
        local_gate: nn.Linear,
        gaze_gate: nn.Linear,
        fusion_mlp: nn.Sequential,
        fusion_norm: nn.LayerNorm,
    ) -> tuple[torch.Tensor, dict]:
        """Local + gaze structured context over players. tokens: [N, P, H]; masks: [N, P]."""
        p = tokens.shape[1]
        eye = torch.eye(p, dtype=torch.bool, device=tokens.device).unsqueeze(0)
        pair_invalid_local = eye | invalid.unsqueeze(2) | invalid.unsqueeze(1)
        pair_invalid_gaze = eye | gaze_invalid.unsqueeze(2) | gaze_invalid.unsqueeze(1)
        relative_position, distance, gaze_alignment = _pairwise_geometry(position, gaze)

        local_ctx, local_w = local_attn(tokens, relative_position, distance, pair_invalid_local)
        gaze_ctx, gaze_w = gaze_attn(tokens, gaze_alignment, distance, pair_invalid_gaze)
        lg = torch.sigmoid(local_gate(torch.cat([tokens, local_ctx], dim=-1)))
        gg = torch.sigmoid(gaze_gate(torch.cat([tokens, gaze_ctx], dim=-1)))
        update = fusion_mlp(torch.cat([tokens, lg * local_ctx, gg * gaze_ctx], dim=-1))
        fused = fusion_norm(tokens + update).masked_fill(invalid.unsqueeze(-1), 0.0)
        return fused, {"local_attention": local_w, "gaze_attention": gaze_w, "local_gate": lg, "gaze_gate": gg}

    # ------------------------------------------------------------------
    # Encoder
    # ------------------------------------------------------------------

    def encode(
        self,
        motion: torch.Tensor,
        invalid_mask: Optional[torch.Tensor],
        gaze_direction: torch.Tensor,
        gaze_invalid_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        b, p, t, _ = motion.shape
        h = self.hidden_dim
        invalid = invalid_mask.bool() if invalid_mask is not None else torch.zeros(b, p, t, dtype=torch.bool, device=motion.device)
        temporal_mask = invalid.reshape(b * p, t) if invalid_mask is not None else None

        gaze = torch.nan_to_num(gaze_direction.to(motion), nan=0.0, posinf=0.0, neginf=0.0)
        gaze_invalid = invalid
        if gaze_invalid_mask is not None:
            gaze = gaze.masked_fill(gaze_invalid_mask.bool().unsqueeze(-1), 0.0)
            gaze_invalid = invalid | gaze_invalid_mask.bool()
        gaze = gaze / gaze.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        # Stage 1: per-player temporal self-motion encoding.
        frame_tokens = self.frame_merge_proj(
            torch.cat([self.pose_proj(motion[..., :self.pose_dim]), self.trans_proj(motion[..., self.pose_dim:])], dim=-1)
        ).reshape(b * p, t, h)
        self_feature = self._temporal_transformer(frame_tokens, temporal_mask, self.sep_pos_enc, self.sep_feature_encoder)
        if temporal_mask is not None:
            self_feature = self_feature.masked_fill(temporal_mask.unsqueeze(-1), 0.0)
        self_feature = self_feature.reshape(b, p, t, h)

        # Stage 2: per-frame structured social context (ground plane = x, z).
        def per_frame(x: torch.Tensor) -> torch.Tensor:
            return x.transpose(1, 2).reshape(b * t, p, *x.shape[3:])

        fused, attn = self._social_fusion(
            per_frame(self_feature),
            per_frame(motion[..., [self.pose_dim, self.pose_dim + 2]]),
            per_frame(gaze),
            per_frame(invalid),
            per_frame(gaze_invalid),
            self.local_attn, self.gaze_attn, self.local_gate, self.gaze_gate, self.fusion_mlp, self.fusion_norm,
        )
        fused = fused.reshape(b, t, p, h).transpose(1, 2)

        # Stage 3: post-context temporal encoder + pooled memory.
        post = self._temporal_transformer(
            fused.reshape(b * p, t, h), temporal_mask, self.post_context_pos_enc, self.post_context_temporal_encoder
        )
        summary = self._last_valid(post, temporal_mask).reshape(b, p, h)
        post = post.reshape(b, p, t, h)
        pooled, pooled_invalid = self._pool_memory(post, invalid if invalid_mask is not None else None, self.memory_steps)

        heads = self.local_attn.num_heads
        return {
            "summary": summary,
            "player_mask": invalid.all(dim=-1) if invalid_mask is not None else None,
            "memory": pooled,
            "memory_invalid": pooled_invalid,
            "encoder_local_attention": attn["local_attention"].reshape(b, t, heads, p, p),
            "encoder_gaze_attention": attn["gaze_attention"].reshape(b, t, heads, p, p),
        }

    # ------------------------------------------------------------------
    # Decoder
    # ------------------------------------------------------------------

    def _last_two_frames(self, motion: torch.Tensor, invalid_mask: Optional[torch.Tensor]):
        """Decoder initial state from the last two valid observed frames of each player."""
        b, p, t, _ = motion.shape
        flat = motion.reshape(b * p, t, self.motion_dim)
        valid = (
            torch.ones(b * p, t, dtype=torch.bool, device=motion.device)
            if invalid_mask is None
            else ~invalid_mask.reshape(b * p, t).bool()
        )
        rows = torch.arange(b * p, device=motion.device)
        positions = torch.arange(t, device=motion.device).expand(b * p, -1)
        last_idx = positions.masked_fill(~valid, -1).max(dim=-1).values
        has_last = last_idx >= 0
        safe_last = last_idx.clamp_min(0)
        prev_idx = positions.masked_fill(~(valid & (positions < safe_last.unsqueeze(-1))), -1).max(dim=-1).values
        has_prev = prev_idx >= 0
        safe_prev = torch.where(has_prev, prev_idx, safe_last)

        last = flat[rows, safe_last].masked_fill(~has_last.unsqueeze(-1), 0.0)
        prev = flat[rows, safe_prev].masked_fill(~has_last.unsqueeze(-1), 0.0)
        has_delta = (has_last & has_prev).unsqueeze(-1)
        delta = (last - prev).masked_fill(~has_delta, 0.0)
        return last[:, :self.pose_dim], last[:, self.pose_dim:], delta[:, :self.pose_dim], delta[:, self.pose_dim:]

    def _decoder_stack(
        self,
        sequence: torch.Tensor,
        memory: torch.Tensor,
        memory_mask: Optional[torch.Tensor],
        player_mask: Optional[torch.Tensor],
        b: int,
        p: int,
        position_xz: torch.Tensor,
        gaze_xz: torch.Tensor,
        future_tokens: Optional[torch.Tensor],
        temperature: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """sequence: [BP, t, H]; position_xz / gaze_xz: [B*t, P, 2]; future_tokens: [B*t, P, H] or None.

        Returns the updated sequence and the summed KL of the latent layers."""
        h = self.hidden_dim
        kl = sequence.new_zeros(())
        t_len = sequence.size(1)
        if player_mask is not None:
            step_mask = player_mask.unsqueeze(1).expand(b, t_len, p).reshape(b * t_len, p)
        else:
            step_mask = torch.zeros(b * t_len, p, dtype=torch.bool, device=sequence.device)
        for l, layer in enumerate(self.decoder_layers):
            sequence = layer(sequence, memory, memory_mask)
            per_step = sequence.reshape(b, p, t_len, h).transpose(1, 2).reshape(b * t_len, p, h)
            per_step, _ = self._social_fusion(
                per_step, position_xz, gaze_xz, step_mask, step_mask,
                self.dec_local_attn[l], self.dec_gaze_attn[l], self.dec_local_gate[l],
                self.dec_gaze_gate[l], self.dec_fusion_mlp[l], self.dec_fusion_norm[l],
            )
            future = future_tokens.reshape(-1, h) if future_tokens is not None else None
            per_step, kl_l = self.dec_cvae[l](per_step.reshape(-1, h), future, temperature)
            kl = kl + kl_l
            sequence = per_step.reshape(b, t_len, p, h).transpose(1, 2).reshape(b * p, t_len, h)
        return sequence, kl

    def _teacher_force(self, step, pose, trans, dpose, dtrans, prev_pose, prev_trans):
        """Replace masked (player, step) predictions by ground truth (counterfactual rollouts)."""
        if self._tf_feat is None:
            return pose, trans, dpose, dtrans
        bp = pose.shape[0]
        gt = self._tf_feat[:, :, step].reshape(bp, self.motion_dim)
        m = self._tf_mask[:, :, step].reshape(bp, 1)
        gt_pose, gt_trans = gt[:, :self.pose_dim], gt[:, self.pose_dim:]
        return (
            torch.where(m, gt_pose, pose),
            torch.where(m, gt_trans, trans),
            torch.where(m, gt_pose - prev_pose, dpose),
            torch.where(m, gt_trans - prev_trans, dtrans),
        )

    def decode(
        self,
        motion: torch.Tensor,
        invalid_mask: Optional[torch.Tensor],
        enc: dict,
        future_motion: Optional[torch.Tensor] = None,
        temperature: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Roll out the forecast. Returns ``([B, P, T_fut, 147], KL)``; the KL is 0 without ``future_motion``."""
        b, p = motion.shape[:2]
        bp, h = b * p, self.hidden_dim
        c = enc["memory"].shape[2]

        memory = torch.cat(
            [self.frame_pos_enc(enc["memory"].reshape(bp, c, h)), enc["summary"].reshape(bp, 1, h)], dim=1
        )
        memory_mask = None
        if enc["memory_invalid"] is not None:
            memory_mask = torch.cat([enc["memory_invalid"].reshape(bp, c), enc["player_mask"].reshape(bp, 1)], dim=1)

        # Decoder position k is paired with the future frame it predicts (posterior input).
        future_tokens = None
        if future_motion is not None:
            future_tokens = self.gt_feat_proj(future_motion.detach().reshape(bp, self.future_steps, self.motion_dim))
        kl = motion.new_zeros(())

        pose, trans, dpose, dtrans = self._last_two_frames(motion, invalid_mask)
        tokens, outputs, trans_hist, gaze_hist = [], [], [], []
        for step in range(self.future_steps):
            # Position k of the decoder sequence sees the state after step k - 1
            # (position 0 = last observed frame).
            trans_hist.append(trans)
            gaze_hist.append(self._pose_to_gaze(pose))
            tokens.append(self.frame_token_merge(torch.cat([
                self.frame_pose_token_proj(pose),
                self.frame_trans_token_proj(trans),
                self.frame_dpose_token_proj(dpose),
                self.frame_dtrans_token_proj(dtrans),
            ], dim=-1)))
            t_len = step + 1
            sequence = self.frame_pos_enc(torch.stack(tokens, dim=1))
            position_xz = torch.stack(trans_hist, 1).reshape(b, p, t_len, 3).transpose(1, 2).reshape(b * t_len, p, 3)[..., [0, 2]]
            gaze_xz = torch.stack(gaze_hist, 1).reshape(b, p, t_len, 2).transpose(1, 2).reshape(b * t_len, p, 2)
            step_future = None
            if future_tokens is not None:
                step_future = future_tokens[:, :t_len].reshape(b, p, t_len, h).transpose(1, 2).reshape(b * t_len, p, h)

            def stack(s, x, g, f):
                return self._decoder_stack(s, memory, memory_mask, enc["player_mask"], b, p, x, g, f, temperature)

            if self.training:
                sequence, kl_step = torch.utils.checkpoint.checkpoint(
                    stack, sequence, position_xz, gaze_xz, step_future, use_reentrant=False
                )
            else:
                sequence, kl_step = stack(sequence, position_xz, gaze_xz, step_future)
            kl = kl + kl_step

            hidden = self.regressor_head(torch.cat([sequence[:, -1], pose, trans, dpose, dtrans], dim=-1))
            new_dpose, new_dtrans = self.decpose(hidden), self.dectrans(hidden)
            new_pose, new_trans, new_dpose, new_dtrans = self._teacher_force(
                step, pose + new_dpose, trans + new_dtrans, new_dpose, new_dtrans, pose, trans
            )
            outputs.append(torch.cat([new_pose, new_trans], dim=-1))
            pose, trans, dpose, dtrans = new_pose, new_trans, new_dpose, new_dtrans

        return torch.stack(outputs, dim=1).reshape(b, p, self.future_steps, self.motion_dim), kl

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        motion: torch.Tensor,
        gaze_direction: torch.Tensor,
        invalid_mask: Optional[torch.Tensor] = None,
        gaze_invalid_mask: Optional[torch.Tensor] = None,
        teacher_force_motion: Optional[torch.Tensor] = None,
        teacher_force_mask: Optional[torch.Tensor] = None,
        future_motion: Optional[torch.Tensor] = None,
        temperature: float = 0.0,
        return_aux: bool = False,
    ):
        """Forecast group motion.

        Args:
            motion: observed motion ``[B, P, T_obs, 147]``.
            gaze_direction: ground-plane gaze direction ``[B, P, T_obs, 2]``.
            invalid_mask: ``[B, P, T_obs]``, True where a player/frame is missing.
            gaze_invalid_mask: ``[B, P, T_obs]``, True where the gaze direction is missing.
            teacher_force_motion / teacher_force_mask: optional ``[B, P, T_fut, 147]`` and
                ``[B, P, T_fut]``. Masked entries are replaced by the given motion during the
                rollout, e.g. to ask how the group reacts to one player's chosen action.
            future_motion: ground-truth future ``[B, P, T_fut, 147]`` (training): the latent is drawn
                from the posterior and ``aux["kl"]`` holds the KL to the prior.
            temperature: without ``future_motion``, the latent is the prior mean (0, default)
                or a prior sample with its standard deviation scaled by ``temperature``
                (1 = sample from the prior). Call repeatedly for several futures.
            return_aux: also return an aux dict with the encoder attention maps and ``kl``.

        Returns:
            Forecast ``[B, P, T_fut, 147]`` (and the aux dict when ``return_aux``).
        """
        b, p, t, d = motion.shape
        if (t, d) != (self.input_steps, self.motion_dim):
            raise ValueError(f"Expected motion [B,P,{self.input_steps},{self.motion_dim}], got {tuple(motion.shape)}")
        if gaze_direction.shape != (b, p, t, GAZE_DIM):
            raise ValueError(f"Expected gaze_direction {(b, p, t, GAZE_DIM)}, got {tuple(gaze_direction.shape)}")
        if (teacher_force_motion is None) != (teacher_force_mask is None):
            raise ValueError("teacher_force_motion and teacher_force_mask must be given together")

        enc = self.encode(motion, invalid_mask, gaze_direction, gaze_invalid_mask)
        self._tf_feat = teacher_force_motion
        self._tf_mask = teacher_force_mask.bool() if teacher_force_mask is not None else None
        try:
            prediction, kl = self.decode(motion, invalid_mask, enc, future_motion, temperature)
        finally:
            self._tf_feat = self._tf_mask = None
        if return_aux:
            aux = {k: v for k, v in enc.items() if k.startswith("encoder_")}
            aux["kl"] = kl
            return prediction, aux
        return prediction
