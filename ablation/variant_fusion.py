"""Gated fusion ablation variants (including Arise, SpatialGlue, and CAGE fusion modules)."""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

from .base_modules import BaseDualGateContainer, GatedAttentionFusion


class ConcatLinearFusion(nn.Module):
    """Concat + Linear fusion from Arise.py (no gating)."""

    def __init__(self, dim: int = 64):
        super().__init__()
        self.proj = nn.Linear(2 * dim, dim)

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> Tuple[torch.Tensor, None]:
        return self.proj(torch.cat([z1, z2], dim=1)), None


class MeanFusion(nn.Module):
    """Parameter-free mean fusion."""

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> Tuple[torch.Tensor, None]:
        return 0.5 * (z1 + z2), None


class SpatialGlueAttentionFusion(nn.Module):
    """Modality AttentionLayer adapted from SpatialGlue.py."""

    def __init__(self, dim: int = 64):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=True)
        self.v = nn.Linear(dim, 1, bias=False)

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        s1 = self.v(torch.tanh(self.proj(z1)))  # (N, 1)
        s2 = self.v(torch.tanh(self.proj(z2)))  # (N, 1)
        alpha = F.softmax(torch.cat([s1, s2], dim=1), dim=1)  # (N, 2)
        fused = alpha[:, 0:1] * z1 + alpha[:, 1:2] * z2
        return fused, alpha[:, 0:1]


class QKVCrossAttentionFusion(nn.Module):
    """QKV Cross-Attention fusion adapted from cage.py."""

    def __init__(self, dim: int = 64):
        super().__init__()
        self.scale = dim ** -0.5
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> Tuple[torch.Tensor, None]:
        # Cross-attend z1 (query) onto [z1, z2] keys/values per spot
        q = self.q_proj(z1).unsqueeze(1)                       # (N, 1, D)
        kv_in = torch.stack([z1, z2], dim=1)                   # (N, 2, D)
        k = self.k_proj(kv_in)                                 # (N, 2, D)
        v = self.v_proj(kv_in)                                 # (N, 2, D)
        attn = F.softmax(torch.bmm(q, k.transpose(1, 2)) * self.scale, dim=-1)  # (N, 1, 2)
        out = torch.bmm(attn, v).squeeze(1)                    # (N, D)
        return self.out_proj(out + z1), None


def _build_fusion(kind: str, dim: int) -> nn.Module:
    if kind == "gated":
        return GatedAttentionFusion(dim)
    if kind == "concat":
        return ConcatLinearFusion(dim)
    if kind == "mean":
        return MeanFusion()
    if kind == "spatialglue":
        return SpatialGlueAttentionFusion(dim)
    if kind == "qkv":
        return QKVCrossAttentionFusion(dim)
    raise ValueError(f"Unknown fusion kind: {kind}")


class _FusionAblationBase(BaseDualGateContainer):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int,
                 q_dim: int, num_clusters: int, fusion1_kind: str, fusion2_kind: str,
                 beta: float = 25.0, gamma: float = 10.0, delta: float = 1.0,
                 lambda_dec: float = 1.0, lambda_spatial: float = 0.15,
                 dropout: float = 0.0, **kwargs):
        super().__init__(
            num_clusters=num_clusters, out_channels=out_channels,
            beta=beta, gamma=gamma, delta=delta, lambda_dec=lambda_dec,
            lambda_spatial=lambda_spatial, use_dec=True,
        )
        self.dropout = dropout
        self.x_RNA1 = GCNConv(in_channels, hidden_channels)
        self.x_RNA2 = GCNConv(in_channels, hidden_channels)
        self.protein3 = GCNConv(q_dim, out_channels)
        self.sim_conv = GCNConv(hidden_channels, out_channels)
        self.dist_conv = GCNConv(hidden_channels, out_channels)

        self.fusion_layer1 = _build_fusion(fusion1_kind, out_channels)
        self.fusion_layer2 = _build_fusion(fusion2_kind, out_channels)

        self.deconv1 = nn.Linear(out_channels, hidden_channels)
        self.deconv2 = nn.Linear(hidden_channels, in_channels)
        self.deconv4 = nn.Linear(hidden_channels, q_dim)
        self.deconv5 = nn.Linear(hidden_channels, in_channels + q_dim)

    def reconstruct_joint(self, z):
        return self.deconv5(F.relu(self.deconv1(z)))

    def reconstruct_rna(self, z):
        return self.deconv2(F.relu(self.deconv1(z)))

    def reconstruct_aux(self, z):
        return self.deconv4(F.relu(self.deconv1(z)))

    def forward(self, data, compute_dec=False, p_target=None):
        xs = F.dropout(F.relu(self.x_RNA1(data.x_RNA, data.sim_edge_index, data.sim_edge_weight)),
                       self.dropout, training=self.training)
        xd = F.dropout(F.relu(self.x_RNA2(data.x_RNA, data.dist_edge_index, data.dist_edge_weight)),
                       self.dropout, training=self.training)
        x_sim = self.sim_conv(xs, data.sim_edge_index, data.sim_edge_weight)
        x_dist = self.dist_conv(xd, data.dist_edge_index, data.dist_edge_weight)
        pro = self.protein3(data.x_ADT, data.common_edge_index, data.common_edge_weight)

        fused, gate_sp = self.fusion_layer1(x_sim, x_dist)
        fused_pro, gate_mod = self.fusion_layer2(fused, pro)

        if compute_dec and self.dec is not None:
            q, kl_loss = self.dec(fused_pro, p_target)
            return x_sim, x_dist, fused, fused_pro, pro, q, kl_loss, gate_sp, gate_mod
        return x_sim, x_dist, fused, fused_pro, pro, gate_sp, gate_mod

    def compute_losses(self, data, sim_z, dist_z, fused_z, fused_pro, pro, kl_loss=None, stage=1):
        combined_raw = torch.cat([data.x_RNA, data.x_ADT], dim=1)
        l_rec = F.mse_loss(combined_raw, self.reconstruct_joint(fused_pro))
        l_sim = F.mse_loss(data.x_RNA, self.reconstruct_rna(sim_z))
        l_dist = F.mse_loss(data.x_RNA, self.reconstruct_rna(dist_z))
        l_aux = F.mse_loss(data.x_ADT, self.reconstruct_aux(pro))

        l_spatial = self.spatial_regularization_loss(fused_z, data.dist_edge_index, data.dist_edge_weight)
        reg_loss = self.param_reg_loss()

        beta_curr = self.beta if stage == 1 else (self.beta * self.stage2_beta_decay)
        total_loss = beta_curr * (l_rec + l_sim + l_dist + l_aux) + self.gamma * l_spatial + self.delta * reg_loss
        if stage == 2 and kl_loss is not None:
            total_loss = total_loss + self.lambda_dec * kl_loss
        return total_loss, l_rec, l_spatial, (kl_loss.item() if kl_loss is not None else 0.0)


class Abl_NoGate_ConcatLinear(_FusionAblationBase):
    """w/o Gated Fusion: Concat + Linear (Arise.py style) for both fusion layers."""

    def __init__(self, **kwargs):
        super().__init__(fusion1_kind="concat", fusion2_kind="concat", **kwargs)


class Abl_NoGate_Mean(_FusionAblationBase):
    """w/o Gated Fusion: Parameter-free mean pooling for both fusion layers."""

    def __init__(self, **kwargs):
        super().__init__(fusion1_kind="mean", fusion2_kind="mean", **kwargs)


class Abl_Fusion_SpatialGlueAttn(_FusionAblationBase):
    """SpatialGlue-style tanh+softmax AttentionLayer for both fusion layers."""

    def __init__(self, **kwargs):
        super().__init__(fusion1_kind="spatialglue", fusion2_kind="spatialglue", **kwargs)


class Abl_Fusion_QKVCross(_FusionAblationBase):
    """Gated fusion for RNA, QKV Cross-Attention (cage.py style) for cross-modality."""

    def __init__(self, **kwargs):
        super().__init__(fusion1_kind="gated", fusion2_kind="qkv", **kwargs)


class Abl_Gate_SpatialOnly(_FusionAblationBase):
    """Gated fusion only for within-RNA (fusion_layer1); Concat+Linear for cross-modality."""

    def __init__(self, **kwargs):
        super().__init__(fusion1_kind="gated", fusion2_kind="concat", **kwargs)


class Abl_Gate_ModalityOnly(_FusionAblationBase):
    """Concat+Linear for within-RNA; Gated fusion only for cross-modality (fusion_layer2)."""

    def __init__(self, **kwargs):
        super().__init__(fusion1_kind="concat", fusion2_kind="gated", **kwargs)
