"""Encoder depth (1/2/3 layers each) and GNN backbone (SAGEConv, GATConv, GraphConv, MLP) ablations."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_modules import BaseDualGateContainer, GatedAttentionFusion, make_gnn_layer, forward_conv


def _build_branch_layers(backbone: str, in_dim: int, hidden_dim: int,
                         out_dim: int, num_layers: int) -> nn.ModuleList:
    """Build a 1-, 2-, or 3-layer GNN/MLP encoder stack for one stream."""
    if num_layers == 1:
        return nn.ModuleList([make_gnn_layer(backbone, in_dim, out_dim)])
    if num_layers == 2:
        return nn.ModuleList([
            make_gnn_layer(backbone, in_dim, hidden_dim),
            make_gnn_layer(backbone, hidden_dim, out_dim),
        ])
    if num_layers == 3:
        return nn.ModuleList([
            make_gnn_layer(backbone, in_dim, hidden_dim),
            make_gnn_layer(backbone, hidden_dim, hidden_dim),
            make_gnn_layer(backbone, hidden_dim, out_dim),
        ])
    raise ValueError(f"Unsupported num_layers={num_layers}; expected 1, 2, or 3.")


def _run_branch(layers: nn.ModuleList, x: torch.Tensor, edge_index: torch.Tensor,
                edge_weight: torch.Tensor, dropout: float, training: bool) -> torch.Tensor:
    h = x
    for idx, layer in enumerate(layers):
        h = forward_conv(layer, h, edge_index, edge_weight)
        if idx < len(layers) - 1:
            h = F.dropout(F.relu(h), p=dropout, training=training)
    return h


class _EncoderAblationBase(BaseDualGateContainer):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int,
                 q_dim: int, num_clusters: int, backbone: str = "gcn",
                 rna_layers: int = 2, aux_layers: int = 1,
                 beta: float = 25.0, gamma: float = 10.0, delta: float = 1.0,
                 lambda_dec: float = 1.0, lambda_spatial: float = 0.15,
                 dropout: float = 0.0, **kwargs):
        super().__init__(
            num_clusters=num_clusters, out_channels=out_channels,
            beta=beta, gamma=gamma, delta=delta, lambda_dec=lambda_dec,
            lambda_spatial=lambda_spatial, use_dec=True,
        )
        self.dropout = dropout
        self.sim_branch = _build_branch_layers(backbone, in_channels, hidden_channels, out_channels, rna_layers)
        self.dist_branch = _build_branch_layers(backbone, in_channels, hidden_channels, out_channels, rna_layers)
        self.aux_branch = _build_branch_layers(backbone, q_dim, hidden_channels, out_channels, aux_layers)

        self.fusion_layer1 = GatedAttentionFusion(dim=out_channels)
        self.fusion_layer2 = GatedAttentionFusion(dim=out_channels)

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
        x_sim = _run_branch(self.sim_branch, data.x_RNA, data.sim_edge_index, data.sim_edge_weight, self.dropout, self.training)
        x_dist = _run_branch(self.dist_branch, data.x_RNA, data.dist_edge_index, data.dist_edge_weight, self.dropout, self.training)
        pro = _run_branch(self.aux_branch, data.x_ADT, data.common_edge_index, data.common_edge_weight, self.dropout, self.training)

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


class Abl_Enc_1Layer_Each(_EncoderAblationBase):
    """Uniform 1-layer GCNConv encoder on all 3 branches."""

    def __init__(self, **kwargs):
        super().__init__(backbone="gcn", rna_layers=1, aux_layers=1, **kwargs)


class Abl_Enc_2Layer_Each(_EncoderAblationBase):
    """Uniform 2-layer GCNConv encoder on all 3 branches."""

    def __init__(self, **kwargs):
        super().__init__(backbone="gcn", rna_layers=2, aux_layers=2, **kwargs)


class Abl_Enc_3Layer_Each(_EncoderAblationBase):
    """Uniform 3-layer GCNConv encoder on all 3 branches."""

    def __init__(self, **kwargs):
        super().__init__(backbone="gcn", rna_layers=3, aux_layers=3, **kwargs)


class Abl_Enc_SAGEConv(_EncoderAblationBase):
    """SAGEConv backbone (Smart.py style) with DualGate-DEC."""

    def __init__(self, **kwargs):
        super().__init__(backbone="sage", rna_layers=2, aux_layers=1, **kwargs)


class Abl_Enc_GATConv(_EncoderAblationBase):
    """GATConv backbone (Smart.py style, 2 heads) with DualGate-DEC."""

    def __init__(self, **kwargs):
        super().__init__(backbone="gat", rna_layers=2, aux_layers=1, **kwargs)


class Abl_Enc_GraphConv(_EncoderAblationBase):
    """GraphConv backbone (Smart.py style) with DualGate-DEC."""

    def __init__(self, **kwargs):
        super().__init__(backbone="graphconv", rna_layers=2, aux_layers=1, **kwargs)


class Abl_Enc_MLP(_EncoderAblationBase):
    """MLP-only encoder (no graph message passing)."""

    def __init__(self, **kwargs):
        super().__init__(backbone="mlp", rna_layers=2, aux_layers=1, **kwargs)
