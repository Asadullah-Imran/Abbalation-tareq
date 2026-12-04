"""Single-modality vs. dual-modality ablation variants."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

from .base_modules import BaseDualGateContainer, GatedAttentionFusion


class _SingleModalityBase(BaseDualGateContainer):
    """Unified container for single-modality / single-view ablations."""

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int,
                 q_dim: int, num_clusters: int, mode: str = "rna_only",
                 beta: float = 25.0, gamma: float = 10.0, delta: float = 1.0,
                 lambda_dec: float = 1.0, lambda_spatial: float = 0.15,
                 dropout: float = 0.0, **kwargs):
        super().__init__(
            num_clusters=num_clusters, out_channels=out_channels,
            beta=beta, gamma=gamma, delta=delta, lambda_dec=lambda_dec,
            lambda_spatial=lambda_spatial, use_dec=True,
        )
        self.mode = mode
        self.dropout = dropout

        if mode in ("rna_only", "rna_sim_only"):
            self.x_RNA1 = GCNConv(in_channels, hidden_channels)
            self.sim_conv = GCNConv(hidden_channels, out_channels)
        if mode in ("rna_only", "rna_dist_only"):
            self.x_RNA2 = GCNConv(in_channels, hidden_channels)
            self.dist_conv = GCNConv(hidden_channels, out_channels)
        if mode == "rna_only":
            self.fusion_layer1 = GatedAttentionFusion(dim=out_channels)
        if mode == "aux_only":
            self.protein3 = GCNConv(q_dim, out_channels)

        self.deconv1 = nn.Linear(out_channels, hidden_channels)
        if mode == "aux_only":
            self.deconv_out = nn.Linear(hidden_channels, q_dim)
        else:
            self.deconv_out = nn.Linear(hidden_channels, in_channels)

    def reconstruct(self, z: torch.Tensor) -> torch.Tensor:
        return self.deconv_out(F.relu(self.deconv1(z)))

    def forward(self, data, compute_dec=False, p_target=None):
        x_sim = x_dist = pro = gate_sp = None

        if self.mode in ("rna_only", "rna_sim_only"):
            xs = F.dropout(F.relu(self.x_RNA1(data.x_RNA, data.sim_edge_index, data.sim_edge_weight)),
                           self.dropout, training=self.training)
            x_sim = self.sim_conv(xs, data.sim_edge_index, data.sim_edge_weight)

        if self.mode in ("rna_only", "rna_dist_only"):
            xd = F.dropout(F.relu(self.x_RNA2(data.x_RNA, data.dist_edge_index, data.dist_edge_weight)),
                           self.dropout, training=self.training)
            x_dist = self.dist_conv(xd, data.dist_edge_index, data.dist_edge_weight)

        if self.mode == "rna_only":
            fused, gate_sp = self.fusion_layer1(x_sim, x_dist)
            fused_pro = fused
        elif self.mode == "rna_sim_only":
            fused = fused_pro = x_sim
        elif self.mode == "rna_dist_only":
            fused = fused_pro = x_dist
        elif self.mode == "aux_only":
            pro = self.protein3(data.x_ADT, data.common_edge_index, data.common_edge_weight)
            fused = fused_pro = pro
        else:
            raise ValueError(f"Unknown modality mode: {self.mode}")

        if compute_dec and self.dec is not None:
            q, kl_loss = self.dec(fused_pro, p_target)
            return x_sim, x_dist, fused, fused_pro, pro, q, kl_loss, gate_sp, None
        return x_sim, x_dist, fused, fused_pro, pro, gate_sp, None

    def compute_losses(self, data, sim_z, dist_z, fused_z, fused_pro, pro, kl_loss=None, stage=1):
        target_x = data.x_ADT if self.mode == "aux_only" else data.x_RNA
        l_rec = F.mse_loss(target_x, self.reconstruct(fused_pro))

        branch_losses = [l_rec]
        if sim_z is not None:
            branch_losses.append(F.mse_loss(data.x_RNA, self.reconstruct(sim_z)))
        if dist_z is not None:
            branch_losses.append(F.mse_loss(data.x_RNA, self.reconstruct(dist_z)))

        l_spatial = self.spatial_regularization_loss(fused_z, data.dist_edge_index, data.dist_edge_weight)
        reg_loss = self.param_reg_loss()

        beta_curr = self.beta if stage == 1 else (self.beta * self.stage2_beta_decay)
        total_loss = beta_curr * sum(branch_losses) + self.gamma * l_spatial + self.delta * reg_loss
        if stage == 2 and kl_loss is not None:
            total_loss = total_loss + self.lambda_dec * kl_loss
        return total_loss, l_rec, l_spatial, (kl_loss.item() if kl_loss is not None else 0.0)


class Abl_RNA_Only(_SingleModalityBase):
    """RNA only (Sim + Dist), no ADT/ATAC auxiliary branch."""

    def __init__(self, **kwargs):
        super().__init__(mode="rna_only", **kwargs)


class Abl_RNA_Sim_Only(_SingleModalityBase):
    """RNA similarity graph only."""

    def __init__(self, **kwargs):
        super().__init__(mode="rna_sim_only", **kwargs)


class Abl_RNA_Dist_Only(_SingleModalityBase):
    """RNA spatial distance graph only."""

    def __init__(self, **kwargs):
        super().__init__(mode="rna_dist_only", **kwargs)


class Abl_Aux_Only(_SingleModalityBase):
    """Auxiliary modality only (Protein-only on D1 / ATAC-only on E11_S1)."""

    def __init__(self, **kwargs):
        super().__init__(mode="aux_only", **kwargs)
