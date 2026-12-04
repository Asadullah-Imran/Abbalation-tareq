"""Reference Full DualGate-DEC model (exact match to DualGate_DEC_Ending_Weight.ipynb)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

from .base_modules import BaseDualGateContainer, GatedAttentionFusion


class DualGCN_Gated(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int,
                 q_dim: int, dropout: float = 0.0):
        super().__init__()
        self.x_RNA1 = GCNConv(in_channels, hidden_channels)
        self.x_RNA2 = GCNConv(in_channels, hidden_channels)
        self.protein3 = GCNConv(q_dim, out_channels)
        self.sim_conv = GCNConv(hidden_channels, out_channels)
        self.dist_conv = GCNConv(hidden_channels, out_channels)

        self.fusion_layer1 = GatedAttentionFusion(dim=out_channels)
        self.fusion_layer2 = GatedAttentionFusion(dim=out_channels)

        self.dropout = dropout
        self.deconv1 = nn.Linear(out_channels, hidden_channels)
        self.deconv2 = nn.Linear(hidden_channels, in_channels)
        self.deconv4 = nn.Linear(hidden_channels, q_dim)
        self.deconv5 = nn.Linear(hidden_channels, in_channels + q_dim)

    def forward(self, x_RNA, x_ADT, sim_edge_index, sim_edge_weight,
                dist_edge_index, dist_edge_weight, common_edge_index, common_edge_weight):
        xs = F.dropout(F.relu(self.x_RNA1(x_RNA, sim_edge_index, sim_edge_weight)), self.dropout, training=self.training)
        xd = F.dropout(F.relu(self.x_RNA2(x_RNA, dist_edge_index, dist_edge_weight)), self.dropout, training=self.training)

        x_sim = self.sim_conv(xs, sim_edge_index, sim_edge_weight)
        x_dist = self.dist_conv(xd, dist_edge_index, dist_edge_weight)
        pro = self.protein3(x_ADT, common_edge_index, common_edge_weight)

        fused, gate_spatial = self.fusion_layer1(x_sim, x_dist)
        fused_pro, gate_modality = self.fusion_layer2(fused, pro)
        return x_sim, x_dist, fused, fused_pro, pro, gate_spatial, gate_modality

    def reconstruct_joint(self, z):
        return self.deconv5(F.relu(self.deconv1(z)))

    def reconstruct_rna(self, z):
        return self.deconv2(F.relu(self.deconv1(z)))

    def reconstruct_aux(self, z):
        return self.deconv4(F.relu(self.deconv1(z)))


class Full_DualGate_DEC(BaseDualGateContainer):
    """Reference Full DualGate-DEC model."""

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int,
                 q_dim: int, num_clusters: int, beta: float = 25.0, gamma: float = 10.0,
                 delta: float = 1.0, lambda_dec: float = 1.0, lambda_spatial: float = 0.15,
                 dropout: float = 0.0, **kwargs):
        super().__init__(
            num_clusters=num_clusters, out_channels=out_channels,
            beta=beta, gamma=gamma, delta=delta, lambda_dec=lambda_dec,
            lambda_spatial=lambda_spatial, use_dec=True,
        )
        self.gcn = DualGCN_Gated(in_channels, hidden_channels, out_channels, q_dim, dropout=dropout)

    def forward(self, data, compute_dec=False, p_target=None):
        x_sim, x_dist, fused, fused_pro, pro, gate_sp, gate_mod = self.gcn(
            data.x_RNA, data.x_ADT,
            data.sim_edge_index, data.sim_edge_weight,
            data.dist_edge_index, data.dist_edge_weight,
            data.common_edge_index, data.common_edge_weight,
        )
        if compute_dec and self.dec is not None:
            q, kl_loss = self.dec(fused_pro, p_target)
            return x_sim, x_dist, fused, fused_pro, pro, q, kl_loss, gate_sp, gate_mod
        return x_sim, x_dist, fused, fused_pro, pro, gate_sp, gate_mod

    def compute_losses(self, data, sim_z, dist_z, fused_z, fused_pro, pro, kl_loss=None, stage=1):
        combined_raw = torch.cat([data.x_RNA, data.x_ADT], dim=1)
        l_rec = F.mse_loss(combined_raw, self.gcn.reconstruct_joint(fused_pro))
        l_sim = F.mse_loss(data.x_RNA, self.gcn.reconstruct_rna(sim_z))
        l_dist = F.mse_loss(data.x_RNA, self.gcn.reconstruct_rna(dist_z))
        l_aux = F.mse_loss(data.x_ADT, self.gcn.reconstruct_aux(pro))

        l_spatial = self.spatial_regularization_loss(fused_z, data.dist_edge_index, data.dist_edge_weight)
        reg_loss = self.param_reg_loss()

        beta_curr = self.beta if stage == 1 else (self.beta * self.stage2_beta_decay)
        total_loss = beta_curr * (l_rec + l_sim + l_dist + l_aux) + self.gamma * l_spatial + self.delta * reg_loss
        if stage == 2 and kl_loss is not None:
            total_loss = total_loss + self.lambda_dec * kl_loss
        return total_loss, l_rec, l_spatial, (kl_loss.item() if kl_loss is not None else 0.0)
