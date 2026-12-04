"""Shared neural building blocks and loss utilities for DualGate-DEC ablation variants."""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, GATConv, GraphConv


class LinearGraphWrapper(nn.Module):
    """MLP linear layer that ignores edge_index/edge_weight to match PyG Conv signature."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.lin = nn.Linear(in_channels, out_channels)

    def forward(self, x: torch.Tensor, edge_index=None, edge_weight=None) -> torch.Tensor:
        return self.lin(x)


def make_gnn_layer(backbone: str, in_channels: int, out_channels: int) -> nn.Module:
    """Create a graph convolution (or MLP) layer by backbone name."""
    name = backbone.lower()
    if name == "gcn":
        return GCNConv(in_channels, out_channels)
    if name == "sage":
        return SAGEConv(in_channels, out_channels, normalize=True)
    if name == "gat":
        return GATConv(in_channels, out_channels, heads=2, concat=False)
    if name == "graphconv":
        return GraphConv(in_channels, out_channels)
    if name == "mlp":
        return LinearGraphWrapper(in_channels, out_channels)
    raise ValueError(f"Unknown GNN backbone: {backbone}")


def forward_conv(layer: nn.Module, x: torch.Tensor, edge_index: torch.Tensor,
                 edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Invoke a PyG Conv layer, passing edge_weight only for layers that accept it."""
    if isinstance(layer, (GCNConv, GraphConv)):
        return layer(x, edge_index, edge_weight)
    return layer(x, edge_index)


class GatedAttentionFusion(nn.Module):
    """Spot-Adaptive Gated Attention Fusion Module (DualGate-DEC default)."""

    def __init__(self, dim: int = 64):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        combined = torch.cat([z1, z2], dim=1)
        gate = self.gate_net(combined)
        fused = gate * z1 + (1.0 - gate) * z2
        fused = self.out_proj(fused)
        return fused, gate


class SpatialPottsDEC(nn.Module):
    """Spatial Potts MRF Consensus Deep Embedding Clustering (DEC)."""

    def __init__(self, num_clusters: int, latent_dim: int = 64,
                 alpha: float = 1.0, lambda_spatial: float = 0.15):
        super().__init__()
        self.num_clusters = num_clusters
        self.latent_dim = latent_dim
        self.alpha = alpha
        self.lambda_spatial = lambda_spatial
        self.cluster_centers = nn.Parameter(torch.Tensor(num_clusters, latent_dim))
        nn.init.xavier_uniform_(self.cluster_centers)

    def compute_q(self, z: torch.Tensor) -> torch.Tensor:
        dist = torch.sum((z.unsqueeze(1) - self.cluster_centers.unsqueeze(0)) ** 2, dim=2)
        q = 1.0 / (1.0 + dist / self.alpha)
        q = q ** ((self.alpha + 1.0) / 2.0)
        q = q / (torch.sum(q, dim=1, keepdim=True) + 1e-12)
        return q

    def compute_spatial_target_p(self, q: torch.Tensor, spatial_adj_norm: torch.Tensor) -> torch.Tensor:
        weight = q ** 2 / (torch.sum(q, dim=0, keepdim=True) + 1e-12)
        p_dec = weight / (torch.sum(weight, dim=1, keepdim=True) + 1e-12)
        if self.lambda_spatial == 0.0:
            return p_dec
        spatial_consensus = torch.mm(spatial_adj_norm, q)
        p_spatial = p_dec * torch.exp(self.lambda_spatial * spatial_consensus)
        return p_spatial / (torch.sum(p_spatial, dim=1, keepdim=True) + 1e-12)

    def forward(self, z: torch.Tensor, p_target: Optional[torch.Tensor] = None):
        q = self.compute_q(z)
        if p_target is not None:
            kl_loss = F.kl_div(q.log(), p_target, reduction="batchmean")
        else:
            kl_loss = torch.tensor(0.0, device=z.device)
        return q, kl_loss


class BaseDualGateContainer(nn.Module):
    """Base container providing cosine similarity, spatial contrastive loss, L1/L2 reg, and DEC helpers."""

    def __init__(self, num_clusters: int, out_channels: int = 64,
                 beta: float = 25.0, gamma: float = 10.0, delta: float = 1.0,
                 lambda_dec: float = 1.0, lambda_spatial: float = 0.15,
                 use_dec: bool = True, stage2_beta_decay: float = 0.2):
        super().__init__()
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.lambda_dec = lambda_dec
        self.l1_lambda = 1e-4
        self.l2_lambda = 1e-3
        self.use_dec = use_dec
        self.stage2_beta_decay = stage2_beta_decay
        self.dec = (
            SpatialPottsDEC(num_clusters=num_clusters, latent_dim=out_channels, lambda_spatial=lambda_spatial)
            if use_dec else None
        )

    def init_cluster_centers(self, centers_numpy):
        if self.dec is not None:
            self.dec.cluster_centers.data.copy_(
                torch.tensor(centers_numpy, dtype=torch.float32, device=self.dec.cluster_centers.device)
            )

    @staticmethod
    def cosine_similarity(emb: torch.Tensor) -> torch.Tensor:
        mat = torch.matmul(emb, emb.T)
        norm = torch.norm(emb, p=2, dim=1, keepdim=True)
        mat = torch.div(mat, torch.matmul(norm, norm.T) + 1e-12)
        mat = torch.where(torch.isnan(mat), torch.zeros_like(mat), mat)
        return mat - torch.diag_embed(torch.diag(mat))

    def spatial_regularization_loss(self, emb: torch.Tensor, dist_edge_index: torch.Tensor,
                                    dist_edge_weight: torch.Tensor) -> torch.Tensor:
        num_nodes = emb.size(0)
        graph_nei = torch.sparse_coo_tensor(
            dist_edge_index,
            torch.ones_like(dist_edge_weight),
            size=(num_nodes, num_nodes),
        ).to_dense()
        graph_neg = 1.0 - graph_nei
        sim_mat = torch.sigmoid(self.cosine_similarity(emb))
        neigh_loss = torch.mul(graph_nei, torch.log(sim_mat + 1e-10)).mean()
        neg_loss = torch.mul(graph_neg, torch.log(1.0 - sim_mat + 1e-10)).mean()
        return -(neigh_loss + neg_loss) / 2.0

    def param_reg_loss(self) -> torch.Tensor:
        l1_reg = sum(torch.sum(torch.abs(p)) for p in self.parameters())
        l2_reg = sum(torch.sum(p ** 2) for p in self.parameters())
        return self.l1_lambda * l1_reg + self.l2_lambda * l2_reg
