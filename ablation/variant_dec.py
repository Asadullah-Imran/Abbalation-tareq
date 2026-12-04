"""DEC & clustering ablation variants (w/o DEC, Standard DEC w/o Potts, Peak-Bridge, Multi-Stream KL)."""

import torch
import torch.nn.functional as F

from .variant_full import Full_DualGate_DEC


class Abl_No_DEC(Full_DualGate_DEC):
    """w/o DEC: Stage 1 only (250 epochs), no Stage-2 DEC fine-tuning."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.use_dec = False
        self.dec = None


class Abl_DEC_NoPotts(Full_DualGate_DEC):
    """Standard DEC without Spatial Potts consensus (lambda_spatial = 0.0)."""

    def __init__(self, **kwargs):
        kwargs["lambda_spatial"] = 0.0
        super().__init__(**kwargs)


class Abl_DEC_PeakBridge(Full_DualGate_DEC):
    """Seeds DEC prototypes from Stage-1 peak-silhouette weights instead of ending weights (handled by runner)."""
    pass


class Abl_DEC_MultiStreamKL(Full_DualGate_DEC):
    """Multi-stream KL divergence averaged across (Q_sim, Q_dist, Q_fused) against P_target (SpaFusion style)."""

    def forward(self, data, compute_dec=False, p_target=None):
        x_sim, x_dist, fused, fused_pro, pro, gate_sp, gate_mod = self.gcn(
            data.x_RNA, data.x_ADT,
            data.sim_edge_index, data.sim_edge_weight,
            data.dist_edge_index, data.dist_edge_weight,
            data.common_edge_index, data.common_edge_weight,
        )
        if compute_dec and self.dec is not None:
            q_fused = self.dec.compute_q(fused_pro)
            if p_target is not None:
                q_sim = self.dec.compute_q(x_sim)
                q_dist = self.dec.compute_q(x_dist)
                kl_loss = (
                    F.kl_div(q_fused.log(), p_target, reduction="batchmean")
                    + F.kl_div(q_sim.log(), p_target, reduction="batchmean")
                    + F.kl_div(q_dist.log(), p_target, reduction="batchmean")
                ) / 3.0
            else:
                kl_loss = torch.tensor(0.0, device=fused_pro.device)
            return x_sim, x_dist, fused, fused_pro, pro, q_fused, kl_loss, gate_sp, gate_mod
        return x_sim, x_dist, fused, fused_pro, pro, gate_sp, gate_mod
