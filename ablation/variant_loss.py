"""Loss function ablation variants (1-recon only, branch-recon only, no spatial reg, no L1/L2, no beta decay)."""

import torch
import torch.nn.functional as F

from .variant_full import Full_DualGate_DEC


class _LossAblationBase(Full_DualGate_DEC):
    def __init__(self, recon_mode: str = "all", **kwargs):
        super().__init__(**kwargs)
        self.recon_mode = recon_mode

    def compute_losses(self, data, sim_z, dist_z, fused_z, fused_pro, pro, kl_loss=None, stage=1):
        combined_raw = torch.cat([data.x_RNA, data.x_ADT], dim=1)
        l_rec = F.mse_loss(combined_raw, self.gcn.reconstruct_joint(fused_pro))

        if self.recon_mode == "joint_only":
            rec_sum = l_rec
        elif self.recon_mode == "branch_only":
            l_sim = F.mse_loss(data.x_RNA, self.gcn.reconstruct_rna(sim_z))
            l_dist = F.mse_loss(data.x_RNA, self.gcn.reconstruct_rna(dist_z))
            l_aux = F.mse_loss(data.x_ADT, self.gcn.reconstruct_aux(pro))
            rec_sum = l_sim + l_dist + l_aux
        else:
            l_sim = F.mse_loss(data.x_RNA, self.gcn.reconstruct_rna(sim_z))
            l_dist = F.mse_loss(data.x_RNA, self.gcn.reconstruct_rna(dist_z))
            l_aux = F.mse_loss(data.x_ADT, self.gcn.reconstruct_aux(pro))
            rec_sum = l_rec + l_sim + l_dist + l_aux

        if self.gamma != 0.0:
            l_spatial = self.spatial_regularization_loss(fused_z, data.dist_edge_index, data.dist_edge_weight)
        else:
            l_spatial = torch.tensor(0.0, device=fused_z.device)

        reg_loss = self.param_reg_loss() if self.delta != 0.0 else torch.tensor(0.0, device=fused_z.device)

        beta_curr = self.beta if stage == 1 else (self.beta * self.stage2_beta_decay)
        total_loss = beta_curr * rec_sum + self.gamma * l_spatial + self.delta * reg_loss
        if stage == 2 and kl_loss is not None:
            total_loss = total_loss + self.lambda_dec * kl_loss
        return total_loss, l_rec, l_spatial, (kl_loss.item() if kl_loss is not None else 0.0)


class Abl_Loss_1Recon_JointOnly(_LossAblationBase):
    """Only 1 reconstruction loss (joint l_rec), dropping l_sim + l_dist + l_aux."""

    def __init__(self, **kwargs):
        super().__init__(recon_mode="joint_only", **kwargs)


class Abl_Loss_BranchReconOnly(_LossAblationBase):
    """Only per-branch reconstruction losses (l_sim + l_dist + l_aux), dropping joint l_rec."""

    def __init__(self, **kwargs):
        super().__init__(recon_mode="branch_only", **kwargs)


class Abl_Loss_NoSpatialReg(_LossAblationBase):
    """Removes spatial contrastive regularization loss (gamma = 0.0)."""

    def __init__(self, **kwargs):
        kwargs["gamma"] = 0.0
        super().__init__(recon_mode="all", **kwargs)


class Abl_Loss_NoL1L2Reg(_LossAblationBase):
    """Removes L1 + L2 parameter regularization (delta = 0.0)."""

    def __init__(self, **kwargs):
        kwargs["delta"] = 0.0
        super().__init__(recon_mode="all", **kwargs)


class Abl_Loss_NoStage2BetaDecay(_LossAblationBase):
    """Keeps beta_curr = beta (25.0) in Stage 2 instead of decaying by 0.2x."""

    def __init__(self, **kwargs):
        super().__init__(recon_mode="all", **kwargs)
        self.stage2_beta_decay = 1.0
