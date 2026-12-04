"""Registry of all 26 DualGate-DEC ablation variants."""

from .variant_full import Full_DualGate_DEC
from .variant_modality import (
    Abl_RNA_Only,
    Abl_RNA_Sim_Only,
    Abl_RNA_Dist_Only,
    Abl_Aux_Only,
)
from .variant_fusion import (
    Abl_NoGate_ConcatLinear,
    Abl_NoGate_Mean,
    Abl_Fusion_SpatialGlueAttn,
    Abl_Fusion_QKVCross,
    Abl_Gate_SpatialOnly,
    Abl_Gate_ModalityOnly,
)
from .variant_encoder import (
    Abl_Enc_1Layer_Each,
    Abl_Enc_2Layer_Each,
    Abl_Enc_3Layer_Each,
    Abl_Enc_SAGEConv,
    Abl_Enc_GATConv,
    Abl_Enc_GraphConv,
    Abl_Enc_MLP,
)
from .variant_dec import (
    Abl_No_DEC,
    Abl_DEC_NoPotts,
    Abl_DEC_PeakBridge,
    Abl_DEC_MultiStreamKL,
)
from .variant_loss import (
    Abl_Loss_1Recon_JointOnly,
    Abl_Loss_BranchReconOnly,
    Abl_Loss_NoSpatialReg,
    Abl_Loss_NoL1L2Reg,
    Abl_Loss_NoStage2BetaDecay,
)

# Each entry: variant_id -> (ModelClass, axis_name, train_kwargs)
ABLATION_REGISTRY = {
    # Reference
    "Full_DualGate_DEC": (Full_DualGate_DEC, "Reference", {}),
    # Modality
    "Abl_RNA_Only": (Abl_RNA_Only, "Modality", {}),
    "Abl_RNA_Sim_Only": (Abl_RNA_Sim_Only, "Modality", {}),
    "Abl_RNA_Dist_Only": (Abl_RNA_Dist_Only, "Modality", {}),
    "Abl_Aux_Only": (Abl_Aux_Only, "Modality", {}),
    # Gated Fusion
    "Abl_NoGate_ConcatLinear": (Abl_NoGate_ConcatLinear, "Fusion", {}),
    "Abl_NoGate_Mean": (Abl_NoGate_Mean, "Fusion", {}),
    "Abl_Fusion_SpatialGlueAttn": (Abl_Fusion_SpatialGlueAttn, "Fusion", {}),
    "Abl_Fusion_QKVCross": (Abl_Fusion_QKVCross, "Fusion", {}),
    "Abl_Gate_SpatialOnly": (Abl_Gate_SpatialOnly, "Fusion", {}),
    "Abl_Gate_ModalityOnly": (Abl_Gate_ModalityOnly, "Fusion", {}),
    # Encoder Depth & Backbone
    "Abl_Enc_1Layer_Each": (Abl_Enc_1Layer_Each, "Encoder", {}),
    "Abl_Enc_2Layer_Each": (Abl_Enc_2Layer_Each, "Encoder", {}),
    "Abl_Enc_3Layer_Each": (Abl_Enc_3Layer_Each, "Encoder", {}),
    "Abl_Enc_SAGEConv": (Abl_Enc_SAGEConv, "Encoder", {}),
    "Abl_Enc_GATConv": (Abl_Enc_GATConv, "Encoder", {}),
    "Abl_Enc_GraphConv": (Abl_Enc_GraphConv, "Encoder", {}),
    "Abl_Enc_MLP": (Abl_Enc_MLP, "Encoder", {}),
    # DEC & Clustering
    "Abl_No_DEC": (Abl_No_DEC, "DEC", {"run_stage2": False}),
    "Abl_DEC_NoPotts": (Abl_DEC_NoPotts, "DEC", {}),
    "Abl_DEC_PeakBridge": (Abl_DEC_PeakBridge, "DEC", {"bridge_mode": "peak"}),
    "Abl_DEC_MultiStreamKL": (Abl_DEC_MultiStreamKL, "DEC", {}),
    # Loss
    "Abl_Loss_1Recon_JointOnly": (Abl_Loss_1Recon_JointOnly, "Loss", {}),
    "Abl_Loss_BranchReconOnly": (Abl_Loss_BranchReconOnly, "Loss", {}),
    "Abl_Loss_NoSpatialReg": (Abl_Loss_NoSpatialReg, "Loss", {}),
    "Abl_Loss_NoL1L2Reg": (Abl_Loss_NoL1L2Reg, "Loss", {}),
    "Abl_Loss_NoStage2BetaDecay": (Abl_Loss_NoStage2BetaDecay, "Loss", {}),
}


def list_variants():
    return list(ABLATION_REGISTRY.keys())
