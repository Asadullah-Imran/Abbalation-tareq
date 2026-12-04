# DualGate-DEC Comprehensive Ablation Study Plan

This document defines the complete ablation study for **DualGate-DEC (Ending-Weight)** ([DualGate_DEC_Ending_Weight.ipynb](DualGate_DEC_Ending_Weight.ipynb)), including all ablation axes, exact variant names, architectural/loss/training differences from the main method, the `ablation/` codebase layout, and step-by-step instructions to `git clone` and run the ablation suite on **Kaggle** via `ablation/DualGate_DEC_Ablation_Kaggle.ipynb`.

---

## 1. Experimental Protocol (Fixed Across All Variants)

To ensure fair, apples-to-apples comparison against the main DualGate-DEC method and the 9 baselines:

* **Selected Benchmark Datasets (Best 2 from `findout-dataset/`):**
  1. **`10x_human_lymph_node_D1`** — Human Lymph Node (RNA + ADT/Protein, ground truth column: `manual-anno`)
  2. **`Mouse_Brain_E11_S1`** — Mouse Brain E11 S1 (RNA + ATAC, ground truth column: `cluster`)
* **Seeds (8-seed protocol):** `[42, 0, 123, 1234, 2022, 2023, 2024, 1337]`
* **Training Schedule:**
  * **Stage 1 (Pre-training):** `250` epochs, `lr = 1e-3`
  * **Bridge:** Stage-1 ending weights (Epoch 250) seed DEC cluster prototypes via KMeans (`n_init=20`) *(unless explicitly ablated in `Abl_DEC_PeakBridge`)*
  * **Stage 2 (DEC Fine-tuning):** `150` epochs, `lr = 1e-4`, `p_update_interval = 5`, `lambda_dec = 1.0`, `lambda_spatial = 0.15` *(unless explicitly ablated)*
* **Hidden / Latent Dimensions:** `hidden_channels = 512`, `out_channels = 64`
* **Loss Weights (Main Method):** `beta = 25.0` (decays to `beta * 0.2 = 5.0` in Stage 2), `gamma = 10.0`, `delta = 1.0`, `l1_lambda = 1e-4`, `l2_lambda = 1e-3`
* **Evaluation Metrics (12 Metrics):**
  * External: `ARI`, `NMI`, `AMI`, `Homogeneity`, `V-Measure`, `FMI`
  * Internal: `Silhouette`, `CHI`, `DBI`
  * Spatial Coherence: `Moran's I`, `PAS`, `CHAOS`

### Main Method Reference (`Full_DualGate_DEC`)
* **Encoders:** Asymmetric 2-layer `GCNConv` on RNA-Sim (`in -> 512 -> 64`) & RNA-Dist (`in -> 512 -> 64`), and 1-layer `GCNConv` on Aux ADT/ATAC (`q_dim -> 64`).
* **Fusion:** Two `GatedAttentionFusion` modules (`Sigmoid(W[z1||z2]) * z1 + (1-g) * z2` + `out_proj`): `fusion_layer1` (within-RNA) and `fusion_layer2` (cross-modality).
* **DEC:** `SpatialPottsDEC` (`lambda_spatial = 0.15`) in Stage 2 (150 epochs) bridged from Stage-1 ending weights.
* **Loss:** `beta_curr * (l_rec + l_sim + l_dist + l_aux) + gamma * l_spatial + delta * reg_loss + lambda_dec * kl_loss`.

---

## 2. Complete Variant Matrix & Differences from Main Method

### Axis A — Reference Baseline
| Variant Name (`variant_id`) | File | Difference from Main Method (`Full_DualGate_DEC`) |
| :--- | :--- | :--- |
| `Full_DualGate_DEC` | `ablation/variant_full.py` | **None (Reference).** Exact DualGate-DEC Ending-Weight architecture & 250+150 schedule. |

### Axis B — Single-Modality vs. Dual-Modality Ablation
| Variant Name (`variant_id`) | File | Difference from Main Method (`Full_DualGate_DEC`) |
| :--- | :--- | :--- |
| `Abl_RNA_Only` | `ablation/variant_modality.py` | Removes auxiliary modality (`protein3`, `fusion_layer2`, `l_aux`). Uses only `x_sim` + `x_dist` fused via `fusion_layer1`; `l_rec` reconstructs `x_RNA` only. |
| `Abl_RNA_Sim_Only` | `ablation/variant_modality.py` | Uses **only** the RNA feature-similarity GCN branch (`x_sim`). Drops `x_dist`, `protein3`, both fusion layers, `l_dist`, and `l_aux`. |
| `Abl_RNA_Dist_Only` | `ablation/variant_modality.py` | Uses **only** the RNA spatial-distance GCN branch (`x_dist`). Drops `x_sim`, `protein3`, both fusion layers, `l_sim`, and `l_aux`. |
| `Abl_Aux_Only` | `ablation/variant_modality.py` | Uses **only** the auxiliary modality (`Protein-Only` on `10x_human_lymph_node_D1`; `ATAC-Only` on `Mouse_Brain_E11_S1`) via `protein3` on `common_edge_index`. Drops both RNA branches, fusion layers, `l_sim`, and `l_dist`. |

### Axis C — Gated Fusion Ablation (`w/o Gated Fusion` & Existing-Model Alternatives)
| Variant Name (`variant_id`) | File | Difference from Main Method (`Full_DualGate_DEC`) |
| :--- | :--- | :--- |
| `Abl_NoGate_ConcatLinear` | `ablation/variant_fusion.py` | Replaces both `GatedAttentionFusion` layers with `nn.Linear(2*64, 64)` concatenation fusion (as in `existing-models/Arise.py`). No gating mechanism. |
| `Abl_NoGate_Mean` | `ablation/variant_fusion.py` | Replaces both `GatedAttentionFusion` layers with parameter-free mean pooling `(z1 + z2) / 2`. |
| `Abl_Fusion_SpatialGlueAttn` | `ablation/variant_fusion.py` | Replaces both `GatedAttentionFusion` layers with `AttentionLayer` (`tanh + softmax` modality attention from `existing-models/SpatialGlue.py`). |
| `Abl_Fusion_QKVCross` | `ablation/variant_fusion.py` | Keeps `GatedAttentionFusion` for `fusion_layer1` (RNA), replaces `fusion_layer2` (cross-modal) with `QKVCrossFusionLayer` (from `existing-models/cage.py`). |
| `Abl_Gate_SpatialOnly` | `ablation/variant_fusion.py` | Uses `GatedAttentionFusion` **only** at `fusion_layer1` (RNA Sim vs. Dist); uses `Concat+Linear` at `fusion_layer2`. |
| `Abl_Gate_ModalityOnly` | `ablation/variant_fusion.py` | Uses `Concat+Linear` at `fusion_layer1`; uses `GatedAttentionFusion` **only** at `fusion_layer2` (RNA vs. Aux). |

### Axis D — Encoder Depth & GNN Backbone Ablation
| Variant Name (`variant_id`) | File | Difference from Main Method (`Full_DualGate_DEC`) |
| :--- | :--- | :--- |
| `Abl_Enc_1Layer_Each` | `ablation/variant_encoder.py` | Uniform **1-layer** `GCNConv` on all 3 branches (`RNA-Sim: in->64`, `RNA-Dist: in->64`, `Aux: q_dim->64`). Main method uses 2 layers on RNA and 1 on Aux. |
| `Abl_Enc_2Layer_Each` | `ablation/variant_encoder.py` | Uniform **2-layer** `GCNConv` on all 3 branches (`in/q_dim -> 512 -> 64` with ReLU + Dropout). Makes the Aux branch symmetric in depth with RNA. |
| `Abl_Enc_3Layer_Each` | `ablation/variant_encoder.py` | Uniform **3-layer** `GCNConv` on all 3 branches (`in/q_dim -> 512 -> 512 -> 64`). Tests deeper message passing vs. over-smoothing. |
| `Abl_Enc_SAGEConv` | `ablation/variant_encoder.py` | Replaces `GCNConv` with `SAGEConv(..., normalize=True)` (from `existing-models/Smart.py`). |
| `Abl_Enc_GATConv` | `ablation/variant_encoder.py` | Replaces `GCNConv` with `GATConv(..., heads=2, concat=False)` (from `existing-models/Smart.py`). |
| `Abl_Enc_GraphConv` | `ablation/variant_encoder.py` | Replaces `GCNConv` with `GraphConv` (from `existing-models/Smart.py`). |
| `Abl_Enc_MLP` | `ablation/variant_encoder.py` | Replaces all `GCNConv` layers with `nn.Linear` (ignores graph edges during encoding; isolates graph topology contribution). |

### Axis E — DEC & Clustering Ablation (`w/o DEC` & Alternatives)
| Variant Name (`variant_id`) | File | Difference from Main Method (`Full_DualGate_DEC`) |
| :--- | :--- | :--- |
| `Abl_No_DEC` | `ablation/variant_dec.py` | **w/o DEC:** Runs **only Stage 1 (250 epochs)**; skips Stage 2 (`SpatialPottsDEC`) completely and clusters Stage-1 embeddings with KMeans (like `existing-models/Arise.py`). |
| `Abl_DEC_NoPotts` | `ablation/variant_dec.py` | Keeps Stage 2 (150 epochs) DEC KL divergence, but sets `lambda_spatial = 0.0` (standard DEC target `P` without spatial Potts neighborhood consensus). |
| `Abl_DEC_PeakBridge` | `ablation/variant_dec.py` | Seeds Stage-2 DEC prototypes from Stage-1's **peak-silhouette** checkpoint instead of Stage-1's **ending** weights (Epoch 250). |
| `Abl_DEC_MultiStreamKL` | `ablation/variant_dec.py` | Computes Stage-2 KL divergence averaged across `(Q_sim, Q_dist, Q_fused)` against `P_target` (inspired by `existing-models/spafusion-codebase.txt`) instead of `Q_fused` alone. |

### Axis F — Loss Function Ablation (`compute_losses`)
| Variant Name (`variant_id`) | File | Difference from Main Method (`Full_DualGate_DEC`) |
| :--- | :--- | :--- |
| `Abl_Loss_1Recon_JointOnly` | `ablation/variant_loss.py` | Uses **1 reconstruction loss only** (`l_rec` on joint `[x_RNA, x_ADT]`), removing `l_sim + l_dist + l_aux`. |
| `Abl_Loss_BranchReconOnly` | `ablation/variant_loss.py` | Removes joint `l_rec`; keeps only the 3 branch reconstructions (`l_sim + l_dist + l_aux`). |
| `Abl_Loss_NoSpatialReg` | `ablation/variant_loss.py` | Sets `gamma = 0.0` (removes `spatial_regularization_loss` cosine contrastive loss). |
| `Abl_Loss_NoL1L2Reg` | `ablation/variant_loss.py` | Sets `delta = 0.0` (removes L1 + L2 parameter regularization). |
| `Abl_Loss_NoStage2BetaDecay` | `ablation/variant_loss.py` | Keeps `beta_curr = 25.0` in Stage 2 instead of decaying to `beta * 0.2 = 5.0`. |

---

## 3. Repository Structure (`ablation/`)

```text
ablation/
├── __init__.py                         # Package exports
├── base_modules.py                     # Shared GatedAttentionFusion, SpatialPottsDEC, SpatialLossMixin, GNN layer factory
├── variant_full.py                     # Full_DualGate_DEC (reference)
├── variant_modality.py                 # Abl_RNA_Only, Abl_RNA_Sim_Only, Abl_RNA_Dist_Only, Abl_Aux_Only
├── variant_fusion.py                   # Abl_NoGate_ConcatLinear, Abl_NoGate_Mean, SpatialGlueAttn, QKVCross, Partial Gates
├── variant_encoder.py                  # 1/2/3-Layer Each, SAGEConv, GATConv, GraphConv, MLP
├── variant_dec.py                      # Abl_No_DEC, Abl_DEC_NoPotts, Abl_DEC_PeakBridge, Abl_DEC_MultiStreamKL
├── variant_loss.py                     # 1Recon_JointOnly, BranchReconOnly, NoSpatialReg, NoL1L2Reg, NoStage2BetaDecay
├── registry.py                         # ABLATION_REGISTRY mapping all 26 variant names -> builders & configs
├── runner.py                           # Unified preprocessing, graph builder, 250+150 trainer, 12-metric evaluator & CSV exporter
└── DualGate_DEC_Ablation_Kaggle.ipynb  # Kaggle-ready notebook to run any/all variants via git clone
```

---

## 4. How to `git clone` & Run on Kaggle

### Step 1: Push Your Local Repository to GitHub
From `/Users/imran/Downloads/dudu` on your Mac:
```bash
git init   # skip if already a git repo
git add plan.md ablation/
git commit -m "Add DualGate-DEC ablation suite and Kaggle runner"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
git push -u origin main
```

### Step 2: Create & Configure a Kaggle Notebook
1. Go to **Kaggle → Code → New Notebook**.
2. In the right sidebar (**Notebook options / Settings**):
   * **Internet:** Turn **ON** *(required for `git clone`, `pip install`, and `gdown` dataset downloads)*.
   * **Accelerator:** Select **GPU T4 x2** or **GPU P100**.
3. Either:
   * **Option A (Recommended):** Upload `ablation/DualGate_DEC_Ablation_Kaggle.ipynb` directly to Kaggle (**File → Import Notebook**), set `REPO_URL = "https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git"` in Cell 1, and click **Run All**.
   * **Option B:** In a blank Kaggle notebook, run Cell 1:
     ```python
     !git clone https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git /kaggle/working/dudu
     %cd /kaggle/working/dudu
     ```
     Then open/run `ablation/DualGate_DEC_Ablation_Kaggle.ipynb` (or copy its cells).

### Step 3: Choose Which Variants to Run (Recommended Presets)
Inside `DualGate_DEC_Ablation_Kaggle.ipynb` (Cell 1), configure `VARIANTS_TO_RUN`:
* **Quick Core Ablation (your 5 priority items + reference):**
  ```python
  VARIANTS_TO_RUN = [
      "Full_DualGate_DEC",
      "Abl_No_DEC",
      "Abl_NoGate_ConcatLinear",
      "Abl_Enc_1Layer_Each",
      "Abl_Enc_2Layer_Each",
      "Abl_Enc_3Layer_Each",
      "Abl_RNA_Only",
      "Abl_Aux_Only",
      "Abl_Loss_1Recon_JointOnly",
  ]
  ```
* **Full 26-Variant Sweep:** Set `VARIANTS_TO_RUN = "ALL"`.
* **Resume-Safe Execution:** The runner saves per-variant, per-seed results to `/kaggle/working/DualGate_DEC_Ablation_Outputs/ablation_per_seed_results.csv` after every seed and skips completed `(variant, dataset, seed)` rows if `SKIP_COMPLETED = True`.
