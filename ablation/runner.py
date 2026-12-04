"""Unified ablation runner: dataset download, preprocessing, graph construction, 250+150 training, and 12-metric evaluation."""

import copy
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    fowlkes_mallows_score,
    homogeneity_score,
    normalized_mutual_info_score,
    silhouette_score,
    v_measure_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors, kneighbors_graph
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data

from .registry import ABLATION_REGISTRY

DATASET_URLS: Dict[str, str] = {
    "10x_human_lymph_node_A1": "https://drive.google.com/drive/folders/10z1N4MwW8Y49o8GlkYGBKVx1N7fiMuyC",
    "10x_human_lymph_node_D1": "https://drive.google.com/drive/folders/1-g_Ca2XMaMXF-MisuVY-wobWDX86O6zz",
    "Mouse_Brain_E11_S1": "https://drive.google.com/drive/folders/1zRwDJrYnks0LRzlAVRqPU7jE_OcStgPo",
    "Mouse_Brain_E13_S1": "https://drive.google.com/drive/folders/1GOufwIRjjfcd9Bi2GKtebzKoPCg2jVud",
    "Mouse_Brain_E15_S1": "https://drive.google.com/drive/folders/1rHkTL5OF5qPsEERypRGMS51SjUQ69tdD",
    "Mouse_Brain_E18_S1": "https://drive.google.com/drive/folders/1Xj1LNIAY93biS6JIMKNRODn5GvtCKADB",
}

DEFAULT_DATASETS = ["10x_human_lymph_node_D1", "Mouse_Brain_E11_S1"]
DEFAULT_SEEDS = [42, 0, 123, 1234, 2022, 2023, 2024, 1337]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


class DualGraphData(Data):
    def __init__(self, x_RNA, x_ADT, sim_edge_index, sim_edge_weight,
                 dist_edge_index, dist_edge_weight, common_edge_index, common_edge_weight):
        super().__init__()
        self.x_RNA = x_RNA
        self.x_ADT = x_ADT
        self.sim_edge_index = sim_edge_index
        self.sim_edge_weight = sim_edge_weight
        self.dist_edge_index = dist_edge_index
        self.dist_edge_weight = dist_edge_weight
        self.common_edge_index = common_edge_index
        self.common_edge_weight = common_edge_weight


def resolve_dataset_files(dataset_name: str) -> Tuple[str, str, str, str]:
    folder_url = DATASET_URLS[dataset_name]
    candidate_dirs = [
        f"/kaggle/input/{dataset_name}",
        f"/kaggle/working/data/{dataset_name}",
        f"data/{dataset_name}",
        f"data/6_Datasets/{dataset_name}",
        f"../data/6_Datasets/{dataset_name}",
    ]
    base_dir = next((c for c in candidate_dirs if os.path.exists(c)), None)
    if base_dir is None:
        base_dir = f"/kaggle/working/data/{dataset_name}" if os.path.exists("/kaggle/working") else f"data/{dataset_name}"
        os.makedirs(base_dir, exist_ok=True)
        print(f"Downloading dataset {dataset_name} via gdown...")
        os.system(f'gdown --folder "{folder_url}" --output "{base_dir}"')

    rna_path = os.path.join(base_dir, "adata_RNA.h5ad")
    if dataset_name.startswith("10x"):
        aux_path = os.path.join(base_dir, "adata_ADT.h5ad")
        anno_path = os.path.join(base_dir, "annotation.csv")
        gt_col = "manual-anno"
    else:
        aux_path = os.path.join(base_dir, "adata_ATAC.h5ad")
        anno_path = os.path.join(base_dir, "anno.csv")
        gt_col = "cluster"

    if not (os.path.exists(rna_path) and os.path.exists(aux_path) and os.path.exists(anno_path)):
        print(f"Re-downloading missing files for {dataset_name}...")
        os.system(f'gdown --folder "{folder_url}" --output "{base_dir}"')

    return rna_path, aux_path, anno_path, gt_col


def _tfidf(X):
    idf = X.shape[0] / (X.sum(axis=0) + 1e-12)
    if sp.issparse(X):
        tf = X.multiply(1.0 / (X.sum(axis=1) + 1e-12))
        return sp.csr_matrix(tf.multiply(idf))
    tf = X / (X.sum(axis=1, keepdims=True) + 1e-12)
    return tf * idf


def _clr_normalize(adata_adt: ad.AnnData) -> None:
    def seurat_clr(x):
        s = np.sum(np.log1p(x[x > 0]))
        exp = np.exp(s / len(x)) if len(x) > 0 else 1.0
        return np.log1p(x / (exp + 1e-12))

    X = adata_adt.X.toarray() if sp.issparse(adata_adt.X) else np.array(adata_adt.X)
    adata_adt.X = np.apply_along_axis(seurat_clr, 1, X)


def preprocess_modality(adata_RNA, adata_omics2, dataset_name: str):
    adata_RNA = adata_RNA.copy()
    adata_omics2 = adata_omics2.copy()

    sc.pp.filter_genes(adata_RNA, min_cells=10)
    try:
        sc.pp.highly_variable_genes(adata_RNA, flavor="seurat_v3", n_top_genes=3000)
    except Exception:
        sc.pp.normalize_total(adata_RNA, target_sum=1e4)
        sc.pp.log1p(adata_RNA)
        sc.pp.highly_variable_genes(adata_RNA, flavor="seurat", n_top_genes=3000)

    if "log1p" not in adata_RNA.uns:
        sc.pp.normalize_total(adata_RNA, target_sum=1e4)
        sc.pp.log1p(adata_RNA)

    sc.pp.scale(adata_RNA)
    RNA_expression = adata_RNA[:, adata_RNA.var["highly_variable"]].X
    if sp.issparse(RNA_expression):
        RNA_expression = RNA_expression.toarray()

    if dataset_name.startswith("10x"):
        _clr_normalize(adata_omics2)
        sc.pp.scale(adata_omics2)
        ADT_expression = adata_omics2.X.toarray() if sp.issparse(adata_omics2.X) else np.array(adata_omics2.X)
    else:
        adata_omics2.X = _tfidf(adata_omics2.X)
        sc.pp.normalize_total(adata_omics2, target_sum=1e4)
        sc.pp.log1p(adata_omics2)
        n_comps = min(50, adata_omics2.shape[1])
        X_atac = adata_omics2.X.toarray() if sp.issparse(adata_omics2.X) else adata_omics2.X
        ADT_expression = PCA(n_components=n_comps, random_state=42).fit_transform(X_atac)

    return RNA_expression, ADT_expression, adata_RNA, adata_omics2


def build_dual_graph(RNA_expression, ADT_expression, cell_positions, device="cpu", num_neighbors=15):
    similarity_matrix = cosine_similarity(RNA_expression)
    nbrs = NearestNeighbors(n_neighbors=num_neighbors + 1, metric="cosine").fit(RNA_expression)
    _, indices = nbrs.kneighbors(RNA_expression)

    adjacency_matrix = np.zeros_like(similarity_matrix, dtype=int)
    for i in range(len(RNA_expression)):
        for j in indices[i][1:]:
            adjacency_matrix[i, j] = 1
            adjacency_matrix[j, i] = 1

    sim_edge_index = torch.tensor(np.array(np.nonzero(adjacency_matrix)), dtype=torch.long).to(device)
    sim_edge_weight = torch.tensor(similarity_matrix[adjacency_matrix > 0], dtype=torch.float).to(device)

    knn_graph = kneighbors_graph(cell_positions, n_neighbors=num_neighbors, mode="distance", include_self=False)
    knn_graph = knn_graph.maximum(knn_graph.T)
    dist_edge_index = torch.tensor(np.array(knn_graph.nonzero()), dtype=torch.long).to(device)
    dist_edge_weight = torch.tensor(knn_graph.data, dtype=torch.float).to(device)

    sim_edges = set(zip(sim_edge_index[0].tolist(), sim_edge_index[1].tolist()))
    dist_edges = set(zip(dist_edge_index[0].tolist(), dist_edge_index[1].tolist()))
    common_edges = sim_edges.intersection(dist_edges)
    common_edge_index = torch.tensor(list(zip(*common_edges)), dtype=torch.long).to(device)
    common_edge_weight = torch.ones(common_edge_index.size(1), dtype=torch.float).to(device)

    x_RNA = torch.tensor(RNA_expression, dtype=torch.float).to(device)
    x_ADT = torch.tensor(ADT_expression, dtype=torch.float).to(device)
    return DualGraphData(x_RNA, x_ADT, sim_edge_index, sim_edge_weight,
                         dist_edge_index, dist_edge_weight, common_edge_index, common_edge_weight)


def compute_spatial_adj_norm(dist_edge_index, num_nodes: int, device="cpu"):
    adj = torch.sparse_coo_tensor(dist_edge_index, torch.ones(dist_edge_index.size(1), device=device),
                                  size=(num_nodes, num_nodes)).to_dense()
    adj = adj + torch.eye(num_nodes, device=device)
    deg = adj.sum(dim=1, keepdim=True)
    return adj / (deg + 1e-12)


def compute_morans_i(coords: np.ndarray, labels: np.ndarray, k: int = 10) -> float:
    coords_arr = np.asarray(coords, dtype=np.float64)
    labels_arr = np.asarray(labels)
    n_spots = len(labels_arr)
    k_eff = min(k, n_spots - 1)
    if k_eff <= 0:
        return 0.0
    W = kneighbors_graph(coords_arr, n_neighbors=k_eff, mode="connectivity", include_self=False)
    W = W.maximum(W.T).tocsr()
    W_sum = float(W.sum())
    if W_sum <= 0.0:
        return 0.0
    moran_vals = []
    for cl in np.unique(labels_arr):
        y = (labels_arr == cl).astype(np.float64)
        y_c = y - y.mean()
        denom = float(np.dot(y_c, y_c))
        if denom <= 1e-12:
            continue
        num = float(y_c @ (W @ y_c))
        moran_vals.append((n_spots / W_sum) * (num / denom))
    return float(np.mean(moran_vals)) if moran_vals else 0.0


def compute_pas(coords: np.ndarray, labels: np.ndarray, k: int = 10) -> float:
    coords_arr = np.asarray(coords, dtype=np.float64)
    labels_arr = np.asarray(labels)
    n_spots = len(labels_arr)
    k_eff = min(k, n_spots - 1)
    if k_eff <= 0:
        return 0.0
    nbrs = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean").fit(coords_arr)
    _, indices = nbrs.kneighbors(coords_arr)
    neighbor_labels = labels_arr[indices[:, 1:]]
    diff_frac = np.mean(neighbor_labels != labels_arr[:, None], axis=1)
    return float(np.mean(diff_frac > 0.5))


def compute_chaos(coords: np.ndarray, labels: np.ndarray) -> float:
    coords_arr = np.asarray(coords, dtype=np.float64)
    labels_arr = np.asarray(labels)
    if len(labels_arr) <= 1:
        return 0.0
    coords_norm = StandardScaler().fit_transform(coords_arr)
    total_dist = 0.0
    for lab in np.unique(labels_arr):
        pts = coords_norm[labels_arr == lab]
        if len(pts) <= 1:
            continue
        nbrs = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(pts)
        dists, _ = nbrs.kneighbors(pts)
        total_dist += float(np.sum(dists[:, 1]))
    return float(total_dist / len(labels_arr))


def train_variant_single_seed(
    model,
    data,
    spatial_adj_norm,
    num_clusters: int,
    seed: int,
    pretrain_epochs: int = 250,
    finetune_epochs: int = 150,
    lr: float = 1e-3,
    p_update_interval: int = 5,
    run_stage2: bool = True,
    bridge_mode: str = "ending",
):
    optimizer_stage1 = torch.optim.Adam(model.parameters(), lr=lr)
    best_sil = -1.0
    best_epoch = 0
    best_stage = "Pre-train"
    best_embeddings = None
    best_labels = None
    best_stage1_state = None

    # Stage 1: Representation Pre-training
    for epoch in range(pretrain_epochs):
        model.train()
        optimizer_stage1.zero_grad()
        sim_z, dist_z, fused_z, fused_pro, pro, _, _ = model(data, compute_dec=False)
        loss, _, _, _ = model.compute_losses(data, sim_z, dist_z, fused_z, fused_pro, pro, stage=1)
        loss.backward()
        optimizer_stage1.step()

        model.eval()
        with torch.no_grad():
            _, _, _, fused_pro_eval, _, _, _ = model(data, compute_dec=False)
            epoch_emb = fused_pro_eval.cpu().numpy()

        epoch_labels = KMeans(n_clusters=num_clusters, n_init=10, random_state=seed).fit_predict(epoch_emb)
        try:
            sil = float(silhouette_score(epoch_emb, epoch_labels))
        except Exception:
            sil = -1.0

        if sil > best_sil:
            best_sil = sil
            best_epoch = epoch + 1
            best_stage = "Pre-train"
            best_embeddings = epoch_emb.copy()
            best_labels = epoch_labels.copy()
            if bridge_mode == "peak":
                best_stage1_state = copy.deepcopy(model.state_dict())

    if not run_stage2 or model.dec is None:
        return best_embeddings, best_labels, best_epoch, best_stage

    # Bridge: Ending-Weight (default) or Peak-Silhouette
    if bridge_mode == "peak" and best_stage1_state is not None:
        model.load_state_dict(best_stage1_state)

    model.eval()
    with torch.no_grad():
        _, _, _, fused_pro_bridge, _, _, _ = model(data, compute_dec=False)
        bridge_emb = fused_pro_bridge.cpu().numpy()

    kmeans_init = KMeans(n_clusters=num_clusters, n_init=20, random_state=seed)
    kmeans_init.fit(bridge_emb)
    model.init_cluster_centers(kmeans_init.cluster_centers_)

    # Stage 2: Spatial Potts Consensus DEC Fine-Tuning
    optimizer_stage2 = torch.optim.Adam(model.parameters(), lr=lr * 0.1)
    p_target = None

    for epoch in range(finetune_epochs):
        curr_epoch = pretrain_epochs + epoch + 1
        model.train()

        if epoch % p_update_interval == 0 or p_target is None:
            with torch.no_grad():
                _, _, _, f_pro_curr, _, _, _ = model(data, compute_dec=False)
                q_curr = model.dec.compute_q(f_pro_curr)
                p_target = model.dec.compute_spatial_target_p(q_curr, spatial_adj_norm)

        optimizer_stage2.zero_grad()
        sim_z, dist_z, fused_z, fused_pro, pro, q, kl_loss, _, _ = model(data, compute_dec=True, p_target=p_target)
        loss, _, _, _ = model.compute_losses(data, sim_z, dist_z, fused_z, fused_pro, pro, kl_loss=kl_loss, stage=2)
        loss.backward()
        optimizer_stage2.step()

        model.eval()
        with torch.no_grad():
            _, _, _, fused_pro_eval, _, _, _ = model(data, compute_dec=False)
            q_eval = model.dec.compute_q(fused_pro_eval)
            epoch_emb = fused_pro_eval.cpu().numpy()
            preds_q = q_eval.argmax(dim=1).cpu().numpy()

        n_unique_q = len(np.unique(preds_q))
        sil_q = float(silhouette_score(epoch_emb, preds_q)) if n_unique_q >= 2 else -1.0
        try:
            km_preds = KMeans(n_clusters=num_clusters, n_init=5, random_state=seed).fit_predict(epoch_emb)
            sil_km = float(silhouette_score(epoch_emb, km_preds))
        except Exception:
            sil_km = -1.0

        if sil_q >= sil_km and n_unique_q >= 2:
            sil, epoch_labels = sil_q, preds_q
        else:
            sil, epoch_labels = sil_km, km_preds

        if sil > best_sil:
            best_sil = sil
            best_epoch = curr_epoch
            best_stage = "DEC-Potts"
            best_embeddings = epoch_emb.copy()
            best_labels = epoch_labels.copy()

    return best_embeddings, best_labels, best_epoch, best_stage


def run_ablation_suite(
    variants: Optional[List[str]] = None,
    datasets: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
    output_dir: Optional[str] = None,
    pretrain_epochs: int = 250,
    finetune_epochs: int = 150,
    skip_completed: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run selected ablation variants across datasets and seeds, saving per-seed and summary CSVs."""
    if variants is None or variants == "ALL":
        variants = list(ABLATION_REGISTRY.keys())
    if datasets is None:
        datasets = DEFAULT_DATASETS
    if seeds is None:
        seeds = DEFAULT_SEEDS
    if output_dir is None:
        output_dir = "/kaggle/working/DualGate_DEC_Ablation_Outputs" if os.path.exists("/kaggle/working") else "DualGate_DEC_Ablation_Outputs"

    os.makedirs(output_dir, exist_ok=True)
    per_seed_csv = os.path.join(output_dir, "ablation_per_seed_results.csv")
    summary_csv = os.path.join(output_dir, "ablation_summary_mean_std.csv")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Ablation Runner] Device={device} | Variants={len(variants)} | Datasets={datasets} | Seeds={len(seeds)}")

    records: List[dict] = []
    completed_keys = set()
    if skip_completed and os.path.exists(per_seed_csv):
        prev_df = pd.read_csv(per_seed_csv)
        records = prev_df.to_dict("records")
        completed_keys = {(r["Variant"], r["Dataset"], int(r["Seed"])) for r in records}
        print(f"[Resume] Loaded {len(completed_keys)} completed (Variant, Dataset, Seed) rows.")

    for dataset_name in datasets:
        rna_path, aux_path, anno_path, gt_col = resolve_dataset_files(dataset_name)
        adata_RNA = sc.read_h5ad(rna_path)
        adata_omics2 = sc.read_h5ad(aux_path)
        anno_df = pd.read_csv(anno_path, index_col=0)
        gt_values = anno_df[gt_col] if isinstance(anno_df[gt_col], pd.Series) else anno_df[gt_col].iloc[:, 0]
        adata_RNA.obs["ground_truth"] = gt_values.values
        n_clusters = int(adata_RNA.obs["ground_truth"].dropna().nunique())

        RNA_data, ADT_data, adata_RNA, _ = preprocess_modality(adata_RNA, adata_omics2, dataset_name)
        cell_positions = np.asarray(adata_RNA.obsm["spatial"])
        graph_data = build_dual_graph(RNA_data, ADT_data, cell_positions, device=device, num_neighbors=15)
        spatial_adj_norm = compute_spatial_adj_norm(graph_data.dist_edge_index, len(RNA_data), device=device)
        y_true = adata_RNA.obs["ground_truth"].astype(str)

        for variant_id in variants:
            model_cls, axis_name, train_cfg = ABLATION_REGISTRY[variant_id]
            for seed in seeds:
                if (variant_id, dataset_name, int(seed)) in completed_keys:
                    continue

                set_seed(seed)
                model = model_cls(
                    in_channels=RNA_data.shape[1],
                    hidden_channels=512,
                    out_channels=64,
                    q_dim=ADT_data.shape[1],
                    num_clusters=n_clusters,
                ).to(device)

                t0 = time.time()
                best_emb, best_labels, best_ep, best_stg = train_variant_single_seed(
                    model=model,
                    data=graph_data,
                    spatial_adj_norm=spatial_adj_norm,
                    num_clusters=n_clusters,
                    seed=seed,
                    pretrain_epochs=pretrain_epochs,
                    finetune_epochs=finetune_epochs,
                    run_stage2=train_cfg.get("run_stage2", True),
                    bridge_mode=train_cfg.get("bridge_mode", "ending"),
                )
                duration = round(time.time() - t0, 2)
                y_pred = best_labels.astype(str)

                row = {
                    "Axis": axis_name,
                    "Variant": variant_id,
                    "Dataset": dataset_name,
                    "Seed": int(seed),
                    "ARI": float(adjusted_rand_score(y_true, y_pred)),
                    "NMI": float(normalized_mutual_info_score(y_true, y_pred)),
                    "AMI": float(adjusted_mutual_info_score(y_true, y_pred)),
                    "Homogeneity": float(homogeneity_score(y_true, y_pred)),
                    "V_Measure": float(v_measure_score(y_true, y_pred)),
                    "FMI": float(fowlkes_mallows_score(y_true, y_pred)),
                    "Silhouette": float(silhouette_score(best_emb, best_labels)),
                    "CHI": float(calinski_harabasz_score(best_emb, best_labels)),
                    "DBI": float(davies_bouldin_score(best_emb, best_labels)),
                    "Morans_I": compute_morans_i(cell_positions, best_labels, k=10),
                    "PAS": compute_pas(cell_positions, best_labels, k=10),
                    "CHAOS": compute_chaos(cell_positions, best_labels),
                    "Best_Epoch": int(best_ep),
                    "Best_Stage": best_stg,
                    "Time_s": duration,
                }
                records.append(row)
                pd.DataFrame(records).to_csv(per_seed_csv, index=False)
                print(f"[{dataset_name}] {variant_id:28s} | Seed {seed:4d} | ARI={row['ARI']:.4f} | NMI={row['NMI']:.4f} | Sil={row['Silhouette']:.4f} | {duration:.1f}s")

    df_all = pd.DataFrame(records)
    metric_cols = ["ARI", "NMI", "AMI", "Homogeneity", "V_Measure", "FMI",
                   "Silhouette", "CHI", "DBI", "Morans_I", "PAS", "CHAOS", "Time_s"]
    summary_rows = []
    for (axis, var, ds), grp in df_all.groupby(["Axis", "Variant", "Dataset"], sort=False):
        entry = {"Axis": axis, "Variant": var, "Dataset": ds, "Seeds": len(grp)}
        for col in metric_cols:
            entry[f"{col}_Mean"] = grp[col].mean()
            entry[f"{col}_Std"] = grp[col].std()
        summary_rows.append(entry)

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(summary_csv, index=False)
    print(f"\nSaved per-seed results -> {per_seed_csv}")
    print(f"Saved summary results  -> {summary_csv}")
    return df_all, df_summary
