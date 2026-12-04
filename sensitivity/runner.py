"""Unified sensitivity analysis runner reusing ablation's exact preprocessing, model, and metrics."""

import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scanpy as sc
import torch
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

from ablation.runner import (
    DEFAULT_DATASETS,
    DEFAULT_SEEDS,
    build_dual_graph,
    compute_chaos,
    compute_morans_i,
    compute_pas,
    compute_spatial_adj_norm,
    preprocess_modality,
    resolve_dataset_files,
    set_seed,
    train_variant_single_seed,
)
from ablation.variant_full import Full_DualGate_DEC
from .sweeps import build_2d_grid_configs, build_ofat_configs


def _config_signature(cfg: dict) -> Tuple:
    return (
        float(cfg["lambda_spatial"]),
        float(cfg["lambda_dec"]),
        int(cfg["num_neighbors"]),
        float(cfg["gamma"]),
        int(cfg["p_update_interval"]),
        int(cfg["out_channels"]),
        float(cfg["beta"]),
    )


def run_sensitivity_suite(
    sweep_params: Optional[List[str]] = None,
    include_2d_grid: bool = False,
    datasets: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
    output_dir: Optional[str] = None,
    pretrain_epochs: int = 250,
    finetune_epochs: int = 150,
    skip_completed: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run OFAT (and optional 2D grid) sensitivity analysis across datasets and seeds."""
    if datasets is None:
        datasets = DEFAULT_DATASETS
    if seeds is None:
        seeds = DEFAULT_SEEDS
    if output_dir is None:
        output_dir = (
            "/kaggle/working/DualGate_DEC_Sensitivity_Outputs"
            if os.path.exists("/kaggle/working")
            else "DualGate_DEC_Sensitivity_Outputs"
        )

    os.makedirs(output_dir, exist_ok=True)
    per_seed_csv = os.path.join(output_dir, "sensitivity_per_seed_results.csv")
    summary_csv = os.path.join(output_dir, "sensitivity_summary_mean_std.csv")

    configs = build_ofat_configs(sweep_params)
    if include_2d_grid:
        configs.extend(build_2d_grid_configs())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Sensitivity Runner] Device={device} | Configs={len(configs)} | Datasets={datasets} | Seeds={len(seeds)}")

    records: List[dict] = []
    completed_keys = set()
    # Cache computed metrics by (dataset, seed, config_signature) so default config isn't re-trained
    eval_cache: Dict[Tuple, dict] = {}

    if skip_completed and os.path.exists(per_seed_csv):
        prev_df = pd.read_csv(per_seed_csv)
        records = prev_df.to_dict("records")
        for r in records:
            key = (r["Sweep_Param"], str(r["Sweep_Value"]), r["Dataset"], int(r["Seed"]))
            completed_keys.add(key)
            sig = (
                float(r["lambda_spatial"]),
                float(r["lambda_dec"]),
                int(r["num_neighbors"]),
                float(r["gamma"]),
                int(r["p_update_interval"]),
                int(r["out_channels"]),
                float(r["beta"]),
            )
            eval_cache[(r["Dataset"], int(r["Seed"]), sig)] = r
        print(f"[Resume] Loaded {len(completed_keys)} completed rows.")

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
        y_true = adata_RNA.obs["ground_truth"].astype(str)

        graph_cache: Dict[int, Tuple] = {}

        for sweep_param, sweep_val, cfg in configs:
            k_nn = int(cfg["num_neighbors"])
            if k_nn not in graph_cache:
                g_data = build_dual_graph(RNA_data, ADT_data, cell_positions, device=device, num_neighbors=k_nn)
                sp_adj = compute_spatial_adj_norm(g_data.dist_edge_index, len(RNA_data), device=device)
                graph_cache[k_nn] = (g_data, sp_adj)
            graph_data, spatial_adj_norm = graph_cache[k_nn]

            sig = _config_signature(cfg)

            for seed in seeds:
                row_key = (sweep_param, str(sweep_val), dataset_name, int(seed))
                if row_key in completed_keys:
                    continue

                cache_key = (dataset_name, int(seed), sig)
                if cache_key in eval_cache:
                    cached = dict(eval_cache[cache_key])
                    cached["Sweep_Param"] = sweep_param
                    cached["Sweep_Value"] = str(sweep_val)
                    records.append(cached)
                    completed_keys.add(row_key)
                    pd.DataFrame(records).to_csv(per_seed_csv, index=False)
                    continue

                set_seed(seed)
                model = Full_DualGate_DEC(
                    in_channels=RNA_data.shape[1],
                    hidden_channels=512,
                    out_channels=int(cfg["out_channels"]),
                    q_dim=ADT_data.shape[1],
                    num_clusters=n_clusters,
                    beta=float(cfg["beta"]),
                    gamma=float(cfg["gamma"]),
                    delta=1.0,
                    lambda_dec=float(cfg["lambda_dec"]),
                    lambda_spatial=float(cfg["lambda_spatial"]),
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
                    p_update_interval=int(cfg["p_update_interval"]),
                    run_stage2=True,
                    bridge_mode="ending",
                )
                duration = round(time.time() - t0, 2)
                y_pred = best_labels.astype(str)

                row = {
                    "Sweep_Param": sweep_param,
                    "Sweep_Value": str(sweep_val),
                    "Dataset": dataset_name,
                    "Seed": int(seed),
                    "lambda_spatial": float(cfg["lambda_spatial"]),
                    "lambda_dec": float(cfg["lambda_dec"]),
                    "num_neighbors": int(cfg["num_neighbors"]),
                    "gamma": float(cfg["gamma"]),
                    "p_update_interval": int(cfg["p_update_interval"]),
                    "out_channels": int(cfg["out_channels"]),
                    "beta": float(cfg["beta"]),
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
                eval_cache[cache_key] = dict(row)
                completed_keys.add(row_key)
                pd.DataFrame(records).to_csv(per_seed_csv, index=False)
                print(
                    f"[{dataset_name}] {sweep_param}={sweep_val} | Seed {seed:4d} | "
                    f"ARI={row['ARI']:.4f} NMI={row['NMI']:.4f} AMI={row['AMI']:.4f} "
                    f"Sil={row['Silhouette']:.4f} DBI={row['DBI']:.4f} "
                    f"Moran={row['Morans_I']:.4f} PAS={row['PAS']:.4f} CHAOS={row['CHAOS']:.4f} | {duration:.1f}s"
                )

    df_all = pd.DataFrame(records)
    metric_cols = [
        "ARI", "NMI", "AMI", "Homogeneity", "V_Measure", "FMI",
        "Silhouette", "CHI", "DBI", "Morans_I", "PAS", "CHAOS", "Time_s",
    ]
    summary_rows = []
    for (sp_param, sp_val, ds), grp in df_all.groupby(["Sweep_Param", "Sweep_Value", "Dataset"], sort=False):
        entry = {"Sweep_Param": sp_param, "Sweep_Value": sp_val, "Dataset": ds, "Seeds": len(grp)}
        for col in metric_cols:
            entry[f"{col}_Mean"] = grp[col].mean()
            entry[f"{col}_Std"] = grp[col].std()
        summary_rows.append(entry)

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(summary_csv, index=False)

    print("\n" + "=" * 100)
    print("SENSITIVITY SUMMARY (MEAN ± STD ACROSS SEEDS)")
    print("=" * 100)
    pretty_rows = []
    for _, r in df_summary.iterrows():
        pretty_rows.append({
            "Param": r["Sweep_Param"],
            "Value": r["Sweep_Value"],
            "Dataset": r["Dataset"],
            "Seeds": int(r["Seeds"]),
            **{c: f"{r[f'{c}_Mean']:.4f} ± {r[f'{c}_Std']:.4f}" for c in metric_cols},
        })
    print(pd.DataFrame(pretty_rows).to_string(index=False))
    print("=" * 100)
    print(f"Saved per-seed results -> {per_seed_csv}")
    print(f"Saved summary results  -> {summary_csv}")
    return df_all, df_summary
