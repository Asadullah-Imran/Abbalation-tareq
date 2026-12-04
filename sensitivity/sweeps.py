"""Hyperparameter sweep definitions for DualGate-DEC sensitivity analysis."""

from typing import Dict, List, Any

DEFAULT_PARAMS: Dict[str, Any] = {
    "lambda_spatial": 0.15,
    "lambda_dec": 1.0,
    "num_neighbors": 15,
    "gamma": 10.0,
    "p_update_interval": 5,
    "out_channels": 64,
    "beta": 25.0,
}

# One-Factor-at-a-Time (OFAT) sweeps
OFAT_SWEEPS: Dict[str, List[Any]] = {
    # Core 3 spatial & graph hyperparameters (2x3 publication figure)
    "gamma": [2.5, 5.0, 10.0, 15.0],
    "num_neighbors": [5, 10, 15, 20],
    "lambda_spatial": [0.05, 0.10, 0.15, 0.25],
    # Optional expanded sweeps
    "lambda_dec": [0.1, 0.5, 1.0, 2.0, 5.0],
    "p_update_interval": [1, 3, 5, 10, 20],
    "out_channels": [16, 32, 64, 128],
    "beta": [5.0, 10.0, 25.0, 50.0],
}

# Optional 2D interaction grid
GRID_2D_PARAMS = {
    "lambda_spatial": [0.0, 0.10, 0.15, 0.30],
    "lambda_dec": [0.5, 1.0, 2.0, 5.0],
}


def build_ofat_configs(params_to_sweep=None):
    """Build list of (sweep_param, sweep_value, config_dict) for OFAT sweeps."""
    if params_to_sweep is None:
        params_to_sweep = ["gamma", "num_neighbors", "lambda_spatial"]
    configs = []
    for param in params_to_sweep:
        if param not in OFAT_SWEEPS:
            raise ValueError(f"Unknown sweep parameter: {param}")
        for val in OFAT_SWEEPS[param]:
            cfg = dict(DEFAULT_PARAMS)
            cfg[param] = val
            configs.append((param, val, cfg))
    return configs


def build_2d_grid_configs():
    """Build list of ('grid_2d', label, config_dict) for lambda_spatial x lambda_dec."""
    configs = []
    for ls in GRID_2D_PARAMS["lambda_spatial"]:
        for ld in GRID_2D_PARAMS["lambda_dec"]:
            cfg = dict(DEFAULT_PARAMS)
            cfg["lambda_spatial"] = ls
            cfg["lambda_dec"] = ld
            configs.append(("grid_2d", f"ls={ls}_ld={ld}", cfg))
    return configs
