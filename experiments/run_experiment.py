"""
Experiment Runner — MLflow-tracked Experiment Execution
=========================================================
Reference: experiments/experimental_design.md — Section 7

Provides a standardised experiment runner with full provenance:
  - Config hashing for exact reproducibility
  - Git hash and data DVC hash logging
  - Assumption logging (explicit scientific caveats stored as artefacts)
  - Model artefact registration in MLflow
"""

import hashlib
import json
import subprocess
import mlflow
import mlflow.pytorch


def get_git_hash() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True,
        )
        return result.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def run_experiment(
    config:   dict,
    model,
    train_fn,
    eval_fn,
) -> dict:
    """
    Standardised experiment runner with full provenance tracking.

    Args:
        config:   dict — hyperparameters and metadata.
                  Must include: "name" (str), "data_hash" (str),
                  optional: "assumptions" (list[str])
        model:    PyTorch nn.Module
        train_fn: callable(model, config) — runs training
        eval_fn:  callable(model, config) → dict of metric_name: float

    Returns:
        metrics: dict of evaluation results
    """
    config_hash = hashlib.md5(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()

    mlflow.set_experiment(config.get("mlflow_experiment", "biosymphony_v2"))

    with mlflow.start_run(run_name=f"{config['name']}_{config_hash[:8]}"):
        # Log all hyperparameters
        mlflow.log_params(config)
        mlflow.log_param("git_hash",  get_git_hash())
        mlflow.log_param("data_hash", config.get("data_hash", "unknown"))
        mlflow.log_param("config_hash", config_hash)

        # Log explicit scientific assumptions
        assumptions = config.get("assumptions", [])
        if assumptions:
            mlflow.log_text(
                "\n".join(f"- {a}" for a in assumptions),
                "assumptions.txt",
            )

        # Train
        train_fn(model, config)

        # Evaluate
        metrics = eval_fn(model, config)
        mlflow.log_metrics(metrics)

        # Register model artefact
        mlflow.pytorch.log_model(model, "model")

    return metrics
