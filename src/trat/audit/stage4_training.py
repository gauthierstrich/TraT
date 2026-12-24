"""Audit Gate 4: Generalization, Multi-Baseline Benchmark (Ridge/GBDT/Momentum) & Placebo Check."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from trat.audit.core import AuditReport
from trat.config import ExperimentConfig
from trat.models.baselines import BaselinePredictions
from trat.training.engine import TrainingRunResult
from trat.training.metrics import safe_roc_auc, safe_spearman


def run_stage4_training_audit(
    run_result: TrainingRunResult,
    baselines: dict[str, BaselinePredictions],
    cfg: ExperimentConfig,
) -> AuditReport:
    """Audit convergence, baseline comparisons (incl. GBDT), and permutation placebo validity."""
    report = AuditReport(
        stage="stage4_training_audit",
        title="Training Convergence, Scientific Baseline Benchmark & Placebo Audit",
        experiment_name=cfg.experiment_name,
    )

    # 1. Finite training & validation supervised loss history
    train_losses = [h["train_supervised_loss"] for h in run_result.history]
    val_losses = [h["val_supervised_loss"] for h in run_result.history]
    all_finite = all(np.isfinite(train_losses)) and all(np.isfinite(val_losses))
    report.add_check(
        name="finite_loss_trajectories",
        passed=(all_finite and len(train_losses) > 0),
        message=(
            f"Completed {len(run_result.pretrain_history)} pretrain + {len(train_losses)} finetune epochs "
            f"on device={run_result.device}; best_epoch={run_result.best_epoch}, "
            f"best_val_sup_loss={run_result.best_val_supervised_loss:.5f}."
        ),
        metrics={
            "device": run_result.device,
            "pretrain_epochs_run": len(run_result.pretrain_history),
            "finetune_epochs_run": len(train_losses),
            "best_epoch": run_result.best_epoch,
            "best_val_supervised_loss": run_result.best_val_supervised_loss,
            "initial_train_sup_loss": train_losses[0] if train_losses else None,
            "final_train_sup_loss": train_losses[-1] if train_losses else None,
        },
        critical=True,
    )

    # 2. Baseline comparison (Transformer vs Ridge vs HistGBDT vs Causal Momentum)
    val_true = run_result.val_bundle.true_return_raw
    test_true = run_result.test_bundle.true_return_raw
    test_rug = run_result.test_bundle.true_rug
    tr_val_ic = run_result.val_bundle.metrics["spearman_ic"]
    tr_test_ic = run_result.test_bundle.metrics["spearman_ic"]

    baseline_table: dict[str, Any] = {
        "transformer": {
            "val_spearman_ic": tr_val_ic,
            "test_spearman_ic": tr_test_ic,
            "test_token_level_ic": run_result.test_bundle.metrics["token_level_spearman_ic"],
            "test_first_bar_ic": run_result.test_bundle.metrics["first_bar_spearman_ic"],
            "test_win_auc": run_result.test_bundle.metrics["win_roc_auc"],
            "test_rug_auc": run_result.test_bundle.metrics["rug_roc_auc"],
            "test_decile_spread": run_result.test_bundle.metrics["decile_spread"],
            "anomaly_vs_abs_return_ic": run_result.test_bundle.metrics["anomaly_vs_abs_return_spearman"],
            "anomaly_vs_rug_ic": run_result.test_bundle.metrics["anomaly_vs_rug_spearman"],
        }
    }
    for bname, bpred in baselines.items():
        v_ic, _ = safe_spearman(bpred.val_pred_return, val_true)
        t_ic, _ = safe_spearman(bpred.test_pred_return, test_true)
        t_rug_auc = safe_roc_auc(test_rug, bpred.test_pred_rug_prob)
        baseline_table[bname] = {
            "val_spearman_ic": round(v_ic, 5),
            "test_spearman_ic": round(t_ic, 5),
            "test_rug_auc": round(t_rug_auc, 5),
        }

    gbdt_ic = baseline_table.get("hist_gbdt", {}).get("test_spearman_ic", 0.0)
    report.add_check(
        name="baseline_benchmark_logged",
        passed=True,
        message=(
            f"Test Spearman IC -> Transformer={tr_test_ic:+.4f} "
            f"(tok={run_result.test_bundle.metrics['token_level_spearman_ic']:+.4f}), "
            f"HistGBDT={gbdt_ic:+.4f}, "
            f"Ridge={baseline_table['ridge_linear']['test_spearman_ic']:+.4f}, "
            f"Momentum={baseline_table['causal_momentum']['test_spearman_ic']:+.4f}."
        ),
        metrics=baseline_table,
        critical=False,
    )

    # 3. Label-Permutation Placebo Test
    rng = np.random.default_rng(cfg.seed + 777)
    preds_te = run_result.test_bundle.pred_return
    n_perm = cfg.audit.placebo_permutations
    perm_ics = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        shuf = rng.permutation(test_true)
        rho, _ = safe_spearman(preds_te, shuf)
        perm_ics[i] = rho

    mean_placebo_ic = float(np.mean(perm_ics))
    std_placebo_ic = float(np.std(perm_ics))
    emp_pval = float(np.mean(np.abs(perm_ics) >= abs(tr_test_ic)))

    placebo_sane = abs(mean_placebo_ic) < 0.03
    report.add_check(
        name="label_permutation_placebo_check",
        passed=placebo_sane,
        message=(
            f"Placebo ({n_perm} perms): mean_ic={mean_placebo_ic:+.5f} ± {std_placebo_ic:.5f}; "
            f"observed test_ic={tr_test_ic:+.5f} (empirical two-sided p={emp_pval:.4f})."
        ),
        metrics={
            "n_permutations": n_perm,
            "placebo_mean_ic": round(mean_placebo_ic, 5),
            "placebo_std_ic": round(std_placebo_ic, 5),
            "observed_test_ic": tr_test_ic,
            "empirical_two_sided_pvalue": round(emp_pval, 5),
        },
        critical=True,
    )

    report.metadata["val_metrics"] = run_result.val_bundle.metrics
    report.metadata["test_metrics"] = run_result.test_bundle.metrics
    report.save(Path(cfg.audit.reports_dir))
    report.enforce(strict=cfg.audit.strict_mode)
    return report
