"""Audit Gate 2: Future-Perturbation Lookahead Proof, Post-Migration & Alignment Invariants."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from trat.audit.core import AuditReport
from trat.config import ExperimentConfig
from trat.data.features import compute_causal_bars_from_swaps


def run_stage2_causality_audit(cfg: ExperimentConfig) -> AuditReport:
    """Prove mathematically (via future-data perturbation) zero lookahead bias in features & labels."""
    pdir = Path(cfg.data.processed_dir)
    tokens = pl.read_parquet(pdir / "tokens.parquet")
    decisions = pl.read_parquet(pdir / "decisions.parquet")
    sample_swaps = pl.read_parquet(pdir / "audit_sample_swaps.parquet")
    arrays = np.load(pdir / "tensors.npz")

    report = AuditReport(
        stage="stage2_causal_alignment",
        title="Causal Feature Invariance (Future-Perturbation Proof) & Label Alignment Audit",
        experiment_name=cfg.experiment_name,
    )

    # 1. Zero NaN / Inf across all stored tensors and decision targets
    nan_inf_counts: dict[str, int] = {}
    for key in ("static_raw", "bars_raw", "static_scaled", "bars_scaled"):
        arr = arrays[key]
        nan_inf_counts[key] = int(np.sum(~np.isfinite(arr)))
    for col in ("entry_price", "exit_price", "gross_simple_ret", "gross_log_ret", "mae", "is_rug"):
        vals = decisions[col].to_numpy()
        nan_inf_counts[f"decisions.{col}"] = int(np.sum(~np.isfinite(vals)))

    total_bad = sum(nan_inf_counts.values())
    report.add_check(
        name="zero_nan_inf_values",
        passed=(total_bad == 0),
        message=f"Total non-finite values across tensors and labels: {total_bad}.",
        metrics=nan_inf_counts,
        critical=True,
    )

    # 2. Strict Post-Migration & Non-HFT Execution Firewall on EVERY decision row
    min_dec_sec = float(cfg.data.min_obs_bars * cfg.data.bar_seconds)
    min_delay = float(cfg.data.execution_delay_seconds)
    min_hold_sec = float(cfg.data.horizon_bars * cfg.data.bar_seconds - cfg.data.execution_window_seconds)

    viol_post_mig = int(decisions.filter(pl.col("decision_rel_sec") < min_dec_sec - 1e-6).height)
    viol_delay = int(
        decisions.filter(
            (pl.col("entry_fill_rel_sec") - pl.col("decision_rel_sec")) < min_delay - 1e-6
        ).height
    )
    viol_hold = int(
        decisions.filter(
            (pl.col("exit_target_rel_sec") - pl.col("entry_fill_rel_sec")) < min_hold_sec - 1e-6
        ).height
    )
    viol_liq = int(
        decisions.filter(
            (pl.col("past_cum_sol_vol") < cfg.data.min_cum_sol_volume - 1e-6)
            | (pl.col("past_cum_swaps") < cfg.data.min_cum_swaps)
        ).height
    )

    report.add_check(
        name="post_migration_and_delay_firewall",
        passed=(viol_post_mig == 0 and viol_delay == 0 and viol_hold == 0 and viol_liq == 0),
        message=(
            f"Firewall violations across {decisions.height:,} decisions: "
            f"post_mig={viol_post_mig}, exec_delay={viol_delay}, holding={viol_hold}, causal_liq={viol_liq}."
        ),
        metrics={
            "total_decisions": decisions.height,
            "viol_post_mig": viol_post_mig,
            "viol_exec_delay": viol_delay,
            "viol_holding_horizon": viol_hold,
            "viol_causal_liquidity_filter": viol_liq,
        },
        critical=True,
    )

    # 3. GOLD-STANDARD FUTURE-PERTURBATION INVARIANCE PROOF
    # Corrupt EVERY raw swap after t_dec(b) -> features[0..b] MUST be identical (max diff == 0.0)!
    swaps_by_mint = {
        k[0]: df for k, df in sample_swaps.partition_by("mint", as_dict=True).items()
    }
    tok_lookup = {
        row["mint"]: row
        for row in tokens.filter(pl.col("mint").is_in(list(swaps_by_mint.keys()))).iter_rows(named=True)
    }

    test_bars = [
        cfg.data.min_obs_bars - 1,
        min(cfg.data.max_obs_bars - 2, cfg.data.min_obs_bars + 10),
        cfg.data.max_obs_bars - 2,
    ]
    max_abs_diff = 0.0
    tokens_tested = 0
    checks_executed = 0

    for mint in sorted(swaps_by_mint.keys())[: cfg.audit.causality_sample_tokens]:
        if mint not in tok_lookup:
            continue
        tok = tok_lookup[mint]
        df_s = swaps_by_mint[mint]
        grad_us = int(tok["grad_block_time"].timestamp() * 1_000_000)
        rel_sec = (df_s["block_time"].dt.epoch("us").to_numpy() - grad_us).astype(np.float64) / 1e6
        prices = df_s["price_sol"].to_numpy().astype(np.float64)
        vols = df_s["sol_vol"].to_numpy().astype(np.float64)
        is_buy = df_s["is_buy"].to_numpy().astype(bool)
        tr_codes = df_s["trader"].fill_null("unknown").cast(pl.Categorical).to_physical().to_numpy()
        is_arb = df_s["is_arb_bot"].to_numpy().astype(bool)
        init_p = float(tok["grad_init_price"])

        orig_bars, _, _, _ = compute_causal_bars_from_swaps(
            rel_sec, prices, vols, is_buy, tr_codes, is_arb,
            grad_init_price=init_p,
            num_bars=cfg.data.max_obs_bars,
            bar_seconds=cfg.data.bar_seconds,
        )

        tokens_tested += 1
        for b in test_bars:
            cutoff_sec = float((b + 1) * cfg.data.bar_seconds)
            future_mask = rel_sec > cutoff_sec
            if not np.any(future_mask):
                continue

            p_mut = prices.copy()
            v_mut = vols.copy()
            b_mut = is_buy.copy()
            arb_mut = is_arb.copy()
            p_mut[future_mask] *= 1000.0
            v_mut[future_mask] *= 500.0
            b_mut[future_mask] = ~b_mut[future_mask]
            arb_mut[future_mask] = ~arb_mut[future_mask]

            mut_bars, _, _, _ = compute_causal_bars_from_swaps(
                rel_sec, p_mut, v_mut, b_mut, tr_codes, arb_mut,
                grad_init_price=init_p,
                num_bars=cfg.data.max_obs_bars,
                bar_seconds=cfg.data.bar_seconds,
            )
            diff = float(np.max(np.abs(orig_bars[: b + 1] - mut_bars[: b + 1])))
            max_abs_diff = max(max_abs_diff, diff)
            checks_executed += 1

    report.add_check(
        name="future_perturbation_invariance_proof",
        passed=(checks_executed > 0 and max_abs_diff == 0.0),
        message=(
            f"Tested {checks_executed} (token, bar) cutoffs across {tokens_tested} real tokens: "
            f"max |X_orig - X_future_corrupted| = {max_abs_diff:.2e}."
        ),
        metrics={
            "tokens_tested": tokens_tested,
            "cutoffs_tested": checks_executed,
            "max_abs_diff": max_abs_diff,
        },
        critical=True,
    )

    # 4. Price Sanity / Anti-Indexer-Corruption Check (catches decimal or broken-DEX glitches!)
    max_gross_ret = float(decisions["gross_simple_ret"].max()) if decisions.height > 0 else 0.0
    p99_gross_ret = float(decisions["gross_simple_ret"].quantile(0.99)) if decisions.height > 0 else 0.0
    price_sane = max_gross_ret < 500.0
    report.add_check(
        name="price_sanity_no_indexer_glitches",
        passed=price_sane,
        message=(
            f"30m gross simple return bounds: p99={p99_gross_ret:+.4f}, max={max_gross_ret:+.4f} "
            "(hard threshold < 500x to catch indexer decimal corruption)."
        ),
        metrics={
            "p99_gross_simple_ret": round(p99_gross_ret, 5),
            "max_gross_simple_ret": round(max_gross_ret, 5),
        },
        critical=True,
    )

    # 5. Anti-Survivorship Bias Transparency Check (report rug rate & illiquid exits)
    rug_rate = float(decisions["is_rug"].mean())
    live_exit_rate = float(decisions["exit_has_live_swap"].mean())
    med_gross_ret = float(decisions["gross_simple_ret"].median())
    report.add_check(
        name="anti_survivorship_distribution_sanity",
        passed=(decisions.height > 0),
        message=(
            f"Decisions={decisions.height:,} | live_exit_rate={live_exit_rate:.2%} | "
            f"rug_rate={rug_rate:.2%} | median_gross_ret={med_gross_ret:+.4f}."
        ),
        metrics={
            "total_decisions": decisions.height,
            "live_exit_rate": round(live_exit_rate, 5),
            "illiquid_exit_rate": round(1.0 - live_exit_rate, 5),
            "rug_rate": round(rug_rate, 5),
            "median_gross_simple_ret": round(med_gross_ret, 5),
            "mean_gross_log_ret": round(float(decisions["gross_log_ret"].mean()), 5),
        },
        critical=False,
    )

    report.save(Path(cfg.audit.reports_dir))
    report.enforce(strict=cfg.audit.strict_mode)
    return report
