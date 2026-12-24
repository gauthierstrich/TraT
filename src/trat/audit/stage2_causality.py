"""Audit Gate 2: Future-Perturbation Lookahead Proof, Zero-Saturation Tensors & Alignment Invariants."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from trat.audit.core import AuditReport
from trat.config import ExperimentConfig
from trat.data.features import (
    BAR_FEATURE_NAMES,
    BAR_FEATURE_TYPES,
    STATIC_FEATURE_NAMES,
    compute_causal_bars_from_swaps,
)


def run_stage2_causality_audit(cfg: ExperimentConfig) -> AuditReport:
    """Prove zero lookahead bias, zero tensor saturation, and intact pre-migration sell signals."""
    pdir = Path(cfg.data.processed_dir)
    tokens = pl.read_parquet(pdir / "tokens.parquet")
    decisions = pl.read_parquet(pdir / "decisions.parquet")
    sample_swaps = pl.read_parquet(pdir / "audit_sample_swaps.parquet")
    arrays = np.load(pdir / "tensors.npz")

    report = AuditReport(
        stage="stage2_causal_alignment",
        title="Causal Feature Invariance, Tensor Fidelity & Label Alignment Audit",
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

    # 3. GOLD-STANDARD FUTURE-PERTURBATION INVARIANCE PROOF (with canonical slot/tx_index ordering)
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
        slots_arr = df_s["slot"].to_numpy().astype(np.int64) if "slot" in df_s.columns else None
        txi_arr = df_s["tx_index"].to_numpy().astype(np.int64) if "tx_index" in df_s.columns else None
        prices = df_s["price_sol"].to_numpy().astype(np.float64)
        vols = df_s["sol_vol"].to_numpy().astype(np.float64)
        tok_vols = df_s["token_vol"].to_numpy().astype(np.float64) if "token_vol" in df_s.columns else None
        is_buy = df_s["is_buy"].to_numpy().astype(bool)
        is_ss = (
            df_s["is_same_grad_slot"].to_numpy().astype(bool)
            if "is_same_grad_slot" in df_s.columns
            else np.zeros(rel_sec.size, dtype=bool)
        )
        tr_codes = df_s["trader"].fill_null("unknown").cast(pl.Categorical).to_physical().to_numpy()
        is_arb = df_s["is_arb_bot"].to_numpy().astype(bool)
        init_p = float(tok["grad_init_price"])
        grad_sol = float(tok.get("grad_sol_amount", 85.0))
        grad_mint = float(tok.get("grad_mint_amount", 206_900_000.0))

        orig_bars = compute_causal_bars_from_swaps(
            rel_sec,
            prices,
            vols,
            is_buy,
            tr_codes,
            is_arb,
            grad_init_price=init_p,
            num_bars=cfg.data.max_obs_bars,
            bar_seconds=cfg.data.bar_seconds,
            slots=slots_arr,
            tx_indices=txi_arr,
            token_vols=tok_vols,
            is_same_grad_slot=is_ss,
            grad_sol_amount=grad_sol,
            grad_mint_amount=grad_mint,
        )[0]

        tokens_tested += 1
        eff_rel = np.where(is_ss & (rel_sec <= 0.0), 1e-3, rel_sec)
        for b in test_bars:
            cutoff_sec = float((b + 1) * cfg.data.bar_seconds)
            future_mask = (~is_ss) & (eff_rel > cutoff_sec)
            if not np.any(future_mask):
                continue

            p_mut = prices.copy()
            v_mut = vols.copy()
            tv_mut = tok_vols.copy() if tok_vols is not None else None
            b_mut = is_buy.copy()
            arb_mut = is_arb.copy()
            p_mut[future_mask] *= 1000.0
            v_mut[future_mask] *= 500.0
            if tv_mut is not None:
                tv_mut[future_mask] *= 500.0
            b_mut[future_mask] = ~b_mut[future_mask]
            arb_mut[future_mask] = ~arb_mut[future_mask]

            mut_bars = compute_causal_bars_from_swaps(
                rel_sec,
                p_mut,
                v_mut,
                b_mut,
                tr_codes,
                arb_mut,
                grad_init_price=init_p,
                num_bars=cfg.data.max_obs_bars,
                bar_seconds=cfg.data.bar_seconds,
                slots=slots_arr,
                tx_indices=txi_arr,
                token_vols=tv_mut,
                is_same_grad_slot=is_ss,
                grad_sol_amount=grad_sol,
                grad_mint_amount=grad_mint,
            )[0]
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

    # 4. Tensor Information Fidelity Check (Zero destructive clipping/saturation & intact sell signal)
    b_raw = arrays["bars_raw"]
    b_sc = arrays["bars_scaled"]
    s_raw = arrays["static_raw"]
    act_mask = b_raw[:, :, 0] > 0.5
    cont_sat: dict[str, float] = {}
    if np.any(act_mask):
        for j, (name, ftype) in enumerate(zip(BAR_FEATURE_NAMES, BAR_FEATURE_TYPES)):
            if ftype in ("cont_active", "cont_state"):
                vals = b_sc[act_mask, j]
                # Check extreme saturation (|z| >= 7.99 which previously hit 49% under hard clipping!)
                cont_sat[name] = round(float(np.mean(np.abs(vals) >= 7.99)), 5)
    max_sat = max(cont_sat.values()) if cont_sat else 0.0

    # Verify `pre_creator_sell_ratio` is NOT broken (was identically 0.0 before trade.is_buy fix!)
    cr_idx = STATIC_FEATURE_NAMES.index("pre_creator_sell_ratio")
    cr_nonzero_rate = float(np.mean(s_raw[:, cr_idx] > 0.0))

    report.add_check(
        name="tensor_fidelity_and_zero_saturation",
        passed=(max_sat <= cfg.audit.max_allowed_feature_saturation and cr_nonzero_rate > 0.01),
        message=(
            f"Max active-bar continuous saturation (|z|>=8): {max_sat:.2%} "
            f"(limit <= {cfg.audit.max_allowed_feature_saturation:.1%}); "
            f"pre_creator_sell_ratio nonzero rate={cr_nonzero_rate:.2%}."
        ),
        metrics={
            "max_active_bar_saturation": max_sat,
            "pre_creator_sell_nonzero_rate": round(cr_nonzero_rate, 5),
            "per_feature_saturation": cont_sat,
        },
        critical=True,
    )

    # 5. Price Sanity / Anti-Indexer-Corruption Check
    max_gross_ret = float(decisions["gross_simple_ret"].max()) if decisions.height > 0 else 0.0
    p99_gross_ret = float(decisions["gross_simple_ret"].quantile(0.99)) if decisions.height > 0 else 0.0
    price_sane = max_gross_ret < 500.0
    report.add_check(
        name="price_sanity_no_indexer_glitches",
        passed=price_sane,
        message=(
            f"30m gross simple return bounds: p99={p99_gross_ret:+.4f}, max={max_gross_ret:+.4f} "
            "(hard threshold < 500x)."
        ),
        metrics={
            "p99_gross_simple_ret": round(p99_gross_ret, 5),
            "max_gross_simple_ret": round(max_gross_ret, 5),
        },
        critical=True,
    )

    # 6. Anti-Survivorship & Zero-Selection-Bias Transparency Check
    rug_rate = float(decisions["is_rug"].mean())
    live_entry_rate = (
        float(decisions["entry_has_live_swap"].mean())
        if "entry_has_live_swap" in decisions.columns
        else 1.0
    )
    live_exit_rate = float(decisions["exit_has_live_swap"].mean())
    med_gross_ret = float(decisions["gross_simple_ret"].median())
    report.add_check(
        name="anti_survivorship_distribution_sanity",
        passed=(decisions.height > 0),
        message=(
            f"Decisions={decisions.height:,} | live_entry={live_entry_rate:.2%} | "
            f"live_exit={live_exit_rate:.2%} | rug_rate={rug_rate:.2%} | median_gross_ret={med_gross_ret:+.4f}."
        ),
        metrics={
            "total_decisions": decisions.height,
            "live_entry_rate": round(live_entry_rate, 5),
            "amm_fallback_entry_rate": round(1.0 - live_entry_rate, 5),
            "live_exit_rate": round(live_exit_rate, 5),
            "illiquid_exit_rate": round(1.0 - live_exit_rate, 5),
            "rug_rate": round(rug_rate, 5),
            "median_gross_simple_ret": round(med_gross_ret, 5),
            "mean_gross_simple_ret": round(float(decisions["gross_simple_ret"].mean()), 5),
        },
        critical=False,
    )

    report.save(Path(cfg.audit.reports_dir))
    report.enforce(strict=cfg.audit.strict_mode)
    return report
