# TraT — Audited Post-Migration Transformer Research Platform

Plateforme de recherche quantitative structurée selon les standards d'ingénierie de laboratoire pour étudier si une architecture **Transformer causale** (`PostMigAnomalyTransformer`) pré-entraînée de manière auto-supervisée est capable de **détecter des anomalies on-chain post-migration** sur Pump.fun v2 et de les **exploiter hors HFT**.

---

## 1. Provenance des données (Garantie stricte)

- Lien symbolique canonique : `data/raw/Pumpfun_v2_dataset -> /Volumes/LaCie/Pumpfun_v2_dataset`
- Le module `src/trat/provenance.py` vérifie à chaque exécution que le lien pointe **exclusivement** vers `Pumpfun_v2_dataset` et bloque toute lecture en dehors de cette racine (`ProvenanceError`).
- Le dataset brut sur LaCie (~338 Go, 721 fichiers Parquet) est accédé **strictement en lecture seule**.

---

## 2. Principes scientifiques & contraintes non négociables

1. **Positionnement 100 % post-migration & ordre consensus Solana** :
   - Les données `create` et `trade` (bonding curve, avec normalisation `is_buy.fill_null(False)` corrigeant les ventes `null`) sont filtrées strictement à `(slot, tx_index) <= (grad_slot, grad_tx_index)` pour construire le token statique `[MIG]` (**24 features**).
   - Les swaps PumpSwap canoniques sont filtrés strictement après graduation (`(slot > grad_slot) | (slot == grad_slot & tx_index > grad_tx_index)`), captant ainsi les **snipes Jito same-slot**, triés par ordre consensus `(slot, tx_index)` et filtrés anti-dust (`>= 0.005 SOL`).
2. **Stratégie strictement non-HFT & zéro biais de sélection** :
   - Barres agrégées de **1 minute** (`bar_seconds = 60`, **30 features** + scaling typé `asinh` sans saturation), première décision au plus tôt à `t_grad + 5 min`, pas de décision toutes les 5 min.
   - **Éligibilité 100 % causale** (`<= t_dec`) : aucune décision n'est supprimée en l'absence de swap externe dans le futur `[t_dec + 15s, t_dec + 75s]` (fallback AMM conservateur avec pénalité d'illiquidité).
   - **Horizon de détention de 30 minutes** (`horizon_bars = 30`), **Long-Only**, filtre anti-rug-farm causal (`pool_token_drain_ratio <= 0.80`), plafond dur de turnover (`max_trades_per_hour <= 6`).
3. **Zéro biais de survivance** :
   - Les tokens illiquides ou « ruggés » sans swap dans la fenêtre de sortie ne sont jamais supprimés ; ils sont valorisés de façon conservatrice avec décote d'illiquidité et signalés dans les audits.

---

## 3. Architecture : `PostMigAnomalyTransformer` (2 phases, token-level)

- **Séquence causale (1 passe par token)** : `[MIG]` (**24 features**) suivi des barres 1-minute post-migration (**30 features** incluant snipe same-slot, réserve AMM SOL estimée et ratio de drainage de pool). Le batching par token supprime la redondance 5×–9× et tout biais de sur-pondération des premières barres.
- **Backbone moderne** : Pre-RMSNorm (`F.rms_norm`), **QK-Norm**, **RoPE** mis en cache, **FlashAttention / SDPA** (`F.scaled_dot_product_attention(..., is_causal=True)`), **SwiGLU fusionné**, Stochastic Depth (`DropPath`), `AdamW(fused=True)` avec weight decay sélectif 2D uniquement, **EMA** et `torch.compile` sur CUDA.
- **Phase A — Pré-entraînement auto-supervisé** : entraînement sur **100 % des tokens Train** via BCE d'activité + **NLL Student-t** ($\nu=4$) sur les 20 features stochastiques actives (robuste aux pics de volatilité crypto).
- **Phase B — Fine-tuning orienté risque** : LR différentiel (`backbone_lr_mult`), gating d'anomalie causale vers 4 têtes :
  - Rendement net **simple** attendu (`pred_return`, Huber asymétrique `delta=1.0` préservant le gradient des rugs `-100 %`)
  - Quantiles `(q10, q50, q90)` (`pred_quantiles`, Pinball loss)
  - Probabilité de rendement net positif (`pred_win_logit`, BCE)
  - Probabilité de rug (`pred_rug_logit`, BCE pondérée `pos_weight`)
  - Early stopping strictement sur **`val_supervised_loss`** (jamais pollué par la NLL).

---

## 4. Système d'audit à 6 portes (`src/trat/audit/`)

Chaque étape génère un rapport JSON + Markdown dans `audits/reports/<experiment>/` et lève `AuditGateError` en cas d'échec critique :

| Porte | Fichier | Contrôles clés |
|---|---|---|
| **Gate 0** | `stage0_raw.py` | Provenance LaCie, dérive de schéma (`tx_index`), détection de shards redondants, intégrité `graduate` |
| **Gate 1** | `stage1_splits.py` | Découpage chronologique par token, **Purge/Embargo** ($\ge 90$–$180$ min), 0 chevauchement mint/pool, scaler fitté **uniquement sur Train** |
| **Gate 2** | `stage2_causality.py` | **Preuve par perturbation du futur** (`max_abs_diff == 0.0`), **zéro saturation des tenseurs** (`<= 5%`), signal `pre_creator_sell_ratio` actif, pare-feu latence |
| **Gate 3** | `stage3_model.py` | **Preuve de causalité future ET intra-séquence (`bar[d]` → `next_bar_mu[d] == 0.0`)**, déterminisme eval, santé des gradients, sur-apprentissage contrôlé |
| **Gate 4** | `stage4_training.py` | Convergence Phase A + B, benchmark vs 3 baselines (`ridge_linear`, `hist_gbdt`, `causal_momentum`), IC pooled + token-level + first-bar, placebo permutation |
| **Gate 5** | `stage5_backtest.py` | Conformité post-migration / Long-Only / non-HFT, impact réserve AMM, **stress-test coûts (1x / 1.5x / 2x)**, placebo signal aléatoire durci |

---

## 5. Utilisation : Local MacBook Air M3 → Google Colab (L4 / A100)

### Phase 1 : Développement & validation locale (MacBook Air M3, 16 Go RAM)
```bash
make install
make test
make full-pipeline CONFIG=configs/local_m3_dev.yaml
```

Pour un entraînement local complet sécurisé (ETL chunké < 2,5 Go RAM, batching token-level MPS-résident >10× plus rapide, reprise automatique sur checkpoint) :
```bash
.venv/bin/python scripts/run_full_pipeline.py --config configs/local_m3_full.yaml
```

### Phase 2 : Entraînement grande échelle sur Google Colab (NVIDIA L4 / A100)
1. Construire localement le dataset complet pré-traité en streaming basse mémoire (`data/processed/full_v2`) :
   ```bash
   make build-dataset CONFIG=configs/colab_l4.yaml
   ```
2. Copier le dossier compact `data/processed/full_v2` sur Google Drive dans `/MyDrive/TraT_workspace/processed/full_v2`.
3. Ouvrir [`notebooks/colab_train_l4_a100.ipynb`](notebooks/colab_train_l4_a100.ipynb) dans Google Colab (runtime **L4** ou **A100**) : `BF16` + FlashAttention/SDPA + `torch.compile` + `AdamW(fused=True)` + tenseurs GPU-résidents + sauvegarde atomique Drive.
