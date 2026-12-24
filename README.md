# TraT — Audited Post-Migration Transformer Research Platform

Plateforme de recherche quantitative structurée selon les standards d'ingénierie de laboratoire (type DeepMind) pour étudier si une architecture **Transformer causale** (`PostMigAnomalyTransformer`) est capable de **détecter des anomalies on-chain post-migration** sur Pump.fun v2 et de les **exploiter hors HFT**.

---

## 1. Provenance des données (Garantie stricte)

- Lien symbolique canonique : `data/raw/Pumpfun_v2_dataset -> /Volumes/LaCie/Pumpfun_v2_dataset`
- Le module `src/trat/provenance.py` vérifie à chaque exécution que le lien pointe **exclusivement** vers `Pumpfun_v2_dataset` et bloque toute lecture en dehors de cette racine (`ProvenanceError`).
- Le dataset brut sur LaCie (~338 Go, 721 fichiers Parquet) est accédé **strictement en lecture seule**.

---

## 2. Principes scientifiques & contraintes non négociables

1. **Positionnement 100 % post-migration** :
   - Les données `create` et `trade` (bonding curve) sont filtrées strictement à `block_time <= grad_block_time` et `slot <= grad_slot` pour construire le token statique de contexte `[MIG]`.
   - Aucune prise de position avant la graduation (`swap.dex != "pumpfun"`, `swap.block_time > grad_block_time`, `swap.slot > grad_slot`).
2. **Stratégie strictement non-HFT** :
   - Barres agrégées de **1 minute** (`bar_seconds = 60`), première décision au plus tôt à `t_grad + 5 min`, pas de décision toutes les 5 min.
   - **Pare-feu de latence d'exécution** de 15 secondes après clôture de barre (`execution_delay_seconds = 15`), prix d'entrée calculé par VWAP réel dans la fenêtre `[t_dec + 15s, t_dec + 75s]`.
   - **Horizon de détention de 30 minutes** (`horizon_bars = 30`), **Long-Only** (réalité spot AMM PumpSwap), plafond dur de turnover (`max_trades_per_hour <= 6`).
3. **Zéro biais de survivance** :
   - Les tokens illiquides ou « ruggés » sans swap dans la fenêtre de sortie ne sont jamais supprimés ; ils sont valorisés de façon conservatrice avec décote d'illiquidité et signalés dans les audits.

---

## 3. Architecture : `PostMigAnomalyTransformer`

- **Séquence causale** : `[MIG]` (contexte pré-migration & graduation, 14 features) suivi des barres 1-minute post-migration (20 features invariantes d'échelle par barre).
- **Backbone** : Pre-RMSNorm Transformer causal avec **RoPE** (Rotary Position Embeddings), **SwiGLU**, et masque triangulaire inférieur strict.
- **Module d'anomalie auto-supervisé** : prédit la distribution `(mu, logvar)` de la barre suivante `t` depuis `h_{t-1}` (strictement causal). La surprise prédictive réalisée (NLL gaussienne + résidus standardisés signés) alimente un mécanisme de **gating d'anomalie** vers 3 têtes d'exploitation :
  - Rendement net log attendu (`pred_return`, Huber loss)
  - Probabilité de rendement net positif (`pred_win_logit`, BCE)
  - Probabilité de chute extrême / rug (`pred_rug_logit`, BCE, `MAE <= -50%`)

---

## 4. Système d'audit à 6 portes (`src/trat/audit/`)

Chaque étape génère un rapport JSON + Markdown dans `audits/reports/<experiment>/` et lève `AuditGateError` en cas d'échec critique :

| Porte | Fichier | Contrôles clés |
|---|---|---|
| **Gate 0** | `stage0_raw.py` | Provenance LaCie, dérive de schéma (`tx_index`), détection de shards redondants, intégrité `graduate` |
| **Gate 1** | `stage1_splits.py` | Découpage chronologique par token, **Purge/Embargo** ($\ge 90$–$180$ min), 0 chevauchement mint/pool, scaler fitté **uniquement sur Train** |
| **Gate 2** | `stage2_causality.py` | **Preuve par perturbation du futur** (`max |X_orig - X_corrupted| == 0.0`), pare-feu post-migration & latence, 0 NaN/Inf, taux de rug |
| **Gate 3** | `stage3_model.py` | **Preuve de causalité du masque d'attention**, déterminisme eval, santé des gradients, sur-apprentissage contrôlé sur mini-batch |
| **Gate 4** | `stage4_training.py` | Convergence, benchmark vs baselines (`ridge_linear`, `causal_momentum`), **test placebo par permutation de labels** |
| **Gate 5** | `stage5_backtest.py` | Conformité post-migration / Long-Only / non-HFT, **stress-test coûts (1x / 1.5x / 2x)**, placebo signal aléatoire |

---

## 5. Utilisation : Local MacBook Air M3 → Google Colab (L4 / A100)

### Phase 1 : Développement & validation locale (MacBook Air M3, 16 Go RAM)
```bash
make install
make test
make full-pipeline CONFIG=configs/local_m3_dev.yaml
```

Pour un entraînement local complet sécurisé (ETL en chunks < 2,5 Go RAM, vidage cache MPS, pause thermique de 3 s entre epochs, reprise automatique sur checkpoint) :
```bash
.venv/bin/python scripts/run_full_pipeline.py --config configs/local_m3_full.yaml
```
En cas d'interruption (`Ctrl+C`, fermeture du MacBook), il suffit de relancer la même commande pour reprendre automatiquement à l'epoch exacte (`latest_checkpoint.pt`). Utiliser `--fresh` pour repartir de l'epoch 1.

### Phase 2 : Entraînement grande échelle sur Google Colab (NVIDIA L4 / A100)
1. Construire localement le dataset complet pré-traité en streaming basse mémoire (`data/processed/full_v2`, ~quelques centaines de Mo au lieu des 338 Go bruts) :
   ```bash
   make build-dataset CONFIG=configs/colab_l4.yaml
   ```
2. Copier le dossier compact `data/processed/full_v2` sur Google Drive dans `/MyDrive/TraT_workspace/processed/full_v2`.
3. Ouvrir [`notebooks/colab_train_l4_a100.ipynb`](notebooks/colab_train_l4_a100.ipynb) dans Google Colab (runtime **L4** ou **A100**) : le notebook clone automatiquement `https://github.com/gauthierstrich/TraT.git`, installe `trat`, monte Google Drive pour les checkpoints atomiques (`backup_checkpoint_dir`) et reprend automatiquement en cas de déconnexion Colab.
