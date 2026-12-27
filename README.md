# Binary audit variance certificates
Reproducibility code for count-constrained variance protection and allocation-preserving local averaging for prediction-assisted binary finite-population inference.

- Round 3: 11 public sources; 660 locked configurations; exact conditional variance certificates and exploratory compatible-fiber averaging.
- Round 4: independent confirmation on new data sources; conditional exact count confidence intervals; original FOREST fixed-pool mean protocol comparison using the published PPI++ data and scalar official algorithm.
- No third-party raw data or private manuscript materials are redistributed. Source manifests give original public URLs and SHA-256 digests. Audit IDs are integer indices of deterministically retained public records.
- Set up Python 3.12 and dependencies in round3/requirements.txt. From round4 run python fetch_pinned.py. Run python test_exact_joint.py. Run confirm4.py --part i --parts 4 for i=0,...,3. Original protocol requires the authors' FOREST .npz from the public ppi_py dataset loader; see round4/ORIGINAL_PROTOCOL.md and fetch_original.py.
- The original protocol uses the fixed-pool mean, different from the main group contrast. AOAS PPI++ is a relevant published 2026 comparator, not verified CAS Zone 1. No claim of universal superiority.
- Point estimation, conditional variance protection and exact confidence intervals are distinct. Supplementary local averaging integrates both audit stages.

## Frozen confirmation and original-protocol results
Round 4: 11 independent sources and 660 eligible configurations; compatible-fiber averaging yields nonzero observed variance-reduction terms in 654/660 cases, matched MSE reductions 9.30% and 9.49%, Holm p=0.03223 and 0.00586. Exact 95% count-region intervals cover 660/660; primary Fisher intervals are 15.47% and 13.97% narrower than Bonferroni. Predictive e intervals are secondary, 23.42% and 24.90% narrower. Both are wider than the approximate Welch interval, whose empirical coverage is below nominal.

Original FOREST: 1000 fresh matched random splits (10 budgets × 100 trials), 1596 records, same fixed predictions. The LOO compatible adaptation is design-unbiased and has nearly tied MSE with PPI++ (0.036% improvement, paired p=0.345; no evidence of superiority). Exact CP widths are 1.39% and 2.14% shorter at 90%/95% nominal levels; observed coverage 91.0%/95.9%. Fisher widths are larger. AOAS publication is verified; CAS-Q1 qualification is not established.

Compressed CSV records retain per-configuration results. Run python restore_records.py from the repository root to recover standard CSV filenames before running the summary scripts. Original study can be replayed from round4 using python fetch_original.py, then python original_protocol.py --part i --parts 5 for i=0,...,4; summarize4.py combines all shards.

## Round 5 recovered and re-executed
- RePPI original 2026 Biometrika appendix: 1,500 matched samples, 3.62% MSE improvement against RePPI-linear, 11.67% against PPI++. Continuous intervals approximate. Secondary binary endpoint identified separately.
- Directional weighted count inversion: 550 fresh audit configurations from 11 earlier source families, 150 matched Politeness binary audits; 9.90% shorter width versus Fisher at 20% budget (Holm p=.000977).
- Real preference auditing: HANNA and OpenMEVA, 8,000 audit configurations; primary exact target-profile width reductions 4.01% and 3.38% against direct SRS. Separate fine-grid and restriction analyses are identified. Profile restriction was not better on both text frames.
- Galaxy fixed 1,200-record subframe from author-distributed 16,743 pairs: count-restricted exact interval gives 16.7–25.0% tested label savings against direct exact SRS. Not the original full published galaxy experiment.
- Round5 scripts, pinned-source descriptions, reconstructed recovery hashes and aggregate results are public. Full per-audit results are retained in the author-review reproducibility package (not included in this repository update); run each experiment to regenerate them. Workspace restart required source-equivalent reconstruction and rerunning all reported experiments, not preservation of original byte-identical source freeze. Do not confuse reconstructed hashes with the original freeze. No raw author datasets or text are redistributed.
