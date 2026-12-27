# Author-source provenance and reproduction instructions
- Bibliographic source: Wenlong Ji, Lihua Lei and Tijana Zrnic, Predictions as surrogates: revisiting surrogate outcomes in the age of AI, Biometrika (2026), https://doi.org/10.1093/biomet/asag053.
- Author preprint v2 June 21, 2026, https://arxiv.org/abs/2501.09731v2, Appendix F.2 and Figure 12. Retrieved preprint PDF SHA-256 62662931445da2a8698310ef7d8e75a054809f0e7d9682a1707d60608bcca64e (prior turn file verified; not redistributed).
- Author repo https://github.com/Wenlong2000/RePPI fixed commit 60924986fa23ee53af5500104e5821f16dd3a9e5.
- Original protocol notebook: experiment/polite_score.ipynb SHA-256 410583254b6752915b92431098881281e56b83f1f8ce27e08bf066bc1db59e23 (10–30%, 30 budgets, 50 replicates, 90% nominal intervals; June 2026 article preprint Fig 12 shows 95%, so both reported).
- Original bundled CSV text_data/Polite_data.csv SHA-256 0851175f597e6cae53824fcd6918c60d3b404daa070352b3e75baa9bef7da30f, 5515 raw observations, 5512 after full-row dropna; use fixed GPT model scores provided by authors, never retrain model. Original CSV has text and annotator IDs and repository has no explicit license; **do not redistribute it or authors' code**, obtain from author repo directly. All outputs here are numeric statistical records and audit hashes, not text or annotator IDs.
- Author baseline source hashes: reppi.py 085b702bf8cd4dfa47fe50b0809fd9d7c1cf4865a9e4aac36c2b4a11fb3f8b9c; ppi.py 85dad473a8026821d9c4cfc58fc615916c83a878d069f85e7bf73304cff85f35; baselines.py eee3bc51795f109624d13165630470f4a8e8abd867cb0c8ea9456d97e6b84024. 24 actual source-parity test cases across 3 budgets and two outcome definitions, max endpoint difference 1.11e-12 (all four baselines); RePPI max 2.20e-14 in original execution. 
- Primary experiment environment: Python 3.12.16, numpy 2.3.5, pandas 2.2.3, scipy 1.17.0, sklearn 1.8.0. Source verification additionally statsmodels 0.15.0, numba 0.68.1, llvmlite 0.50.0, xgboost 3.5.0, patsy 1.0.3; source parity executed with NUMBA_DISABLE_JIT=1.
- Commands in directory containing run.py:
```bash
git clone https://github.com/Wenlong2000/RePPI.git official
git -C official checkout 60924986fa23ee53af5500104e5821f16dd3a9e5
sha256sum official/text_data/Polite_data.csv
mkdir -p results
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py
OPENBLAS_NUM_THREADS=1 python analyze.py
python test_loo.py
PYTHONPATH=official NUMBA_DISABLE_JIT=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python test_parity.py
```
Main run uses mathematical vectorized source-equivalent routines, not author package imports. Source-parity execution verifies equivalence to actual author code. Direct comparison applies to original appendix continuous unadjusted OLS contrast on original real data; does not assert superiority on primary clinical/toxicity/wine tasks or on all Biometrika RePPI experiments. Binary adaptation uses original dataset's existing Politeness outcome and affinely scaled GPT score; not the paper's original estimand. No exact continuous confidence interval or uniform coverage claim. 
