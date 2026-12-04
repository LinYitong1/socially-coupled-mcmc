# Probe assets (distributed with this repository)

The four derived data files that define the semantic space are **included** in
this release. They are needed for Path B — the optional full independent
re-simulation of all 21,750 posterior predictive pairs — and are loaded
read-only through `00_Model_code/00_embedding_cache_io.py`.

| File | Size | Origin / role |
| ---- | ---- | ------------- |
| `probe_summary.json` | 11.9 MB | Aggregated next-token logits derived from `google/gemma-2-2b-it`; source of the 5,000 probe candidates |
| `category_map.json` | 0.5 MB | Category assignment for each of the 5,000 candidates |
| `probe_embeddings_5k.npz` | 6.9 MB | L2-normalised embeddings from `sentence-transformers/all-MiniLM-L6-v2` (5,000 x 384, float32) |
| `probe_embeddings_5k.meta.json` | <1 KB | Fingerprints and build parameters checked before any simulation |

## What uses them

- **Path A (`bash run_all.sh`)** does **not** read this directory. It recomputes
  every reported statistic and figure from the frozen tables in
  `02_simulated_data/` and the shipped PPC results in `04_Posterior_check/`.
- **Path B (`run_model5_posterior_predictive.py`)** needs all four files.
  `verify_cache()` calls `validate_meta()` to check the SHA-256 fingerprints
  of `probe_summary.json` and `category_map.json`, the `(5000, 384)` embedding
  shape and token uniqueness. The precomputed cache is loaded once and shared
  across all draws; no `SentenceTransformer` instance is created, no animal
  names are re-encoded and no language model is downloaded.

The files are read-only inputs. The simulator never alters the embeddings,
token order, category assignments or semantic space. `bash run_all.sh` checks
that this directory exists because `bundle_paths.R` uses it (with
`02_simulated_data/`) to locate the repository root.

## Bit-identical reproduction

Use these original files. Re-encoding with a different model revision,
tokenizer or float precision changes the semantic space and will not reproduce
the published simulations bit-for-bit. `run_model5_posterior_predictive.py
--verify-only` checks the cache, the 150 posterior draws and the new seeds
without running any simulation.

If the cache ever has to be rebuilt (not needed for normal reproduction):

```bash
python3 00_Model_code/00_build_probe_embedding_cache.py \
  --json-file 01_probe_assets/probe_summary.json \
  --category-file 01_probe_assets/category_map.json \
  --device cpu \
  --out 01_probe_assets/probe_embeddings_5k.npz
```

The builder writes `probe_embeddings_5k.meta.json` alongside the `.npz`, with
`probe_fingerprint`, `category_fingerprint`, `model_name = all-MiniLM-L6-v2`,
`max_candidates = 5000`, `embed_batch = 128`, `normalize_embeddings = true`,
`n_tokens = 5000` and `embed_dim = 384`.

## Redistribution

These are derivatives of third-party models (`google/gemma-2-2b-it` and
`sentence-transformers/all-MiniLM-L6-v2`). Their redistribution terms have not
yet been confirmed by the authors — see "Licence and items requiring author
confirmation" in the top-level `README.md`. If the terms do not permit public
redistribution, remove these four files and fall back to the rebuild procedure
above; Path A and every reported result are unaffected.
