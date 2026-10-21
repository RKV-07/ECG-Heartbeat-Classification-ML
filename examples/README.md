# Examples

Runnable commands for the current pass-1 state (stages 01-04 implemented;
05-14 are added one at a time with their implementations). The pipeline reads
`mitdb/` locally; it is gitignored and must be present before running stage 01.

## Full pass-1 pipeline (all records)

```bash
uv run python main.py
```

Runs stages 01, 02, 02b, 03, 04 in order (each cached by its config hash;
`force=True` in `config.yaml` runtime overrides, or `--force` on
`run_pipeline.py`, reruns regardless). Expected summaries on the full set:

```text
s01: 100,733 beats from 48 records (paced excluded: ['102', '104', '107', '217'])
s01: per-split beats DS1=51,021, DS2=49,712
s02: per-kind peaks P=61,156, R=109,017, T=96,410
s03: 92,587 segments; per-class F=780, N=83,730, Q=8, S=2,461, V=5,608
s04: 92,499 beats, 20 features, NaN cells: 0
```

The detector benchmark lands in `outputs/reports/detector_benchmark.md`
(tracked copy under `reports/`).

## Selected stages and records

```bash
uv run python run_pipeline.py --from 02 --to 02b --records 100,101 --n-jobs 4
uv run python run_pipeline.py --from 02b --to 02b        # benchmark only
```

Stage ids are 01, 02, 02b, 03, 04 ... 14.

## Single stages

```bash
uv run python -m pipeline.s01_data_labels
uv run python -m pipeline.s02_denoise_detect
uv run python -m pipeline.s02b_detector_bench
uv run python -m pipeline.s03_segment
uv run python -m pipeline.s04_features
```

## Tests

```bash
uv run pytest -m "not integration" -v
uv run pytest -m integration -v
```
