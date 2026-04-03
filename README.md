# oMLX Benchmarks on MacBook M5 128GB

Benchmark charts and raw benchmark data for comparing `Gemma 4` and `Qwen 3.5` model variants running locally with [oMLX](https://github.com/jundot/omlx) on a MacBook M5 with 128GB unified memory.

## Contents

- `data/omlx_m5_128gb_benchmarks.json`: source benchmark dataset
- `scripts/generate_charts.py`: Matplotlib chart generator
- `charts/`: rendered PNG and SVG comparison charts
- `reports/`: CSV exports and markdown summaries

## Comparison Groups

- `Small MoE`: `Gemma 4 26B A4B IT 4-bit` vs `Qwen 3.5 35B A3B 4-bit`
- `Dense + Medium MoE`: `Qwen 3.5 27B 4-bit`, `Gemma 4 31B IT 4-bit`, and `Qwen 3.5 122B A10B 4-bit`

## Generate Charts

```bash
python3 scripts/generate_charts.py
```

This regenerates the PNG/SVG charts and the CSV/markdown reports from the benchmark JSON.

## Notes

- Charts are generated with `Matplotlib` and `pandas`.
- The benchmark numbers in this repo are based on local runs and may be updated as newer runs are collected.
