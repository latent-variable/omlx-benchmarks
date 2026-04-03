#!/usr/bin/env python3

from __future__ import annotations

import json
from pathlib import Path
from textwrap import fill

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "omlx_m5_128gb_benchmarks.json"
CHARTS_DIR = ROOT / "charts"
REPORTS_DIR = ROOT / "reports"

PALETTE = {
    # Qwen palette inferred from official qwen.ai CSS, centered on the primary purple family.
    "qwen3.5-27b-4bit": "#8583F6",
    "qwen3.5-35b-a3b-4bit": "#615CED",
    "qwen3.5-122b-a10b-4bit": "#503BC7",
    # Gemma palette uses stronger Google-family green/blue hues for clearer contrast versus Qwen purple.
    "gemma-4-26b-a4b-it-4bit": "#0F9D58",
    "gemma-4-31b-it-4bit": "#188038",
}

MARKERS = {
    "gemma-4-26b-a4b-it-4bit": "o",
    "qwen3.5-35b-a3b-4bit": "^",
    "qwen3.5-27b-4bit": "s",
    "gemma-4-31b-it-4bit": "D",
    "qwen3.5-122b-a10b-4bit": "P",
}


def load_dataset() -> dict:
    return json.loads(DATA_PATH.read_text())


def model_map(dataset: dict) -> dict[str, dict]:
    return {model["id"]: model for model in dataset["models"]}


def flatten_models(models: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    single_records: list[dict] = []
    batch_records: list[dict] = []

    for model_rank, model in enumerate(models):
        model_id = model["id"]
        model_label = model["label"]
        legend_label = model.get("legend_label", model_label.replace(" 4-bit", ""))

        for row in model["single_request"]:
            single_records.append(
                {
                    "model_id": model_id,
                    "model_label": model_label,
                    "legend_label": legend_label,
                    "model_rank": model_rank,
                    **row,
                }
            )

        batch_meta = model["continuous_batching"]
        for row in batch_meta["results"]:
            batch_records.append(
                {
                    "model_id": model_id,
                    "model_label": model_label,
                    "legend_label": legend_label,
                    "model_rank": model_rank,
                    "test": batch_meta["test"],
                    "prompt_tokens": batch_meta["prompt_tokens"],
                    "generation_tokens": batch_meta["generation_tokens"],
                    **row,
                }
            )

    single_df = pd.DataFrame(single_records).sort_values(["prompt_tokens", "model_rank"])
    batch_df = pd.DataFrame(batch_records).sort_values(["batch_size", "model_rank"])
    single_df["ttft_s"] = single_df["ttft_ms"] / 1000.0
    batch_df["ttft_s"] = batch_df["ttft_ms"] / 1000.0
    return single_df, batch_df


def group_stems(group: dict, kind: str) -> list[str]:
    stems = [f"{group['id']}_{kind}"]
    if group.get("write_default_aliases"):
        stems.append(kind)
    return stems


def format_prompt_label(tokens: int) -> str:
    if tokens >= 1024:
        return f"{int(tokens / 1024)}K"
    return str(tokens)


def style_axes(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.28, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_alpha(0.35)
    ax.spines["bottom"].set_alpha(0.35)


def plot_lines(
    ax: plt.Axes,
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    xlabel: str,
    ylabel: str,
    use_log2_x: bool = False,
) -> None:
    for model_id, group in df.groupby("model_id", sort=False):
        label = group["legend_label"].iloc[0]
        ax.plot(
            group[x_col],
            group[y_col],
            label=label,
            color=PALETTE[model_id],
            marker=MARKERS[model_id],
            linewidth=2.4,
            markersize=6,
        )

    if use_log2_x:
        xticks = sorted(df[x_col].unique())
        ax.set_xscale("log", base=2)
        ax.set_xticks(xticks)
        ax.set_xticklabels([format_prompt_label(value) for value in xticks])

    style_axes(ax, title=title, xlabel=xlabel, ylabel=ylabel)


def apply_header_layout(
    fig: plt.Figure,
    title: str,
    subtitle: str,
    handles: list,
    labels: list[str],
) -> None:
    fig.suptitle(
        title,
        x=0.05,
        y=0.985,
        ha="left",
        fontsize=19,
        fontweight="bold",
    )
    fig.text(
        0.05,
        0.952,
        fill(subtitle, width=120),
        fontsize=10.5,
        color="#334155",
        va="top",
    )
    fig.legend(
        handles,
        labels,
        ncol=min(3, len(labels)),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        frameon=False,
        fontsize=10.5,
        columnspacing=1.6,
        handlelength=2.0,
    )


def render_single_request_dashboard(system: dict, group: dict, single_df: pd.DataFrame) -> plt.Figure:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.patch.set_facecolor("#F6F4EF")

    metrics = [
        ("pp_tps", "Prompt Processing Rate", "Prompt length", "pp TPS (tok/s)"),
        ("tg_tps", "Generation Throughput", "Prompt length", "tg TPS (tok/s)"),
        ("ttft_s", "Time To First Token", "Prompt length", "TTFT (s)"),
        ("peak_mem_gb", "Peak Memory", "Prompt length", "Peak Mem (GB)"),
    ]

    for ax, (metric, title, xlabel, ylabel) in zip(axes.flat, metrics):
        plot_lines(
            ax=ax,
            df=single_df,
            x_col="prompt_tokens",
            y_col=metric,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            use_log2_x=True,
        )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    apply_header_layout(
        fig=fig,
        title=f'{system["runner"]} {group["label"]} Single-Request Comparison on {system["hardware"]}',
        subtitle=f'{group["description"]} Benchmark sweep: pp1024 to pp65536 with tg128.',
        handles=handles,
        labels=labels,
    )
    fig.tight_layout(rect=(0.02, 0.03, 0.98, 0.84))
    return fig


def render_continuous_batching_dashboard(system: dict, group: dict, batch_df: pd.DataFrame) -> plt.Figure:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.patch.set_facecolor("#F6F4EF")

    metrics = [
        ("pp_tps", "Aggregate Prompt Rate", "Concurrent requests", "pp TPS (tok/s)"),
        ("tg_tps", "Generation Throughput", "Concurrent requests", "tg TPS (tok/s)"),
        ("speedup", "Batching Speedup", "Concurrent requests", "Speedup (x)"),
        ("ttft_s", "Time To First Token", "Concurrent requests", "TTFT (s)"),
    ]

    for ax, (metric, title, xlabel, ylabel) in zip(axes.flat, metrics):
        plot_lines(
            ax=ax,
            df=batch_df,
            x_col="batch_size",
            y_col=metric,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
        )
        ax.set_xticks(sorted(batch_df["batch_size"].unique()))

    handles, labels = axes[0, 0].get_legend_handles_labels()
    apply_header_layout(
        fig=fig,
        title=f'{system["runner"]} {group["label"]} Continuous-Batching Comparison on {system["hardware"]}',
        subtitle=f'{group["description"]} Continuous batching benchmark: pp1024 / tg128 at 1x, 2x, 4x, and 8x concurrency.',
        handles=handles,
        labels=labels,
    )
    fig.tight_layout(rect=(0.02, 0.03, 0.98, 0.84))
    return fig


def save_figure_variants(fig: plt.Figure, stems: list[str]) -> list[Path]:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for stem in stems:
        png_path = CHARTS_DIR / f"{stem}.png"
        svg_path = CHARTS_DIR / f"{stem}.svg"
        fig.savefig(png_path, dpi=220, bbox_inches="tight", facecolor=fig.get_facecolor())
        fig.savefig(svg_path, bbox_inches="tight", facecolor=fig.get_facecolor())
        outputs.extend([png_path, svg_path])
    plt.close(fig)
    return outputs


def winner_counts(df: pd.DataFrame, group_col: str, metric: str, lower_is_better: bool) -> pd.Series:
    if lower_is_better:
        idx = df.groupby(group_col)[metric].idxmin()
    else:
        idx = df.groupby(group_col)[metric].idxmax()
    return (
        df.loc[idx, "model_label"]
        .value_counts()
        .reindex(df["model_label"].drop_duplicates(), fill_value=0)
        .sort_values(ascending=False)
    )


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    rounded = df.copy()
    for column in rounded.columns:
        if pd.api.types.is_float_dtype(rounded[column]):
            rounded[column] = rounded[column].map(lambda value: f"{value:.1f}")

    headers = [str(column) for column in rounded.columns]
    separator = ["---"] * len(headers)
    rows = ["| " + " | ".join(headers) + " |", "| " + " | ".join(separator) + " |"]

    for row in rounded.itertuples(index=False):
        rows.append("| " + " | ".join(str(value) for value in row) + " |")

    return "\n".join(rows)


def series_to_markdown(named_series_map: dict[str, pd.Series]) -> str:
    rows: list[dict[str, object]] = []
    for metric, series in named_series_map.items():
        for model, wins in series.items():
            rows.append({"Metric": metric, "Model": model, "Wins": int(wins)})
    return dataframe_to_markdown(pd.DataFrame(rows))


def summary_headline(single_df: pd.DataFrame, batch_df: pd.DataFrame) -> list[str]:
    avg_speed = single_df.groupby("model_label")["tg_tps"].mean()
    avg_mem = single_df.groupby("model_label")["peak_mem_gb"].mean()
    speed_wins = winner_counts(single_df, "prompt_tokens", "tg_tps", lower_is_better=False)
    batch_speed_wins = winner_counts(batch_df, "batch_size", "tg_tps", lower_is_better=False)

    speed_leader = avg_speed.idxmax()
    memory_leader = avg_mem.idxmin()
    memory_heaviest = avg_mem.idxmax()

    long_context = single_df[single_df["prompt_tokens"] == single_df["prompt_tokens"].max()].sort_values(
        "tg_tps",
        ascending=False,
    )
    max_batch = int(batch_df["batch_size"].max())
    batch_peak = batch_df[batch_df["batch_size"] == max_batch].sort_values("tg_tps", ascending=False).iloc[0]

    bullets = [
        f"- {speed_leader} is the overall speed leader. It wins {int(speed_wins.loc[speed_leader])}/{single_df['prompt_tokens'].nunique()} prompt sizes in single-request generation TPS and {int(batch_speed_wins.loc[speed_leader])}/{batch_df['batch_size'].nunique()} batch sizes in continuous-batching generation TPS.",
        f"- {memory_leader} is the memory-efficiency leader, averaging {avg_mem.loc[memory_leader]:.1f} GB peak memory versus {avg_mem.loc[memory_heaviest]:.1f} GB for {memory_heaviest}.",
    ]

    if len(long_context) > 1:
        runner_up = long_context.iloc[1]
        bullets.append(
            f"- At {format_prompt_label(int(long_context.iloc[0]['prompt_tokens']))} prompt length, {long_context.iloc[0]['model_label']} leads generation throughput at {long_context.iloc[0]['tg_tps']:.1f} tok/s; next is {runner_up['model_label']} at {runner_up['tg_tps']:.1f} tok/s."
        )
    else:
        bullets.append(
            f"- At {format_prompt_label(int(long_context.iloc[0]['prompt_tokens']))} prompt length, {long_context.iloc[0]['model_label']} reaches {long_context.iloc[0]['tg_tps']:.1f} tok/s generation throughput."
        )

    bullets.append(
        f"- At {max_batch}x continuous batching, {batch_peak['model_label']} reaches {batch_peak['tg_tps']:.1f} tok/s with {batch_peak['speedup']:.2f}x speedup and {batch_peak['e2e_s']:.1f}s end-to-end latency."
    )
    return bullets


def render_summary(group: dict, single_df: pd.DataFrame, batch_df: pd.DataFrame) -> str:
    single_wins = {
        "TTFT": winner_counts(single_df, "prompt_tokens", "ttft_ms", lower_is_better=True),
        "Generation TPS": winner_counts(single_df, "prompt_tokens", "tg_tps", lower_is_better=False),
        "Overall Throughput": winner_counts(single_df, "prompt_tokens", "throughput", lower_is_better=False),
        "Peak Memory": winner_counts(single_df, "prompt_tokens", "peak_mem_gb", lower_is_better=True),
    }
    batch_wins = {
        "Generation TPS": winner_counts(batch_df, "batch_size", "tg_tps", lower_is_better=False),
        "Batching Speedup (>1x only)": winner_counts(
            batch_df[batch_df["batch_size"] > 1],
            "batch_size",
            "speedup",
            lower_is_better=False,
        ),
    }

    avg_table = (
        single_df.groupby("model_label")[["ttft_ms", "tg_tps", "throughput", "peak_mem_gb"]]
        .mean()
        .round(1)
        .rename(
            columns={
                "ttft_ms": "Avg TTFT (ms)",
                "tg_tps": "Avg tg TPS",
                "throughput": "Avg Throughput",
                "peak_mem_gb": "Avg Peak Mem (GB)",
            }
        )
    )

    batch_peaks = (
        batch_df.groupby("model_label")[["tg_tps", "speedup", "ttft_ms"]]
        .max()
        .round(1)
        .rename(
            columns={
                "tg_tps": "Best Batch tg TPS",
                "speedup": "Best Speedup",
                "ttft_ms": "Worst Batch TTFT (ms)",
            }
        )
    )

    prompt_1k = single_df[single_df["prompt_tokens"] == 1024].copy()
    prompt_64k = single_df[single_df["prompt_tokens"] == 65536].copy()
    batch_8x = batch_df[batch_df["batch_size"] == 8].copy()

    single_chart = f"charts/{group_stems(group, 'single_request_comparison')[0]}.png"
    batch_chart = f"charts/{group_stems(group, 'continuous_batching_comparison')[0]}.png"

    lines = [
        f"# {group['label']} Comparison on MLX MacBook M5 128GB",
        "",
        "## Headline",
        *summary_headline(single_df, batch_df),
        "",
        "## Single-Request Leader Counts",
        series_to_markdown(single_wins),
        "",
        "## Continuous-Batching Leader Counts",
        series_to_markdown(batch_wins),
        "",
        "## Average Single-Request Metrics",
        dataframe_to_markdown(avg_table.reset_index()),
        "",
        "## 1K Prompt Snapshot",
        dataframe_to_markdown(
            prompt_1k[
                ["model_label", "ttft_ms", "tg_tps", "throughput", "peak_mem_gb"]
            ].rename(
                columns={
                    "model_label": "Model",
                    "ttft_ms": "TTFT (ms)",
                    "tg_tps": "tg TPS",
                    "throughput": "Throughput",
                    "peak_mem_gb": "Peak Mem (GB)",
                }
            )
        ),
        "",
        "## 64K Prompt Snapshot",
        dataframe_to_markdown(
            prompt_64k[
                ["model_label", "ttft_ms", "tg_tps", "throughput", "peak_mem_gb"]
            ].rename(
                columns={
                    "model_label": "Model",
                    "ttft_ms": "TTFT (ms)",
                    "tg_tps": "tg TPS",
                    "throughput": "Throughput",
                    "peak_mem_gb": "Peak Mem (GB)",
                }
            )
        ),
        "",
        "## 8x Continuous-Batching Snapshot",
        dataframe_to_markdown(
            batch_8x[
                ["model_label", "tg_tps", "speedup", "ttft_ms", "e2e_s"]
            ].rename(
                columns={
                    "model_label": "Model",
                    "tg_tps": "tg TPS",
                    "speedup": "Speedup",
                    "ttft_ms": "TTFT (ms)",
                    "e2e_s": "E2E (s)",
                }
            )
        ),
        "",
        "## Peak Continuous-Batching Metrics",
        dataframe_to_markdown(batch_peaks.reset_index()),
        "",
        "Charts:",
        f"- `{single_chart}`",
        f"- `{batch_chart}`",
    ]
    return "\n".join(lines) + "\n"


def write_text_variants(directory: Path, stems: list[str], suffix: str, content: str) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for stem in stems:
        path = directory / f"{stem}{suffix}"
        path.write_text(content)
        outputs.append(path)
    return outputs


def write_csv_variants(directory: Path, stems: list[str], frame: pd.DataFrame) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for stem in stems:
        path = directory / f"{stem}.csv"
        frame.to_csv(path, index=False)
        outputs.append(path)
    return outputs


def render_group(system: dict, group: dict, models: list[dict]) -> list[Path]:
    single_df, batch_df = flatten_models(models)
    outputs: list[Path] = []

    single_fig = render_single_request_dashboard(system, group, single_df)
    outputs.extend(save_figure_variants(single_fig, group_stems(group, "single_request_comparison")))

    batch_fig = render_continuous_batching_dashboard(system, group, batch_df)
    outputs.extend(save_figure_variants(batch_fig, group_stems(group, "continuous_batching_comparison")))

    outputs.extend(
        write_csv_variants(
            REPORTS_DIR,
            group_stems(group, "single_request_metrics"),
            single_df.drop(columns=["model_rank"]),
        )
    )
    outputs.extend(
        write_csv_variants(
            REPORTS_DIR,
            group_stems(group, "continuous_batching_metrics"),
            batch_df.drop(columns=["model_rank"]),
        )
    )
    outputs.extend(
        write_text_variants(
            REPORTS_DIR,
            group_stems(group, "model_comparison_summary"),
            ".md",
            render_summary(group, single_df, batch_df),
        )
    )
    return outputs


def main() -> None:
    dataset = load_dataset()
    model_index = model_map(dataset)
    outputs: list[Path] = []

    for group in dataset["comparison_groups"]:
        selected_models = [model_index[model_id] for model_id in group["model_ids"]]
        outputs.extend(render_group(dataset["system"], group, selected_models))

    print("Generated charts and reports:")
    for path in sorted({str(path) for path in outputs}):
        print(f"- {path}")


if __name__ == "__main__":
    main()
