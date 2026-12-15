#!/usr/bin/env python3

import math
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import yaml
import mplhep as hep

hep.style.use("CMS")


MODULES = range(1, 13)
LEVELS = ("MOD_LEVEL", "HYBRID_LEVEL")
STAGE_COLORS = {"PreInt": "#165a86", "PostInt": "#cc660b"}
SIDE_STYLES = {"LEFT": ("-", "o"), "RIGHT": ("--", "s")}


def read_values(values, label):
    if not isinstance(values, list) or len(values) != len(MODULES):
        raise ValueError(f"{label} must contain 12 module values")

    result = []
    for module, value in zip(MODULES, values):
        if value is None:
            result.append(float("nan"))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            result.append(value)
        else:
            raise ValueError(f"{label}: expected a number or null at module {module}")

    return result


def read_series(analysis, stage):
    """Index measurements by (level, group, feature, side)."""
    series = {}

    for group, features in analysis.get("MOD_LEVEL", {}).items():
        for feature, values in features.items():
            label = f"{stage}/MOD_LEVEL/{group}/{feature}"
            series["MOD_LEVEL", group, feature, None] = read_values(values, label)

    def visit_hybrids(node, path=()):
        if isinstance(node, dict):
            for key, value in node.items():
                visit_hybrids(value, (*path, key))
            return

        label = f"{stage}/HYBRID_LEVEL/" + "/".join(path)
        sides = [key for key in path if key in SIDE_STYLES]
        if len(path) != 3 or len(sides) != 1:
            raise ValueError(f"{label}: expected a group, a feature, and LEFT or RIGHT")

        side = sides[0]
        group, feature = (key for key in path if key != side)
        series["HYBRID_LEVEL", group, feature, side] = read_values(values=node, label=label)

    visit_hybrids(analysis.get("HYBRID_LEVEL", {}))
    return series


def plot_feature(level, feature, measurements, output_path, dpi=300, ladder_id=None):
    # checking if there is null entries, skip plotting that variable then
    for (stage, side), values in measurements.items():
        missing_modules = [
            module
            for module, value in zip(MODULES, values)
            if math.isnan(value)
        ]
        if missing_modules:
            series_name = f"{stage} {side}" if side else stage
            modules = ", ".join(map(str, missing_modules))
            print(
                f"WARNING: NaN value found in {output_path} "
                f"({series_name}, module positions {modules}). Skipping plot."
            )
            return
    
    fig, left_ax = plt.subplots(figsize=(8.9, 6.5))
    hep.cms.text("Internal", loc=0, ax=left_ax)
    is_hybrid = level == "HYBRID_LEVEL"
    right_ax = left_ax.twinx() if is_hybrid else None
    lines = []

    for side in (("LEFT", "RIGHT") if is_hybrid else (None,)):
        ax = right_ax if side == "RIGHT" else left_ax

        for stage, color in STAGE_COLORS.items():
            values = measurements.get((stage, side))
            if values is None:
                continue

            if is_hybrid:
                linestyle, marker = SIDE_STYLES[side]
                label = f"{stage} {side}"
            else:
                linestyle = "-"
                marker = "o" if stage == "PreInt" else "s"
                label = stage

            line, = ax.plot(
                MODULES,
                values,
                color=color,
                linestyle=linestyle,
                marker=marker,
                linewidth=1.2,
                markersize=4,
                markerfacecolor="none",
                markeredgewidth=1.5,
                label=label,
            )
            lines.append(line)

    left_ax.set(xlabel="Module position", xlim=(0.5, 12.5))
    left_ax.xaxis.label.set_size(14)
    left_ax.set_xticks(list(MODULES))
    left_ax.grid(True, color="gray", linestyle="--", linewidth=0.3, zorder=0)
    left_ax.set_title(ladder_id or feature, fontsize=14, loc="right")

    if is_hybrid:
        left_ax.set_ylabel(f"LEFT · {feature}", fontsize=14)
        right_ax.set_ylabel(f"RIGHT · {feature}", fontsize=14)

        # Keep the two axes on the same scale for direct comparison.
        limits = [ax.get_ylim() for ax in (left_ax, right_ax) if ax.lines]
        lower = min(low for low, _ in limits)
        upper = max(high for _, high in limits)
        left_ax.set_ylim(lower, upper)
        right_ax.set_ylim(lower, upper)
    else:
        left_ax.set_ylabel(feature, fontsize=14)

    #fig.legend(handles=lines, loc="outside upper center", ncol=2, frameon=False)
    left_ax.legend(
        handles=lines,
        loc="best",
        ncol=2 if is_hybrid else 1,
        frameon=True,
        fontsize=12,
        framealpha=1,
        facecolor="white",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def plot_ladder_analysis(combined, output_dir, dpi=300, ladder_id=None):
    if not isinstance(combined, dict):
        raise ValueError("Expected a mapping containing PostInt and/or PreInt reports")
    plots = {level: {} for level in LEVELS}
    for stage in STAGE_COLORS:
        stage_report = combined.get(stage)
        if not stage_report:
            continue
        series = read_series(stage_report["ANALYSIS"], stage)
        for (level, group, feature, side), values in series.items():
            plots[level].setdefault((group, feature), {})[stage, side] = values

    for level in LEVELS:
        for (group, feature), measurements in plots[level].items():
            output_path = output_dir / level / group / f"{feature}.png"
            plot_feature(level, feature, measurements, output_path, dpi=dpi, ladder_id=ladder_id)



def main():
    parser = argparse.ArgumentParser(
        description="Plot pre- and post-integration module and hybrid measurements."
    )
    parser.add_argument("input", type=Path, help="Combined analysis YAML file")
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("LadderPlotsWithAnalysisOutput"),
    )
    parser.add_argument("--dpi", type=int, default=300, help="Plot resolution (default 300)")
    parser.add_argument("--ladder-id", help="Ladder ID for the top-right plot label")
    args = parser.parse_args()
    ladder_id = args.ladder_id or next(
        (parent.name.split("__TB2S_Ladder_", 1)[1] for parent in args.input.resolve().parents
         if "__TB2S_Ladder_" in parent.name and parent.name.startswith("Pos_")),
        None,
    )

    try:
        with args.input.open(encoding="utf-8") as file:
            combined = yaml.safe_load(file)

        plot_ladder_analysis(combined, args.output_dir, dpi=args.dpi, ladder_id=ladder_id)
    except (OSError, yaml.YAMLError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
