#!/usr/bin/env python3
"""Plot ladder grades before and after integration."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mplhep as hep
import yaml

hep.style.use("CMS")

MODULES = range(1, 13)
GRADES = ("A", "B", "C", "D", "F", "M", "T")
GRADE_INDEX = {grade: index for index, grade in enumerate(GRADES)}
STAGE_COLORS = {"PreInt": "#165a86", "PostInt": "#cc660b"}


def group_features(grades):
    return {
        group: features if isinstance(features, dict) else {group: features}
        for group, features in grades.items()
    }


def grade_positions(values, stage, group, feature):
    label = f"{stage}/{group}/{feature}"
    if not isinstance(values, list) or len(values) != len(MODULES):
        raise ValueError(f"{label} must contain 12 module grades")
    try:
        return [GRADE_INDEX[grade] for grade in values]
    except (KeyError, TypeError) as error:
        raise ValueError(f"{label} contains an unknown grade: {error.args[0]!r}") from error


def plot_feature(pre, post, group, feature, output_dir, dpi=300, ladder_id=None):
    pre_y = grade_positions(pre, "PreInt", group, feature) if pre is not None else None
    post_y = grade_positions(post, "PostInt", group, feature)

    fig, ax = plt.subplots(figsize=(8.9, 6.5))
    hep.cms.text("Internal", loc=0, ax=ax)

    # Offset the markers so both remain visible when the grades agree.
    for stage, values, offset, marker, linestyle in (
        ("PreInt", pre_y, -0.12, "o", "-"),
        ("PostInt", post_y, 0.12 if pre_y is not None else 0, "s", "--"),
    ):
        if values is None:
            continue
        ax.plot(
            [module + offset for module in MODULES],
            values,
            color=STAGE_COLORS[stage],
            marker=marker,
            markersize=4,
            markerfacecolor="none",
            markeredgewidth=1.5,
            linestyle=linestyle,
            linewidth=1.2,
            label=stage,
        )

    ax.set_xlim(0.5, 12.5)
    ax.set_ylim(-0.5, len(GRADES) - 0.5)
    ax.set_xlabel("Module position", fontsize=14)
    ax.set_ylabel("Grade", fontsize=14)
    ax.set_title(ladder_id or feature, fontsize=14, loc="right")
    ax.set_xticks(list(MODULES))
    ax.set_yticks(range(len(GRADES)), GRADES)
    ax.set_axisbelow(True)
    ax.grid(True, color="gray", linestyle="--", linewidth=0.3, zorder=0)
    ax.legend(
        loc="best", ncol=2, frameon=True,
        fontsize=12, framealpha=1, facecolor="white",
    )

    group_dir = output_dir / group
    group_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(group_dir / f"{feature}.png", dpi=dpi)
    plt.close(fig)


def plot_module_grades(pre_groups, post_groups, output_dir, dpi=300, ladder_id=None):
    """Overlay all feature grades for each module in OG order."""
    labels = []
    group_boundaries = []
    stage_values = {stage: [] for stage in STAGE_COLORS}
    for group, features in post_groups.items():
        if labels and features:
            group_boundaries.append(len(labels) - 0.5)
        for feature in features:
            labels.append(feature if feature == group else f"{group}/{feature}")
            for stage, groups in (("PreInt", pre_groups), ("PostInt", post_groups)):
                if not groups:
                    continue
                stage_values[stage].append(
                    grade_positions(groups[group][feature], stage, group, feature)
                )
    if not labels:
        return

    module_dir = output_dir / "Modules"
    module_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(
        12, 1, sharex=True, figsize=(max(16, 0.3 * len(labels)), 30),
        layout="constrained",
    )
    hep.cms.text("Internal", loc=0, ax=axes[0])
    if ladder_id:
        axes[0].set_title(ladder_id, fontsize=14, loc="right")
    x = range(len(labels))
    for module, ax in zip(MODULES, axes):
        for stage, width in (("PreInt", 0.8), ("PostInt", 0.5)):
            if not stage_values[stage]:
                continue
            # Use a baseline below A so even an A grade has a visible bar.
            heights = [values[module - 1] + 0.5 for values in stage_values[stage]]
            ax.bar(
                x, heights, bottom=-0.5, width=width,
                color=STAGE_COLORS[stage], edgecolor=STAGE_COLORS[stage],
                alpha=0.45, linewidth=1.2, label=stage,
            )
        ax.set_ylim(-0.5, len(GRADES) - 0.5)
        ax.set_xlim(-0.6, len(labels) - 0.4)
        ax.set_yticks(range(len(GRADES)), GRADES)
        ax.tick_params(axis="y", labelsize=10)
        ax.set_ylabel(f"OG {module - 1}\nGrade", fontsize=12)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="gray", linestyle="--", linewidth=0.3)
        for boundary in group_boundaries:
            ax.axvline(boundary, color="gray", linestyle="--", linewidth=1.0)

    axes[-1].set_xticks(list(x), labels, rotation=90, fontsize=10)
    axes[-1].set_xlabel("Grade feature", fontsize=14)
    axes[0].legend(loc="upper right", ncol=2, fontsize=12,
                   framealpha=1, facecolor="white")
    # Measure the rotated labels after layout to extend separators to their bottom edge.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bottom_ax = axes[-1]
    label_bottom = min(
        label.get_window_extent(renderer).y0
        for label in bottom_ax.get_xticklabels()
    )
    label_bottom_axes = bottom_ax.transAxes.inverted().transform((0, label_bottom))[1]
    for boundary in group_boundaries:
        extension, = bottom_ax.plot(
            [boundary, boundary], [label_bottom_axes, 0],
            transform=bottom_ax.get_xaxis_transform(),
            color="gray", linestyle="--", linewidth=1.0, clip_on=False,
        )
        extension.set_in_layout(False)
    fig.savefig(module_dir / "AllModules.png", dpi=dpi)
    plt.close(fig)


def plot_ladder_grades(combined, output_dir, dpi=300, ladder_id=None):
    """Plot grades from an in-memory combined ladder report."""
    if not isinstance(combined, dict):
        raise ValueError("Expected a mapping containing PreInt and PostInt reports")
    pre_groups = group_features((combined.get("PreInt") or {}).get("GRADE", {}))
    post_groups = group_features(combined["PostInt"]["GRADE"])

    if pre_groups and pre_groups.keys() != post_groups.keys():
        raise ValueError("PreInt and PostInt must contain the same groups")
    for group, post_features in post_groups.items():
        pre_features = pre_groups.get(group, {})
        if pre_groups and pre_features.keys() != post_features.keys():
            raise ValueError(f"PreInt and PostInt have different features in {group}")
        for feature, post in post_features.items():
            plot_feature(
                pre_features.get(feature), post, group, feature,
                output_dir, dpi=dpi, ladder_id=ladder_id,
            )
    plot_module_grades(pre_groups, post_groups, output_dir, dpi=dpi, ladder_id=ladder_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Combined grades YAML file")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("LadderPlotsWithGrades"))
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
        plot_ladder_grades(combined, args.output_dir, dpi=args.dpi, ladder_id=ladder_id)
    except (OSError, yaml.YAMLError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
