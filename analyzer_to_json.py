#!/usr/bin/env python3
"""Export per-feature PreInt/PostInt analysis comparisons from LadderCombined.yaml."""

import argparse
import json
import math
from pathlib import Path

import yaml

from combine_potato_yamls import read_module_ids


def analysis_fields(node, path=()):
    if not isinstance(node, dict):
        if not isinstance(node, list) or len(node) != 12:
            raise ValueError(f"{'/'.join(path)} must contain 12 module values")
        return {path: node}
    fields = {}
    for key, value in node.items():
        fields.update(analysis_fields(value, (*path, str(key))))
    return fields


def compare_values(pre, post):
    if pre is None or post is None:
        return "UNKNOWN", None
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           for value in (pre, post)):
        raise ValueError("Analysis values must be numeric or null")
    if not math.isfinite(pre) or not math.isfinite(post):
        return "UNKNOWN", None
    if pre == 0:
        return ("OK", 0.0) if post == 0 else ("FAIL", None)
    difference = abs(post - pre) / abs(pre)
    return ("OK" if difference < 0.1 else "FAIL"), difference * 100


def feature_plot(path, plots_dir):
    """Match the module and hybrid plots produced by plot_ladder_analysis.py."""
    if plots_dir is None:
        return ""
    if len(path) == 3 and path[0] == "MOD_LEVEL":
        level, group, feature = path
    elif len(path) == 4 and path[0] == "HYBRID_LEVEL":
        remaining = [part for part in path[1:] if part not in ("LEFT", "RIGHT")]
        if len(remaining) != 2:
            return ""
        level, (group, feature) = path[0], remaining
    else:
        return ""
    plot = plots_dir / level / group / f"{feature}.png"
    return str(plot.resolve()) if plot.is_file() else ""


def export_analysis(combined, plots_dir, module_ids):
    if not isinstance(combined, dict):
        raise ValueError("Expected a mapping containing integration stages")
    fields = {}
    for stage in ("PreInt", "PostInt"):
        report = combined.get(stage) or {}
        fields[stage] = analysis_fields(report.get("ANALYSIS", {}))
    if not fields["PostInt"]:
        raise ValueError("No PostInt ANALYSIS measurements found")

    results = []
    paths = dict.fromkeys((*fields["PostInt"], *fields["PreInt"]))
    for path in paths:
        pre_values = fields["PreInt"].get(path, [None] * 12)
        post_values = fields["PostInt"].get(path, [None] * 12)
        modules = []
        for og, (pre, post) in enumerate(zip(pre_values, post_values)):
            status, difference = compare_values(pre, post)
            modules.append({
                "optical_group": og,
                "module_id": module_ids[og],
                "status": status,
                "preint": pre if pre is None or math.isfinite(pre) else None,
                "postint": post if post is None or math.isfinite(post) else None,
                "difference_percent": difference,
                "plot_1": "",
            })
        results.append({
            "test_id": path[-1],
            "group": path[-2],
            "plot_1": feature_plot(path, plots_dir),
            "modules": modules,
        })
    return results


def write_analyzer_json(combined, plots_dir, output, module_ids):
    results = export_analysis(combined, plots_dir, module_ids)
    document = json.dumps(results, indent=2, allow_nan=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(document + "\n", encoding="utf-8")
    return len(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="LadderCombined.yaml path")
    parser.add_argument("--og-map-dir", type=Path, required=True, help="Directory containing the ladder JSON maps")
    parser.add_argument("--plots-dir", type=Path,
                        help="Output directory from plot_ladder_analysis.py")
    parser.add_argument("-o", "--output", type=Path,
                        help="Output JSON (default analyzer.json beside the input)")
    args = parser.parse_args()
    output = args.output or args.input.with_name("analyzer.json")
    try:
        if output.resolve() == args.input.resolve():
            raise ValueError("Output must differ from the input YAML")
        ladder_dir = args.input.resolve().parent.parent.name
        ladder_name = ladder_dir.partition("__")[2]
        if not ladder_name.startswith("TB2S_Ladder_"):
            raise ValueError(f"Cannot infer ladder ID from {ladder_dir!r}")
        module_ids = read_module_ids(args.og_map_dir / f"{ladder_name}.json")
        with args.input.open(encoding="utf-8") as stream:
            count = write_analyzer_json(yaml.safe_load(stream), args.plots_dir, output, module_ids)
    except (OSError, ValueError, TypeError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(f"Wrote {count} feature comparisons to {output}")


if __name__ == "__main__":
    main()
