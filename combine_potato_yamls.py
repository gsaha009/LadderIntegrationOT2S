"""Combine POTATO module reports into one ladder YAML ordered by optical group."""

import argparse
import json
from pathlib import Path

import yaml


STAGES = ("PostInt", "PreInt")


def collect_fields(reports, path=()):
    """Transpose nested module reports into lists at each leaf."""
    present = [value for value in reports if value is not None]
    mappings = [value for value in present if isinstance(value, dict)]
    if not mappings:
        return reports
    if len(mappings) != len(present):
        raise ValueError(f"Inconsistent field structure at {'/'.join(path)}")
    keys = dict.fromkeys(key for mapping in mappings for key in mapping)
    return {
        key: collect_fields(
            [value.get(key) if value is not None else None for value in reports],
            (*path, str(key)),
        )
        for key in keys
    }


def read_module_ids(map_path):
    """Read module IDs in OG 0 through OG 11 order."""
    with map_path.open(encoding="utf-8") as stream:
        og_map = json.load(stream)
    # Explicit numeric lookup preserves OG order regardless of JSON or filename order.
    module_ids = [og_map[f"OpticalGroup_{og}"]["ModuleId"] for og in range(12)]
    if any(
        not isinstance(module_id, str)
        or not module_id
        or module_id in (".", "..")
        or "/" in module_id
        or "\\" in module_id
        for module_id in module_ids
    ) or len(set(module_ids)) != 12:
        raise ValueError("Expected 12 distinct module IDs suitable for YAML filenames")

    return module_ids


def combine_reports(input_dir, map_path):
    """Return reports whose every measurement list is ordered OG 0 through OG 11."""
    module_ids = read_module_ids(map_path)
    reports = []
    for module_id in module_ids:
        path = input_dir / f"{module_id}.yaml"
        with path.open(encoding="utf-8") as stream:
            report = yaml.safe_load(stream)
        if not isinstance(report, dict) or "PostInt" not in report:
            raise ValueError(f"{path} must contain a PostInt report")
        for stage in STAGES:
            if stage == "PreInt" and stage not in report:
                continue
            section = report[stage]
            if not isinstance(section, dict) or any(
                not isinstance(section.get(key), dict) for key in ("GRADE", "ANALYSIS")
            ):
                raise ValueError(f"{path} must contain {stage} GRADE and ANALYSIS mappings")
        reports.append(report)

    return {
        stage: collect_fields([report.get(stage) for report in reports], (stage,))
        if any(stage in report for report in reports)
        else {}
        for stage in STAGES
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, help="Directory holding the 12 module YAMLs")
    parser.add_argument("--og-map-dir", type=Path, required=True,
                        help="Directory containing the ladder JSON maps")
    parser.add_argument("--output", type=Path, help="Output YAML path")
    args = parser.parse_args()
    input_dir = args.input_dir.resolve()
    ladder_dir = input_dir.parent.parent.name
    _, _, ladder_name = ladder_dir.partition("__")
    if not ladder_name.startswith("TB2S_Ladder_"):
        parser.error(f"Cannot infer the ladder ID from {ladder_dir!r}. Expected Pos_<i>__TB2S_Ladder_<ID>.")
    map_path = args.og_map_dir / f"{ladder_name}.json"
    output = args.output or input_dir.parent / "LadderCombined.yaml"

    try:
        combined = combine_reports(input_dir, map_path)
        if output.resolve().parent == input_dir and output.exists():
            raise ValueError("Choose an output path that does not overwrite an input YAML")
        output.write_text(yaml.safe_dump(combined, sort_keys=False, default_flow_style=None), encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
