"""Export ladder grades and their feature plot paths in optical-group order."""

import json

from plot_ladder_grades import group_features


def write_grades_json(combined, plots_dir, output_path, module_ids):
    post_groups = group_features(combined["PostInt"]["GRADE"])
    pre_groups = group_features((combined.get("PreInt") or {}).get("GRADE", {}))
    tests = []
    for group, features in post_groups.items():
        for feature, post in features.items():
            pre = pre_groups.get(group, {}).get(feature)
            if len(post) != 12 or (pre is not None and len(pre) != 12):
                raise ValueError(f"{group}/{feature} must contain 12 module grades per stage")
            plot = plots_dir / group / f"{feature}.png"
            modules = []
            for og, grade in enumerate(post):
                previous = pre[og] if pre is not None else None
                modules.append({
                    "optical_group": og,
                    "module_id": module_ids[og],
                    "status": grade if previous is None else f"{previous} -> {grade}",
                })
            tests.append({
                "test_id": feature,
                "plot_1": str(plot.resolve()) if plot.is_file() else "",
                "modules": modules,
                "group": group,
            })
    output_path.write_text(json.dumps(tests, indent=2) + "\n", encoding="utf-8")
