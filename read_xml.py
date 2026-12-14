"""Read a 2S module analysis or grading XML file into a nested dictionary."""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml


FIELD_PREFIXES = {
    "IV": ("LV_", "HV_", "IV_"),
    "PED": ("PED_",),
    "NOISE": ("NOISE_",),
    "CMNOISE": ("COM_NOISE_",),
    "LPGBT": ("LPGBT",),
    "VTRX": ("VTRX",),
    "BERTFEC": ("BERT_", "FEC_"),
    "CIC": ("CIC_", "CHIP_CIC_"),
    "OCC": ("CH_OCC",),
}
EXCLUDED_FIELDS = {
    "CHIP_TYPE", "HYB_SERIAL", "HYB_SIDE", "CHIP_SERIAL", "CHIP_POS_HYB",
    "CHIP_CIC_PH_ERR_SLVS_SET",
}
GRADING_METADATA = {"ROOT_FILE", "ANL_VER", "ANL_CUTS_VER", "GRD_VER", "GRD_CUTS_VER", "TYPE"}


def field_group(tag):
    return next(
        (name for name, prefixes in FIELD_PREFIXES.items() if tag.startswith(prefixes)),
        "OTHER",
    )


def field_value(text):
    """Return a scalar number or None for empty and nonnumeric fields."""
    value = (text or "").strip()
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return None


def read_fields(elements):
    fields = {}
    for element in elements:
        if element.tag in EXCLUDED_FIELDS:
            continue
        value = field_value(element.text)
        if value is None:
            continue
        fields.setdefault(field_group(element.tag), {})[element.tag] = value
    return fields


def read_grades(root):
    modules = {}
    for module in root.findall("DATA_SET"):
        name = module.findtext("PART/NAME_LABEL", "").strip()
        overall = module.findtext("DATA/OVERALL", "").strip()
        if not name or not overall:
            raise ValueError("Expected a module name and an OVERALL grade")

        grades = {"OVERALL": overall}
        for field in module.findall("DATA/*"):
            grade = (field.text or "").strip()
            if not grade or field.tag == "OVERALL" or field.tag in GRADING_METADATA:
                continue

            tag = field.tag
            if tag.startswith(("FEHL_", "FEHR_")):
                tag = tag[5:]
            if tag == "OVERALL":
                group = "HYBRID_OVERALL"
            elif tag in ("BERT", "FEC"):
                group = "BERTFEC"
            else:
                group = field_group(tag)
            grades.setdefault(group, {})[field.tag] = grade
        modules[name] = grades
    return modules


def read_xml(xml_path, *, expected_table=None):
    """Return grouped measurements or grades keyed by the XML module name."""
    root = ET.parse(xml_path).getroot()
    table = root.findtext("HEADER/TYPE/EXTENSION_TABLE_NAME", "").strip()
    if expected_table is not None and table != expected_table:
        raise ValueError(f"{xml_path}: expected {expected_table}, found {table or 'no table name'}")
    if table == "MOD_GRADING":
        return read_grades(root)

    modules = {}
    for module in root.findall("DATA_SET"):
        name = module.findtext("PART/NAME_LABEL", "").strip()
        fields = module.findall("DATA/*")
        tags = [field.tag for field in fields]
        if not name or "TEMP_C" not in tags or "IV_RATIO_350V200V" not in tags:
            raise ValueError("Expected a module name and fields TEMP_C through IV_RATIO_350V200V")

        start = tags.index("TEMP_C")
        end = tags.index("IV_RATIO_350V200V", start)
        hybrids = {"LEFT": {}, "RIGHT": {}}
        chips = {"LEFT_HYBRID": {}, "RIGHT_HYBRID": {}}
        for group in module.iter("CHILD_DATA_SET"):
            table = group.findtext("HEADER/TYPE/EXTENSION_TABLE_NAME")
            if table not in ("HYB_ANL_SMMRY", "CHIP_ANL_SMMRY"):
                continue

            for data in group.findall("DATA_SET/DATA"):
                side = data.findtext("HYB_SIDE", "").strip().upper()
                if table == "HYB_ANL_SMMRY":
                    hybrids[side] = read_fields(data)
                elif data.findtext("CHIP_TYPE", "").strip().upper() == "CBC":
                    position = int(data.findtext("CHIP_POS_HYB"), 16)
                    chips[f"{side}_HYBRID"][f"CBC {position}"] = read_fields(data)

        modules[name] = {
            "MOD_LEVEL": read_fields(fields[start:end + 1]),
            "HYBRID_LEVEL": hybrids,
            "CHIP_LEVEL": chips,
        }
    return modules


def read_reports(analysis_path, grader_path):
    """Return the analyzer and grader dictionaries, in that order."""
    return read_xml(analysis_path), read_xml(grader_path)


def read_folder(folder, expected_table):
    files = sorted(folder.glob("*.xml"))
    if not files:
        raise ValueError(f"No XML files found in {folder}")

    modules = {}
    for path in files:
        report = read_xml(path, expected_table=expected_table)
        if not report:
            raise ValueError(f"{path}: no module records found")
        for name, result in report.items():
            if name in modules:
                raise ValueError(f"{path}: duplicate module {name!r} in {folder}")
            modules[name] = result
    return modules


def pair_module_reports(analysis_dir, grader_dir):
    analysis = read_folder(analysis_dir, "MOD_2S_ANL_SMMRY")
    grades = read_folder(grader_dir, "MOD_GRADING")
    if analysis.keys() != grades.keys():
        missing_grades = ", ".join(sorted(analysis.keys() - grades.keys()))
        missing_analysis = ", ".join(sorted(grades.keys() - analysis.keys()))
        raise ValueError(
            f"Unmatched modules. Missing grading: {missing_grades or 'none'}. "
            f"Missing analysis: {missing_analysis or 'none'}."
        )

    return {name: {"GRADE": grades[name], "ANALYSIS": analysis[name]} for name in analysis}


def write_module_yamls(reports, output_dir):
    documents = {}
    for name in sorted(reports):
        if "/" in name or "\\" in name or name in (".", ".."):
            raise ValueError(f"Invalid module name for a filename: {name!r}")
        documents[output_dir / f"{name}.yaml"] = yaml.safe_dump(reports[name], sort_keys=False)

    output_dir.mkdir(parents=True, exist_ok=True)
    for path, document in documents.items():
        path.write_text(document, encoding="utf-8")
    return len(documents)


def export_modules(analysis_dir, grader_dir, output_dir):
    """Write one YAML file per module with a matched analysis and grade."""
    return write_module_yamls(pair_module_reports(analysis_dir, grader_dir), output_dir)


def export_combined_modules(results_dir, *, include_preint=True):
    """Write PostInt and any matching PreInt reports to CombinedYamls."""
    post = results_dir / "PostInt"
    post_reports = pair_module_reports(post / "Analyzer", post / "Grader")
    if len(post_reports) != 12:
        raise ValueError(f"Expected 12 PostInt modules, found {len(post_reports)}")

    pre = results_dir / "PreInt"
    pre_analyzer = pre / "Analyzer"
    pre_grader = pre / "Grader"
    pre_reports = {}
    if include_preint and (any(pre_analyzer.glob("*.xml")) or any(pre_grader.glob("*.xml"))):
        pre_reports = pair_module_reports(pre_analyzer, pre_grader)
        extra = pre_reports.keys() - post_reports.keys()
        if extra:
            raise ValueError(f"PreInt modules missing from PostInt: {', '.join(sorted(extra))}")

    combined = {}
    for name, report in post_reports.items():
        combined[name] = {"PostInt": report}
        if name in pre_reports:
            combined[name]["PreInt"] = pre_reports[name]
    output_dir = results_dir / "CombinedYamls"
    count = write_module_yamls(combined, output_dir)
    for path in output_dir.glob("*.yaml"):
        if path.stem not in combined and (path.is_file() or path.is_symlink()):
            path.unlink()
    return count


def main():
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Export paired analysis and grading XML files to YAML.")
    parser.add_argument("--analysis", type=Path, default=base_dir / "POTATO_Analysis")
    parser.add_argument("--grader", type=Path, default=base_dir / "POTATO_Grading")
    parser.add_argument("--output", type=Path, default=base_dir / "module_yaml")
    args = parser.parse_args()

    try:
        count = export_modules(args.analysis, args.grader, args.output)
    except (OSError, ValueError, ET.ParseError) as error:
        parser.error(str(error))
    print(f"Wrote {count} module YAML files to {args.output}")


if __name__ == "__main__":
    main()
