"""
Canonical dataset routing helper for benchmark, HPO, and pipeline orchestrator scripts.
Maps DATASET_TARGET identifiers cleanly across ACN Caltech V3, ACN JPL V3, Boulder V3,
and Palo Alto V3 while preserving exact legacy filenames and suffix conventions.
"""

from pathlib import Path


def resolve_dataset_tag(dataset_target: str) -> str:
    """Resolve canonical HPO / selected-params dataset tag from DATASET_TARGET."""
    low = (dataset_target or "").strip().lower()
    if "caltech" in low:
        return "acn_caltech_v3"
    if "boulder" in low:
        return "boulder_v3"
    if "palo" in low:
        return "palo_alto_v3"
    if "jpl" in low or "jpn" in low or not low:
        return "acn_jpl"
    stem = Path(dataset_target).stem
    return stem or "acn_jpl"


def resolve_dataset_config(dataset_target: str) -> tuple[list[str], str, str]:
    """
    Return (csv_candidates, dataset_name_tag, dataset_suffix) for DATASET_TARGET.
    Preserves exact search paths and tags for caltech/jpl while adding boulder/palo_alto.
    """
    low = (dataset_target or "").strip().lower()
    if "caltech" in low:
        return (
            [
                "../data_cleaned/acn_caltech_ready_v3.csv",
                "data_cleaned/acn_caltech_ready_v3.csv",
                "../../data_cleaned/acn_caltech_ready_v3.csv",
                "acn_caltech_ready_v3.csv",
                "../data_cleaned/acn_caltech_ready2.csv",
                "data_cleaned/acn_caltech_ready2.csv",
            ],
            "acn_caltech_v3",
            "_caltech",
        )
    if "boulder" in low:
        return (
            [
                "../data_cleaned/boulder_ready_v3.csv",
                "data_cleaned/boulder_ready_v3.csv",
                "../../data_cleaned/boulder_ready_v3.csv",
                "boulder_ready_v3.csv",
            ],
            "boulder_v3",
            "_boulder",
        )
    if "palo" in low:
        return (
            [
                "../data_cleaned/palo_alto_ready_v3.csv",
                "data_cleaned/palo_alto_ready_v3.csv",
                "../../data_cleaned/palo_alto_ready_v3.csv",
                "palo_alto_ready_v3.csv",
            ],
            "palo_alto_v3",
            "_palo_alto",
        )
    if "jpl" in low or "jpn" in low or not low:
        return (
            [
                "../data_cleaned/acn_jpl_ready_v3.csv",
                "data_cleaned/acn_jpl_ready_v3.csv",
                "../../data_cleaned/acn_jpl_ready_v3.csv",
                "acn_jpl_ready_v3.csv",
                "../data_cleaned/acn_jpn_ready_v3.csv",
                "data_cleaned/acn_jpn_ready_v3.csv",
            ],
            "acn_jpl",
            "_jpl",
        )

    raw_path = Path(dataset_target)
    stem = raw_path.stem or low
    clean_tag = stem.removesuffix("_ready_v3")
    return (
        [
            dataset_target,
            f"../data_cleaned/{raw_path.name}",
            f"data_cleaned/{raw_path.name}",
            f"../../data_cleaned/{raw_path.name}",
        ],
        stem,
        f"_{clean_tag}",
    )
