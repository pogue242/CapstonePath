# make sure no answer-key column is used as a feature
from __future__ import annotations

from typing import Iterable

FORBIDDEN_NAMES = {
    "subnet", "subnet_mode", "subnets", "form_of_way", "functional_class", "edge_category",
    "regional_code", "status", "coverage", "origin", "stratum", "feature_id", "label",
    "ignore_reason", "is_station", "station_subnet", "station_general", "district", "fold",
    "micro_cov", "station_cov", "gip_walk_cov", "osm_orig_cov", "access_tow", "access_bkw",
    "level_intermediate", "oneway_pedestrian", "target", "cls",
}
FORBIDDEN_PREFIXES = ("gip_", "label_", "pos_", "vienna_", "baukoerper", "dtm_", "dsm_", "kappazunder")
FORBIDDEN_SUFFIXES = ("_cov",)

FEATURE_COLUMNS = [
    "euclid", "netdist_capped", "unreachable", "detour_capped", "log_detour",
    "deg_min", "deg_max", "n_dead_end_ends", "n_ends_at_node",
    "angle_end_min", "angle_end_max", "n_ends_on_ped", "n_ends_on_minor_road", "n_ends_on_major_road",
    "n_ends_on_steps", "n_ends_on_sidewalk", "ends_parallel",
    "junctions_100m", "dead_ends_100m", "network_m_100m",
    "gen_A", "gen_B", "gen_C",
    "face_area", "face_compactness", "face_found",
    "bldg_n_crossed", "bldg_len_inside", "bldg_frac_inside", "bldg_clear_min", "bldg_clear_mean",
    "bldg_mid_inside", "bldg_n_ends_inside", "bldg_count_50m", "bldg_area_mean_50m",
    "face_built_share", "bldg_in_courtyard",
    "cross_water", "cross_rail", "cross_barrier", "park_frac", "landuse_residential",
    "landuse_industrial_commercial",
]


def forbidden(columns: Iterable[str]) -> list[str]:
    bad = []
    for c in columns:
        lc = str(c).lower()
        if lc in FORBIDDEN_NAMES or lc.startswith(FORBIDDEN_PREFIXES) or lc.endswith(FORBIDDEN_SUFFIXES):
            bad.append(c)
    return bad


def assert_clean(columns: Iterable[str]) -> None:
    cols = list(columns)
    bad = forbidden(cols)
    if bad:
        raise AssertionError(f"GIP columns can't be features: {bad}")
    extra = [c for c in cols if c not in FEATURE_COLUMNS]
    if extra:
        raise AssertionError(f"Columns not on the feature list: {extra}")
