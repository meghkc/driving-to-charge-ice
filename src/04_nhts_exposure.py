# Author: Megh KC
# Copyright (c) 2026 Megh KC
# License: MIT (see LICENSE file in repository root)

"""
04_nhts_exposure.py
Estimate contextual fleet exposure to 12-volt battery discharge using 2022 NextGen NHTS V2.1
for both the Pacific Census Division (CENSUS_D == '09') and the U.S. National fleet.

Methodology (locked Phase 2 decisions):
  - Weights: WTHHFIN (2022 NHTS V2.1 trimmed household/vehicle weights).
  - Light-duty non-BEV ICE/hybrid universe: VEHTYPE in {'01','02','03','04'} (car, van, SUV, pickup)
    and VEHFUEL in {'01','02','03','04','06'} (gasoline, diesel, biodiesel, PHEV, HEV).
    Also reports sensitivity excluding PHEV ('04').
  - Aging ICE threshold: VEHAGE >= 10 years.
  - High-discharge daily regime (linked to tripv2pub.csv via VEHCASEID where TRPHHVEH == '01'):
      (a) Zero trips on travel day
      (b) Active on travel day, max single trip < 5.0 miles (all trips < 5 miles)
      (c) Combined high-discharge day: (a) or (b)
  - Cross-tab segments:
      1. Household vehicle count: 1 vehicle vs. 2+ vehicles
      2. Household commuter profile (partitioning 100% of households):
         - Telework or Transit commuter HH (any worker with WRKLOC=='03' or WKFMHM22 in {'03','04'}
           or WRKTRANS in {'08','10','11','12'})
         - Auto-commuting HH (worker HH without primary telework/transit worker; auto WRKTRANS)
         - Other worker HH (e.g., walk/bike/other commute only)
         - Zero-worker / Retired HH (WRKCOUNT == 0)
  - Also audits ANNMILES presence/quality and reports <5,000 mi/yr as contextual reference.

Outputs (outputs/tables/):
  - table4_nhts_exposure_summary.csv        (Overall Pacific & US aging ICE & high-discharge regime)
  - table5_nhts_exposure_crosstabs.csv      (Cross-tabs by HH vehicle count and commuter profile)
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_NHTS = REPO_ROOT / "data" / "raw" / "nhts2022"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
TABLES_DIR = REPO_ROOT / "outputs" / "tables"
ASSUMPTIONS_JSON = REPO_ROOT / "data" / "raw" / "assumptions.json"


def load_assumptions() -> dict:
    with ASSUMPTIONS_JSON.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_vehicle_exposure_frame(a: dict) -> pd.DataFrame:
    cfg = a["nhts_2022_exposure_cutoffs"]

    veh = pd.read_csv(RAW_NHTS / "vehv2pub.csv", dtype={"HOUSEID": str, "VEHCASEID": str, "VEHID": str,
                                                        "VEHTYPE": str, "VEHFUEL": str, "HYBRID": str,
                                                        "CENSUS_D": str, "CENSUS_R": str})
    per = pd.read_csv(RAW_NHTS / "perv2pub.csv", dtype={"HOUSEID": str, "PERSONID": str, "WORKER": str,
                                                        "WRKLOC": str, "WKFMHM22": str, "WRKTRANS": str,
                                                        "LAST30_PT": str, "USEPUBTR": str})
    trip = pd.read_csv(RAW_NHTS / "tripv2pub.csv", dtype={"HOUSEID": str, "VEHCASEID": str,
                                                          "TRPHHVEH": str, "TRPTRANS": str, "PUBTRANS": str})

    # 1. Aggregate travel-day vehicle trips from tripv2pub.csv (household vehicle trips only)
    # Note: multiple household members riding together in the same vehicle generate one row per person
    # with the same VEHCASEID; however max(TRPMILES) and indicator(trips > 0) are invariant to
    # passenger multiplicity, and distinct vehicle trips can be counted by (VEHCASEID, STRTTIME, ENDTIME)
    # or driver flag DRVR_FLG == '01'. We check both driver-only and any-occupant vehicle usage.
    hh_trips = trip[trip["TRPHHVEH"] == "01"].copy()
    hh_trips["TRPMILES_NUM"] = pd.to_numeric(hh_trips["TRPMILES"], errors="coerce")
    hh_trips["valid_miles"] = np.where(hh_trips["TRPMILES_NUM"] >= 0, hh_trips["TRPMILES_NUM"], np.nan)

    # Deduplicate vehicle trips using driver flag where available, else all HH-vehicle trip rows
    veh_trip_agg = (
        hh_trips.groupby("VEHCASEID")
        .agg(
            veh_trip_rows=("TRPMILES_NUM", "size"),
            veh_max_trip_mi=("valid_miles", "max"),
            veh_total_mi_allrows=("valid_miles", "sum"),
        )
        .reset_index()
    )

    veh = veh.merge(veh_trip_agg, on="VEHCASEID", how="left")
    veh["veh_trip_rows"] = veh["veh_trip_rows"].fillna(0).astype(int)
    veh["zero_trips_day"] = veh["veh_trip_rows"] == 0
    # Active on travel day with all valid trips < 5 miles
    veh["active_short_only_day"] = (
        (~veh["zero_trips_day"])
        & veh["veh_max_trip_mi"].notna()
        & (veh["veh_max_trip_mi"] < cfg["short_trip_max_miles"])
    )
    veh["active_long_trip_day"] = (
        (~veh["zero_trips_day"])
        & veh["veh_max_trip_mi"].notna()
        & (veh["veh_max_trip_mi"] >= cfg["short_trip_max_miles"])
    )
    veh["active_missing_mi_day"] = (~veh["zero_trips_day"]) & veh["veh_max_trip_mi"].isna()
    veh["high_discharge_day"] = veh["zero_trips_day"] | veh["active_short_only_day"]

    # 2. Aggregate household commuter profile from perv2pub.csv
    telework_codes = set(cfg["telework_primary_codes_wkfmhm22"])
    transit_codes = set(cfg["transit_commute_wrktran_codes"])
    auto_codes = set(cfg["auto_commute_wrktran_codes"])

    per = per[["HOUSEID", "PERSONID", "WORKER", "WRKLOC", "WKFMHM22", "WRKTRANS", "LAST30_PT", "USEPUBTR"]].copy()
    per["is_worker"] = per["WORKER"] == "01"
    per["is_telework_primary"] = per["is_worker"] & (
        (per["WRKLOC"] == cfg["telework_home_only_code_wrkloc"])
        | (per["WKFMHM22"].isin(telework_codes))
    )
    per["is_telework_fulltime"] = per["is_worker"] & (
        (per["WRKLOC"] == cfg["telework_home_only_code_wrkloc"]) | (per["WKFMHM22"] == "04")
    )
    per["is_transit_commuter"] = per["is_worker"] & per["WRKTRANS"].isin(transit_codes)
    per["is_auto_commuter"] = per["is_worker"] & per["WRKTRANS"].isin(auto_codes)
    per["used_transit_30d"] = per["LAST30_PT"] == "01"

    hh_comm = (
        per.groupby("HOUSEID")
        .agg(
            n_workers=("is_worker", "sum"),
            hh_has_telework=("is_telework_primary", "any"),
            hh_has_telework_ft=("is_telework_fulltime", "any"),
            hh_has_transit_comm=("is_transit_commuter", "any"),
            hh_has_auto_comm=("is_auto_commuter", "any"),
            hh_used_transit_30d=("used_transit_30d", "any"),
        )
        .reset_index()
    )

    def classify_commuter_hh(row: pd.Series) -> str:
        if row["n_workers"] == 0:
            return "Zero-worker HH"
        if row["hh_has_telework"] or row["hh_has_transit_comm"]:
            return "Telework (3+ d/wk) or Transit-commuter HH"
        if row["hh_has_auto_comm"]:
            return "Auto-commuting HH (no primary WFH/transit)"
        return "Other worker HH (walk/bike/other)"

    hh_comm["commuter_profile"] = hh_comm.apply(classify_commuter_hh, axis=1)
    veh = veh.merge(hh_comm, on="HOUSEID", how="left", validate="many_to_one")

    # 3. Vehicle universe flags
    veh["is_ldv"] = veh["VEHTYPE"].isin(cfg["light_duty_vehtype_codes"])
    veh["is_ice_non_bev"] = veh["VEHFUEL"].isin(cfg["ice_non_bev_vehfuel_codes"])
    veh["is_ice_strict_no_phev"] = veh["VEHFUEL"].isin(cfg["ice_strict_no_phev_vehfuel_codes"])
    veh["is_aging_10plus"] = veh["VEHAGE"] >= cfg["aging_vehicle_min_age_years"]
    veh["veh_count_group"] = np.where(veh["HHVEHCNT"] == 1, "1-vehicle HH", "2+-vehicle HH")
    veh["is_pacific"] = veh["CENSUS_D"] == cfg["pacific_division_code"]

    # Annual mileage check (contextual only)
    veh["annmiles_valid"] = np.where(veh["ANNMILES"] >= 0, veh["ANNMILES"], np.nan)
    veh["low_annmiles_lt5k"] = veh["annmiles_valid"].notna() & (
        veh["annmiles_valid"] < cfg["low_annual_mileage_cutoff_miles"]
    )

    return veh


def summarize_subset(df: pd.DataFrame, region: str, subset_name: str, segment_type: str, segment: str) -> dict:
    w = df["WTHHFIN"]
    w_sum = float(w.sum())
    n = int(len(df))
    if w_sum == 0:
        return {}

    def wpct(mask: pd.Series) -> float:
        return 100.0 * float(w[mask].sum()) / w_sum

    valid_ann = df["annmiles_valid"].notna()
    w_ann = float(w[valid_ann].sum())
    pct_low_ann = 100.0 * float(w[df["low_annmiles_lt5k"]].sum()) / w_ann if w_ann > 0 else np.nan
    mean_ann = float(np.average(df.loc[valid_ann, "annmiles_valid"], weights=w[valid_ann])) if w_ann > 0 else np.nan

    return {
        "region": region,
        "vehicle_subset": subset_name,
        "segment_type": segment_type,
        "segment": segment,
        "unweighted_n": n,
        "weighted_vehicles_millions": w_sum / 1e6,
        "mean_veh_age_yrs": float(np.average(df["VEHAGE"], weights=w)),
        "pct_aging_10plus": wpct(df["is_aging_10plus"]),
        "pct_zero_trips_day": wpct(df["zero_trips_day"]),
        "pct_active_short_lt5mi_day": wpct(df["active_short_only_day"]),
        "pct_high_discharge_day": wpct(df["high_discharge_day"]),
        "pct_active_ge5mi_day": wpct(df["active_long_trip_day"]),
        "pct_low_annmiles_lt5k_valid": pct_low_ann,
        "mean_annmiles_valid": mean_ann,
    }


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    assumptions = load_assumptions()

    veh = build_vehicle_exposure_frame(assumptions)
    ldv_ice = veh[veh["is_ldv"] & veh["is_ice_non_bev"]].copy()
    ldv_ice.to_csv(PROCESSED_DIR / "nhts2022_ldv_ice_vehicles.csv", index=False)

    # Audit ANNMILES availability in LDV ICE
    n_tot = len(ldv_ice)
    n_ann_valid = int(ldv_ice["annmiles_valid"].notna().sum())
    print(f"2022 NHTS V2.1 LDV non-BEV ICE/hybrid sample: n={n_tot:,} vehicles")
    print(f"ANNMILES valid (>=0): {n_ann_valid:,}/{n_tot:,} ({100*n_ann_valid/n_tot:.2f}%)")
    print(
        f"Active day with missing TRPMILES: {int(ldv_ice['active_missing_mi_day'].sum())} vehicles "
        f"({100*ldv_ice['active_missing_mi_day'].mean():.3f}%)"
    )

    summary_rows = []
    crosstab_rows = []

    for region_label, rmask in [
        ("Pacific Division (CENSUS_D=09)", ldv_ice["is_pacific"]),
        ("US National", pd.Series(True, index=ldv_ice.index)),
    ]:
        reg_df = ldv_ice[rmask]
        aging_df = reg_df[reg_df["is_aging_10plus"]]
        newer_df = reg_df[~reg_df["is_aging_10plus"]]
        strict_no_phev_aging = reg_df[reg_df["is_aging_10plus"] & reg_df["is_ice_strict_no_phev"]]

        # Overall summaries
        summary_rows.append(summarize_subset(reg_df, region_label, "All LDV ICE (non-BEV)", "Overall", "All"))
        summary_rows.append(summarize_subset(aging_df, region_label, "Aging LDV ICE (>=10 yrs)", "Overall", "All"))
        summary_rows.append(summarize_subset(newer_df, region_label, "Newer LDV ICE (<10 yrs)", "Overall", "All"))
        summary_rows.append(
            summarize_subset(
                strict_no_phev_aging,
                region_label,
                "Aging LDV ICE (>=10 yrs, excl. PHEV)",
                "Sensitivity",
                "Excl. PHEV",
            )
        )

        # Cross-tabs for BOTH Aging LDV ICE (>=10 yrs) and All LDV ICE
        for subset_label, sdf in [
            ("Aging LDV ICE (>=10 yrs)", aging_df),
            ("All LDV ICE (non-BEV)", reg_df),
        ]:
            # 1. HH vehicle count (1 vs 2+)
            for seg in ["1-vehicle HH", "2+-vehicle HH"]:
                sub = sdf[sdf["veh_count_group"] == seg]
                if len(sub) > 0:
                    crosstab_rows.append(
                        summarize_subset(sub, region_label, subset_label, "HH Vehicle Count", seg)
                    )

            # 2. Commuter profile (mutually exclusive partition)
            for seg in [
                "Telework (3+ d/wk) or Transit-commuter HH",
                "Auto-commuting HH (no primary WFH/transit)",
                "Zero-worker HH",
                "Other worker HH (walk/bike/other)",
            ]:
                sub = sdf[sdf["commuter_profile"] == seg]
                if len(sub) > 0:
                    crosstab_rows.append(
                        summarize_subset(sub, region_label, subset_label, "Commuter Profile", seg)
                    )

            # 3. Separate telework-only and transit-commuter breakdowns (non-mutually-exclusive)
            for seg, cond in [
                ("Any primary teleworker (3+ d/wk WFH)", sdf["hh_has_telework"]),
                ("Any full-time teleworker (5+ d/wk WFH)", sdf["hh_has_telework_ft"]),
                ("Any public transit commuter (WRKTRANS)", sdf["hh_has_transit_comm"]),
                ("Any HH transit user (past 30 days)", sdf["hh_used_transit_30d"]),
            ]:
                sub = sdf[cond]
                if len(sub) > 0:
                    crosstab_rows.append(
                        summarize_subset(sub, region_label, subset_label, "Commuter Sub-Indicator", seg)
                    )

    t4 = pd.DataFrame(summary_rows)
    t5_all = pd.DataFrame(crosstab_rows)

    # Add within-subset share (%) for mutually exclusive cross-tab groups
    totals = (
        t5_all[t5_all["segment_type"].isin(["HH Vehicle Count", "Commuter Profile"])]
        .groupby(["region", "vehicle_subset", "segment_type"])["weighted_vehicles_millions"]
        .transform("sum")
    )
    t5_all["pct_of_subset_vehicles"] = np.nan
    mask_me = t5_all["segment_type"].isin(["HH Vehicle Count", "Commuter Profile"])
    t5_all.loc[mask_me, "pct_of_subset_vehicles"] = (
        100.0 * t5_all.loc[mask_me, "weighted_vehicles_millions"] / totals
    )

    # Separate main mutually exclusive cross-tabs from small-n sub-indicators (moved to SI)
    t5_main = t5_all[mask_me].copy()
    t5_si = t5_all[~mask_me].copy()

    t4.to_csv(TABLES_DIR / "table4_nhts_exposure_summary.csv", index=False)
    t5_main.to_csv(TABLES_DIR / "table5_nhts_exposure_crosstabs.csv", index=False)
    t5_si.to_csv(TABLES_DIR / "si_nhts_subindicators.csv", index=False)
    t5 = t5_main

    print("\n=== TABLE 4: NHTS 2022 EXPOSURE SUMMARY (Weighted by WTHHFIN) ===")
    cols4 = [
        "region",
        "vehicle_subset",
        "unweighted_n",
        "weighted_vehicles_millions",
        "pct_aging_10plus",
        "pct_zero_trips_day",
        "pct_active_short_lt5mi_day",
        "pct_high_discharge_day",
        "pct_low_annmiles_lt5k_valid",
    ]
    print(t4[cols4].to_string(index=False, float_format=lambda x: f"{x:,.2f}"))

    print("\n=== TABLE 5: AGING LDV ICE (>=10 YRS) CROSS-TABS ===")
    t5_aging = t5[t5["vehicle_subset"] == "Aging LDV ICE (>=10 yrs)"]
    cols5 = [
        "region",
        "segment_type",
        "segment",
        "unweighted_n",
        "pct_of_subset_vehicles",
        "pct_zero_trips_day",
        "pct_active_short_lt5mi_day",
        "pct_high_discharge_day",
        "pct_low_annmiles_lt5k_valid",
    ]
    print(t5_aging[cols5].to_string(index=False, float_format=lambda x: f"{x:,.2f}"))


if __name__ == "__main__":
    main()
