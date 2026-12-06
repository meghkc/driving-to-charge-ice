# Author: Megh KC
# Copyright (c) 2026 Megh KC
# License: MIT (see LICENSE file in repository root)

"""
03_emissions_model.py
Quantify per-event and bounded statewide annual California fuel, VMT, CO2, NOx, and ROG
emissions for recharging a depleted 12-volt automotive battery via alternator pathways
versus a 110V smart trickle charger baseline.

Refinements applied (Phase 3):
  - 110V Outlet ROG reported as NaN (N/A; eGRID2023 does not report power-plant VOC/ROG).
  - Median NOx ratios vs. outlet added to Table 1.
  - Cohort-specific cold-start shares (CO2, NOx, ROG) added to Table 2.
  - Model-year profile includes cold-start vs. running splits for NOx and ROG (for Fig. 1B).
  - Table 3 reports strictly SI metric units (MT CO2; kg and MT for NOx & ROG), includes
    exact % of 2026 CA LDV (LDA+LDT1+LDT2 Gas+Diesel) inventory baseline, and includes
    Excl. MY 1981 (MY 1982-2026) NOx/ROG sensitivity rows for SI.

Inputs:
  - data/processed/emfac_fleet_2026.csv
  - data/raw/emfac2025_inventory_statewide_2026.csv
  - data/raw/assumptions.json

Outputs (outputs/tables/):
  - table1_per_event_summary.csv
  - table2_cohort_category_breakdown.csv
  - table3_statewide_annual_bounds.csv
  - si_ca_ldv_inventory_baseline_2026.csv
  - si_sensitivity_idle_and_starts.csv
  - si_model_year_profile.csv
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
TABLES_DIR = REPO_ROOT / "outputs" / "tables"

FLEET_CSV = PROCESSED_DIR / "emfac_fleet_2026.csv"
INVENTORY_CSV = RAW_DIR / "emfac2025_inventory_statewide_2026.csv"
ASSUMPTIONS_JSON = RAW_DIR / "assumptions.json"


def load_assumptions() -> dict:
    with ASSUMPTIONS_JSON.open("r", encoding="utf-8") as f:
        return json.load(f)


def wmean(values: pd.Series, weights: pd.Series) -> float:
    return float(np.average(values, weights=weights))


def wquantile(values: pd.Series, weights: pd.Series, q: float) -> float:
    order = np.argsort(values.to_numpy())
    v = values.to_numpy()[order]
    w = weights.to_numpy()[order]
    cdf = np.cumsum(w) / np.sum(w)
    return float(np.interp(q, cdf, v))


def extract_ca_ldv_inventory_baseline(a: dict) -> dict:
    """Extract exact 2026 CA LDV (LDA+LDT1+LDT2, Gas+Diesel) annual totals in metric units."""
    inv = pd.read_csv(INVENTORY_CSV, skiprows=11)
    g_per_st = a["unit_conversions"]["grams_per_short_ton"]["value"]
    g_per_mt = a["unit_conversions"]["grams_per_metric_ton"]["value"]
    mt_per_st = g_per_st / g_per_mt  # 0.90718474

    # Use TOTEX for CO2 and NOx; report both ROG_TOTEX (exhaust) and ROG_TOTAL (exhaust + evap)
    baseline = {
        "population": float(inv["Population"].sum()),
        "annual_vmt_mi": float(inv["Total VMT"].sum()),
        "annual_vmt_million_mi": float(inv["Total VMT"].sum()) / 1e6,
        "annual_trips": float(inv["Trips"].sum()),
        "annual_fuel_gal": float(inv["Fuel Consumption"].sum()) * 1000.0,
        "annual_fuel_million_gal": float(inv["Fuel Consumption"].sum()) / 1000.0,
        "annual_co2_totex_mt": float(inv["CO2_TOTEX"].sum()) * mt_per_st,
        "annual_nox_totex_mt": float(inv["NOx_TOTEX"].sum()) * mt_per_st,
        "annual_nox_totex_kg": float(inv["NOx_TOTEX"].sum()) * g_per_st / 1000.0,
        "annual_rog_totex_mt": float(inv["ROG_TOTEX"].sum()) * mt_per_st,
        "annual_rog_totex_kg": float(inv["ROG_TOTEX"].sum()) * g_per_st / 1000.0,
        "annual_rog_total_mt": float(inv["ROG_TOTAL"].sum()) * mt_per_st,
        "annual_rog_total_kg": float(inv["ROG_TOTAL"].sum()) * g_per_st / 1000.0,
    }
    return baseline


def compute_per_event_cells(fleet: pd.DataFrame, a: dict) -> pd.DataFrame:
    df = fleet.copy()
    hwy_mi = a["scenarios"]["highway_recharge"]["distance_miles"]
    art_mi = a["scenarios"]["arterial_recharge"]["distance_miles"]
    idle_hr = a["scenarios"]["stationary_idle"]["idle_minutes"] / 60.0
    idle_equiv_mi = 5.0 * idle_hr  # EMFAC 5 mph proxy: 5 mph * (40/60) hr = 3.3333 mi

    # Running-only components (useful for plotting & decomposition)
    df["hwy_co2_runex_g"] = hwy_mi * df["co2_g_per_mi_60mph"]
    df["hwy_nox_runex_g"] = hwy_mi * df["nox_g_per_mi_60mph"]
    df["hwy_rog_runex_g"] = hwy_mi * df["rog_g_per_mi_60mph"]

    df["art_co2_runex_g"] = art_mi * df["co2_g_per_mi_25mph"]
    df["art_nox_runex_g"] = art_mi * df["nox_g_per_mi_25mph"]
    df["art_rog_runex_g"] = art_mi * df["rog_g_per_mi_25mph"]

    df["idl_co2_runex_g"] = idle_equiv_mi * df["co2_g_per_mi_5mph"]
    df["idl_nox_runex_g"] = idle_equiv_mi * df["nox_g_per_mi_5mph"]
    df["idl_rog_runex_g"] = idle_equiv_mi * df["rog_g_per_mi_5mph"]

    # Primary pathways using EMFAC2025-PL 720-min soak cold start
    df["hwy_fuel_gal"] = df["fuel_strex_primary_gal"] + hwy_mi * df["fuel_gal_per_mi_60mph"]
    df["hwy_co2_g"] = df["co2_strex_primary_g"] + df["hwy_co2_runex_g"]
    df["hwy_nox_g"] = df["nox_strex_primary_g"] + df["hwy_nox_runex_g"]
    df["hwy_rog_g"] = df["rog_strex_primary_g"] + df["hwy_rog_runex_g"]

    df["art_fuel_gal"] = df["fuel_strex_primary_gal"] + art_mi * df["fuel_gal_per_mi_25mph"]
    df["art_co2_g"] = df["co2_strex_primary_g"] + df["art_co2_runex_g"]
    df["art_nox_g"] = df["nox_strex_primary_g"] + df["art_nox_runex_g"]
    df["art_rog_g"] = df["rog_strex_primary_g"] + df["art_rog_runex_g"]

    df["idl_fuel_gal"] = df["fuel_strex_primary_gal"] + idle_equiv_mi * df["fuel_gal_per_mi_5mph"]
    df["idl_co2_g"] = df["co2_strex_primary_g"] + df["idl_co2_runex_g"]
    df["idl_nox_g"] = df["nox_strex_primary_g"] + df["idl_nox_runex_g"]
    df["idl_rog_g"] = df["rog_strex_primary_g"] + df["idl_rog_runex_g"]

    # Conservative lower-bound start check (Inventory fleet-avg STREX / Trips)
    df["hwy_invstart_fuel_gal"] = df["fuel_strex_inv_gal"] + hwy_mi * df["fuel_gal_per_mi_60mph"]
    df["hwy_invstart_co2_g"] = df["co2_strex_inv_g"] + df["hwy_co2_runex_g"]
    df["hwy_invstart_nox_g"] = df["nox_strex_inv_g"] + df["hwy_nox_runex_g"]
    df["hwy_invstart_rog_g"] = df["rog_strex_inv_g"] + df["hwy_rog_runex_g"]

    df["art_invstart_fuel_gal"] = df["fuel_strex_inv_gal"] + art_mi * df["fuel_gal_per_mi_25mph"]
    df["art_invstart_co2_g"] = df["co2_strex_inv_g"] + df["art_co2_runex_g"]
    df["art_invstart_nox_g"] = df["nox_strex_inv_g"] + df["art_nox_runex_g"]
    df["art_invstart_rog_g"] = df["rog_strex_inv_g"] + df["art_rog_runex_g"]

    df["idl_invstart_fuel_gal"] = df["fuel_strex_inv_gal"] + idle_equiv_mi * df["fuel_gal_per_mi_5mph"]
    df["idl_invstart_co2_g"] = df["co2_strex_inv_g"] + df["idl_co2_runex_g"]
    df["idl_invstart_nox_g"] = df["nox_strex_inv_g"] + df["idl_nox_runex_g"]
    df["idl_invstart_rog_g"] = df["rog_strex_inv_g"] + df["idl_rog_runex_g"]

    return df


def summarize_per_event(df: pd.DataFrame, a: dict) -> pd.DataFrame:
    grid = a["california_grid_intensity"]
    wall_kwh = a["scenarios"]["outlet_trickle_charger"]["wall_draw_kwh"]
    ggl = grid["western_interconnection_ggl_fraction"]

    outlet_co2_g = wall_kwh * (grid["co2_busbar_g_per_kwh"] / (1.0 - ggl))
    outlet_nox_g = wall_kwh * (grid["nox_annual_busbar_g_per_kwh"] / (1.0 - ggl))

    w = df["population"]
    pathways = [
        ("Highway recharge (1 cold start + 25 mi @ 60 mph)", "hwy", 25.0),
        ("Arterial recharge (1 cold start + 15 mi @ 25 mph)", "art", 15.0),
        ("Stationary idle (1 cold start + 40 min @ EMFAC 5 mph proxy)", "idl", 0.0),
    ]

    rows = []
    for label, pfx, vmt in pathways:
        fuel_mean = wmean(df[f"{pfx}_fuel_gal"], w)
        co2_mean = wmean(df[f"{pfx}_co2_g"], w)
        co2_med = wquantile(df[f"{pfx}_co2_g"], w, 0.50)
        nox_mean = wmean(df[f"{pfx}_nox_g"], w)
        nox_med = wquantile(df[f"{pfx}_nox_g"], w, 0.50)
        rog_mean = wmean(df[f"{pfx}_rog_g"], w)
        rog_med = wquantile(df[f"{pfx}_rog_g"], w, 0.50)

        rows.append(
            {
                "pathway": label,
                "pathway_code": pfx,
                "vmt_mi": vmt,
                "fuel_gal_mean": fuel_mean,
                "fuel_gal_p25": wquantile(df[f"{pfx}_fuel_gal"], w, 0.25),
                "fuel_gal_median": wquantile(df[f"{pfx}_fuel_gal"], w, 0.50),
                "fuel_gal_p75": wquantile(df[f"{pfx}_fuel_gal"], w, 0.75),
                "co2_g_mean": co2_mean,
                "co2_g_p25": wquantile(df[f"{pfx}_co2_g"], w, 0.25),
                "co2_g_median": co2_med,
                "co2_g_p75": wquantile(df[f"{pfx}_co2_g"], w, 0.75),
                "co2_net_vs_outlet_g": co2_mean - outlet_co2_g,
                "co2_ratio_vs_outlet_mean": co2_mean / outlet_co2_g,
                "co2_ratio_vs_outlet_median": co2_med / outlet_co2_g,
                "nox_g_mean": nox_mean,
                "nox_g_median": nox_med,
                "nox_g_p90": wquantile(df[f"{pfx}_nox_g"], w, 0.90),
                "nox_net_vs_outlet_g": nox_mean - outlet_nox_g,
                "nox_ratio_vs_outlet_mean": nox_mean / outlet_nox_g,
                "nox_ratio_vs_outlet_median": nox_med / outlet_nox_g,
                "rog_g_mean": rog_mean,
                "rog_g_median": rog_med,
                "rog_g_p90": wquantile(df[f"{pfx}_rog_g"], w, 0.90),
                "cold_start_co2_share_pct": 100.0 * wmean(df["co2_strex_primary_g"], w) / co2_mean,
                "cold_start_nox_share_pct": 100.0 * wmean(df["nox_strex_primary_g"], w) / nox_mean,
                "cold_start_rog_share_pct": 100.0 * wmean(df["rog_strex_primary_g"], w) / rog_mean,
            }
        )

    # 110V Outlet baseline: ROG is NaN (N/A; eGRID2023 does not report power-plant VOC/ROG)
    rows.append(
        {
            "pathway": "110V smart trickle charger baseline (1.0 kWh wall draw, CAMX + 4.1% GGL)",
            "pathway_code": "outlet",
            "vmt_mi": 0.0,
            "fuel_gal_mean": 0.0,
            "fuel_gal_p25": 0.0,
            "fuel_gal_median": 0.0,
            "fuel_gal_p75": 0.0,
            "co2_g_mean": outlet_co2_g,
            "co2_g_p25": outlet_co2_g,
            "co2_g_median": outlet_co2_g,
            "co2_g_p75": outlet_co2_g,
            "co2_net_vs_outlet_g": 0.0,
            "co2_ratio_vs_outlet_mean": 1.0,
            "co2_ratio_vs_outlet_median": 1.0,
            "nox_g_mean": outlet_nox_g,
            "nox_g_median": outlet_nox_g,
            "nox_g_p90": outlet_nox_g,
            "nox_net_vs_outlet_g": 0.0,
            "nox_ratio_vs_outlet_mean": 1.0,
            "nox_ratio_vs_outlet_median": 1.0,
            "rog_g_mean": np.nan,
            "rog_g_median": np.nan,
            "rog_g_p90": np.nan,
            "cold_start_co2_share_pct": np.nan,
            "cold_start_nox_share_pct": np.nan,
            "cold_start_rog_share_pct": np.nan,
        }
    )

    return pd.DataFrame(rows)


def summarize_cohorts_and_categories(
    df: pd.DataFrame, outlet_co2_g: float, outlet_nox_g: float
) -> pd.DataFrame:
    groups = [
        ("All CA LDV ICE (MY 1981-2026)", df),
        ("Excl. MY 1981 Pre-Catalyst Bin (MY 1982-2026)", df[df["model_year"] >= 1982]),
        ("Aging ICE >=10 yrs (MY <= 2016)", df[df["is_aging_10plus"]]),
        (
            "Aging ICE >=10 yrs, Excl. MY 1981 (MY 1982-2016)",
            df[(df["model_year"] >= 1982) & (df["is_aging_10plus"])],
        ),
        ("Newer ICE <10 yrs (MY 2017-2026)", df[~df["is_aging_10plus"]]),
        ("Very Old ICE >=15 yrs (MY <= 2011)", df[df["vehicle_age_2026"] >= 15]),
        ("MY 1981 Only (45+ yr Pre-1982 Bin)", df[df["model_year"] == 1981]),
        ("Passenger Cars (LDA)", df[df["vehicle_category"] == "LDA"]),
        ("Light-Duty Trucks 1 (LDT1)", df[df["vehicle_category"] == "LDT1"]),
        ("Light-Duty Trucks 2 (LDT2)", df[df["vehicle_category"] == "LDT2"]),
    ]

    total_pop = df["population"].sum()
    rows = []
    for gname, sub in groups:
        w = sub["population"]
        pop = float(w.sum())
        co2_s = wmean(sub["co2_strex_primary_g"], w)
        nox_s = wmean(sub["nox_strex_primary_g"], w)
        rog_s = wmean(sub["rog_strex_primary_g"], w)

        for pfx, pname in [("hwy", "Highway"), ("art", "Arterial"), ("idl", "Stationary Idle")]:
            co2 = wmean(sub[f"{pfx}_co2_g"], w)
            co2_med = wquantile(sub[f"{pfx}_co2_g"], w, 0.50)
            nox = wmean(sub[f"{pfx}_nox_g"], w)
            nox_med = wquantile(sub[f"{pfx}_nox_g"], w, 0.50)
            rog = wmean(sub[f"{pfx}_rog_g"], w)
            rog_med = wquantile(sub[f"{pfx}_rog_g"], w, 0.50)

            rows.append(
                {
                    "group": gname,
                    "pathway": pname,
                    "population": pop,
                    "pop_share_pct": 100.0 * pop / total_pop,
                    "mean_age_yrs": wmean(sub["vehicle_age_2026"], w),
                    "fuel_gal": wmean(sub[f"{pfx}_fuel_gal"], w),
                    "co2_g": co2,
                    "co2_g_median": co2_med,
                    "co2_ratio_vs_outlet": co2 / outlet_co2_g,
                    "nox_g": nox,
                    "nox_g_median": nox_med,
                    "nox_ratio_vs_outlet_mean": nox / outlet_nox_g,
                    "nox_ratio_vs_outlet_median": nox_med / outlet_nox_g,
                    "rog_g": rog,
                    "rog_g_median": rog_med,
                    "cold_start_co2_share_pct": 100.0 * co2_s / co2,
                    "cold_start_nox_share_pct": 100.0 * nox_s / nox,
                    "cold_start_rog_share_pct": 100.0 * rog_s / rog,
                }
            )
    return pd.DataFrame(rows)


def compute_sensitivity_tables(df: pd.DataFrame, a: dict, outlet_co2_g: float) -> pd.DataFrame:
    w = df["population"]
    idle_hr = a["scenarios"]["stationary_idle"]["idle_minutes"] / 60.0
    fleet_co2_per_gal = wmean(df["co2_g_per_gal"], w)
    start_fuel_pl = wmean(df["fuel_strex_primary_gal"], w)
    start_co2_pl = wmean(df["co2_strex_primary_g"], w)

    rows = []

    emfac_idl_hr_gal = wmean(df["fuel_gal_per_mi_5mph"] * 5.0, w)
    rows.append(
        {
            "sensitivity_type": "Stationary Idle Fuel/CO2",
            "case": "Primary: EMFAC2025 5 mph RUNEX proxy (fleet-weighted)",
            "idle_rate_gal_per_hr": emfac_idl_hr_gal,
            "fuel_gal_per_event": wmean(df["idl_fuel_gal"], w),
            "co2_g_per_event": wmean(df["idl_co2_g"], w),
            "co2_ratio_vs_outlet": wmean(df["idl_co2_g"], w) / outlet_co2_g,
            "nox_g_per_event": wmean(df["idl_nox_g"], w),
            "rog_g_per_event": wmean(df["idl_rog_g"], w),
        }
    )

    anl = a["idle_sensitivity_anl"]
    anl_cases = [
        (f"ANL Unloaded Idle Low ({anl['standard_range_gal_per_hr'][0]:.2f} gal/hr + 1 PL cold start)", anl["standard_range_gal_per_hr"][0]),
        (f"ANL Unloaded Idle High ({anl['standard_range_gal_per_hr'][1]:.2f} gal/hr + 1 PL cold start)", anl["standard_range_gal_per_hr"][1]),
        (f"ANL Accessory-Loaded Low ({anl['accessory_loaded_range_gal_per_hr'][0]:.2f} gal/hr + 1 PL cold start)", anl["accessory_loaded_range_gal_per_hr"][0]),
        (f"ANL Accessory-Loaded High ({anl['accessory_loaded_range_gal_per_hr'][1]:.2f} gal/hr + 1 PL cold start)", anl["accessory_loaded_range_gal_per_hr"][1]),
    ]
    for cname, rate_gph in anl_cases:
        fuel_ev = start_fuel_pl + rate_gph * idle_hr
        co2_ev = start_co2_pl + rate_gph * idle_hr * fleet_co2_per_gal
        rows.append(
            {
                "sensitivity_type": "Stationary Idle Fuel/CO2",
                "case": cname,
                "idle_rate_gal_per_hr": rate_gph,
                "fuel_gal_per_event": fuel_ev,
                "co2_g_per_event": co2_ev,
                "co2_ratio_vs_outlet": co2_ev / outlet_co2_g,
                "nox_g_per_event": np.nan,
                "rog_g_per_event": np.nan,
            }
        )

    for pfx, label in [("hwy", "Highway"), ("art", "Arterial"), ("idl", "Stationary Idle")]:
        rows.append(
            {
                "sensitivity_type": "Cold-Start Method (PL 720-min vs Inv Avg)",
                "case": f"{label} — Primary (EMFAC-PL 720-min soak)",
                "idle_rate_gal_per_hr": np.nan,
                "fuel_gal_per_event": wmean(df[f"{pfx}_fuel_gal"], w),
                "co2_g_per_event": wmean(df[f"{pfx}_co2_g"], w),
                "co2_ratio_vs_outlet": wmean(df[f"{pfx}_co2_g"], w) / outlet_co2_g,
                "nox_g_per_event": wmean(df[f"{pfx}_nox_g"], w),
                "rog_g_per_event": wmean(df[f"{pfx}_rog_g"], w),
            }
        )
        rows.append(
            {
                "sensitivity_type": "Cold-Start Method (PL 720-min vs Inv Avg)",
                "case": f"{label} — SI Lower Bound (Inventory STREX/Trips)",
                "idle_rate_gal_per_hr": np.nan,
                "fuel_gal_per_event": wmean(df[f"{pfx}_invstart_fuel_gal"], w),
                "co2_g_per_event": wmean(df[f"{pfx}_invstart_co2_g"], w),
                "co2_ratio_vs_outlet": wmean(df[f"{pfx}_invstart_co2_g"], w) / outlet_co2_g,
                "nox_g_per_event": wmean(df[f"{pfx}_invstart_nox_g"], w),
                "rog_g_per_event": wmean(df[f"{pfx}_invstart_rog_g"], w),
            }
        )

    return pd.DataFrame(rows)


def compute_statewide_annual_bounds(
    per_event_all: pd.DataFrame,
    per_event_excl1981: pd.DataFrame,
    baseline: dict,
    a: dict,
) -> pd.DataFrame:
    """Bounded CA annual VMT, fuel, and strictly metric-unit emissions + % of CA LDV baseline."""
    aaa_calls = a["aaa_national_battery_calls"]["annual_calls"]
    g_per_mt = a["unit_conversions"]["grams_per_metric_ton"]["value"]
    g_per_kg = 1000.0

    afdc_share = a["california_fleet_share"]["afdc_2023_light_duty_registrations"]["ca_share_ice_equivalent"]
    fhwa_share = a["california_fleet_share"]["si_lower_bound_fhwa_mv1_2023"]["ca_share_all_motor_vehicles"]

    configs = [
        ("Primary: AFDC 2023 (12.53%), Full Fleet (MY 1981-2026)", afdc_share, per_event_all),
        ("SI Sensitivity: AFDC 2023 (12.53%), Excl. MY 1981 (MY 1982-2026)", afdc_share, per_event_excl1981),
        ("SI Lower Bound: FHWA MV-1 2023 (10.87%), Full Fleet (MY 1981-2026)", fhwa_share, per_event_all),
    ]

    unchained_shares = a["unchained_trip_sensitivity_bounds"]["shares"]
    outlet_row = per_event_all[per_event_all["pathway_code"] == "outlet"].iloc[0]

    rows = []
    for scale_label, ca_share, pe_df in configs:
        ca_total_events = aaa_calls * ca_share
        for u_share in unchained_shares:
            events = ca_total_events * u_share
            for _, prow in pe_df[pe_df["pathway_code"] != "outlet"].iterrows():
                gross_vmt_m = (events * prow["vmt_mi"]) / 1e6
                gross_fuel_mgal = (events * prow["fuel_gal_mean"]) / 1e6
                gross_co2_mt = (events * prow["co2_g_mean"]) / g_per_mt
                net_co2_mt = (events * (prow["co2_g_mean"] - outlet_row["co2_g_mean"])) / g_per_mt
                gross_nox_kg = (events * prow["nox_g_mean"]) / g_per_kg
                net_nox_kg = (events * (prow["nox_g_mean"] - outlet_row["nox_g_mean"])) / g_per_kg
                gross_nox_mt = (events * prow["nox_g_mean"]) / g_per_mt
                gross_rog_kg = (events * prow["rog_g_mean"]) / g_per_kg
                gross_rog_mt = (events * prow["rog_g_mean"]) / g_per_mt

                rows.append(
                    {
                        "scaling_basis": scale_label,
                        "ca_fleet_share": ca_share,
                        "ca_annual_battery_events": ca_total_events,
                        "unchained_share": u_share,
                        "unchained_events_per_yr": events,
                        "pathway_code": prow["pathway_code"],
                        "pathway": prow["pathway"],
                        "annual_vmt_million_mi": gross_vmt_m,
                        "pct_of_ca_ldv_vmt": 100.0 * gross_vmt_m / baseline["annual_vmt_million_mi"],
                        "annual_fuel_million_gal": gross_fuel_mgal,
                        "pct_of_ca_ldv_fuel": 100.0 * gross_fuel_mgal / baseline["annual_fuel_million_gal"],
                        "annual_co2_gross_mt": gross_co2_mt,
                        "annual_co2_net_vs_outlet_mt": net_co2_mt,
                        "pct_of_ca_ldv_co2": 100.0 * gross_co2_mt / baseline["annual_co2_totex_mt"],
                        "annual_nox_gross_kg": gross_nox_kg,
                        "annual_nox_net_vs_outlet_kg": net_nox_kg,
                        "annual_nox_gross_mt": gross_nox_mt,
                        "pct_of_ca_ldv_nox": 100.0 * gross_nox_mt / baseline["annual_nox_totex_mt"],
                        "annual_rog_gross_kg": gross_rog_kg,
                        "annual_rog_gross_mt": gross_rog_mt,
                        "pct_of_ca_ldv_rog_totex": 100.0 * gross_rog_mt / baseline["annual_rog_totex_mt"],
                        "pct_of_ca_ldv_rog_total": 100.0 * gross_rog_mt / baseline["annual_rog_total_mt"],
                    }
                )
    return pd.DataFrame(rows)


def compute_model_year_profile(df: pd.DataFrame, outlet_co2_g: float, outlet_nox_g: float) -> pd.DataFrame:
    rows = []
    for my, grp in df.groupby("model_year"):
        w = grp["population"]
        hwy_co2 = wmean(grp["hwy_co2_g"], w)
        hwy_nox = wmean(grp["hwy_nox_g"], w)
        hwy_rog = wmean(grp["hwy_rog_g"], w)
        rows.append(
            {
                "model_year": int(my),
                "vehicle_age_2026": int(2026 - my),
                "population": float(w.sum()),
                "hwy_fuel_gal": wmean(grp["hwy_fuel_gal"], w),
                "hwy_co2_g": hwy_co2,
                "hwy_co2_strex_g": wmean(grp["co2_strex_primary_g"], w),
                "hwy_co2_runex_g": wmean(grp["hwy_co2_runex_g"], w),
                "hwy_nox_g": hwy_nox,
                "hwy_nox_strex_g": wmean(grp["nox_strex_primary_g"], w),
                "hwy_nox_runex_g": wmean(grp["hwy_nox_runex_g"], w),
                "hwy_rog_g": hwy_rog,
                "hwy_rog_strex_g": wmean(grp["rog_strex_primary_g"], w),
                "hwy_rog_runex_g": wmean(grp["hwy_rog_runex_g"], w),
                "art_fuel_gal": wmean(grp["art_fuel_gal"], w),
                "art_co2_g": wmean(grp["art_co2_g"], w),
                "art_nox_g": wmean(grp["art_nox_g"], w),
                "art_rog_g": wmean(grp["art_rog_g"], w),
                "idl_fuel_gal": wmean(grp["idl_fuel_gal"], w),
                "idl_co2_g": wmean(grp["idl_co2_g"], w),
                "idl_nox_g": wmean(grp["idl_nox_g"], w),
                "idl_rog_g": wmean(grp["idl_rog_g"], w),
                "hwy_co2_ratio_vs_outlet": hwy_co2 / outlet_co2_g,
                "hwy_nox_ratio_vs_outlet": hwy_nox / outlet_nox_g,
            }
        )
    return pd.DataFrame(rows).sort_values("model_year")


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    assumptions = load_assumptions()
    fleet = pd.read_csv(FLEET_CSV)

    baseline = extract_ca_ldv_inventory_baseline(assumptions)
    pd.DataFrame([baseline]).to_csv(TABLES_DIR / "si_ca_ldv_inventory_baseline_2026.csv", index=False)

    cells = compute_per_event_cells(fleet, assumptions)
    cells.to_csv(PROCESSED_DIR / "emfac_per_event_cells_2026.csv", index=False)

    t1 = summarize_per_event(cells, assumptions)
    t1_excl1981 = summarize_per_event(cells[cells["model_year"] >= 1982], assumptions)

    outlet_co2_g = float(t1.loc[t1["pathway_code"] == "outlet", "co2_g_mean"].iloc[0])
    outlet_nox_g = float(t1.loc[t1["pathway_code"] == "outlet", "nox_g_mean"].iloc[0])

    t2 = summarize_cohorts_and_categories(cells, outlet_co2_g, outlet_nox_g)
    t3 = compute_statewide_annual_bounds(t1, t1_excl1981, baseline, assumptions)
    si_sens = compute_sensitivity_tables(cells, assumptions, outlet_co2_g)
    si_my = compute_model_year_profile(cells, outlet_co2_g, outlet_nox_g)

    t1.to_csv(TABLES_DIR / "table1_per_event_summary.csv", index=False)
    t2.to_csv(TABLES_DIR / "table2_cohort_category_breakdown.csv", index=False)
    t3.to_csv(TABLES_DIR / "table3_statewide_annual_bounds.csv", index=False)
    si_sens.to_csv(TABLES_DIR / "si_sensitivity_idle_and_starts.csv", index=False)
    si_my.to_csv(TABLES_DIR / "si_model_year_profile.csv", index=False)

    print("=== 2026 CA LDV (LDA+LDT1+LDT2 Gas+Diesel) ANNUAL BASELINE (METRIC) ===")
    for k, v in baseline.items():
        print(f"  {k}: {v:,.3f}")

    print("\n=== TABLE 1 (REFINED): MEDIAN & MEAN RATIOS, OUTLET ROG = NaN ===")
    cols1 = [
        "pathway_code",
        "fuel_gal_mean",
        "co2_g_mean",
        "co2_ratio_vs_outlet_mean",
        "nox_g_mean",
        "nox_g_median",
        "nox_ratio_vs_outlet_mean",
        "nox_ratio_vs_outlet_median",
        "rog_g_mean",
        "rog_g_median",
    ]
    print(t1[cols1].to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

    print("\n=== COHORT COLD-START SHARES (MY 2017-2026 vs MY 1982-2016 vs FULL FLEET) ===")
    key_groups = [
        "All CA LDV ICE (MY 1981-2026)",
        "Excl. MY 1981 Pre-Catalyst Bin (MY 1982-2026)",
        "Aging ICE >=10 yrs, Excl. MY 1981 (MY 1982-2016)",
        "Newer ICE <10 yrs (MY 2017-2026)",
    ]
    t2_k = t2[t2["group"].isin(key_groups)]
    print(
        t2_k[
            [
                "group",
                "pathway",
                "co2_g",
                "nox_g",
                "rog_g",
                "cold_start_co2_share_pct",
                "cold_start_nox_share_pct",
                "cold_start_rog_share_pct",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:,.2f}")
    )

    print("\n=== TABLE 3 (PRIMARY AFDC 12.53%, METRIC UNITS + % OF CA LDV BASELINE) ===")
    t3_pri = t3[t3["scaling_basis"].str.startswith("Primary")]
    cols3 = [
        "unchained_share",
        "pathway_code",
        "annual_vmt_million_mi",
        "pct_of_ca_ldv_vmt",
        "annual_fuel_million_gal",
        "annual_co2_gross_mt",
        "annual_co2_net_vs_outlet_mt",
        "pct_of_ca_ldv_co2",
        "annual_nox_gross_kg",
        "pct_of_ca_ldv_nox",
        "annual_rog_gross_kg",
        "pct_of_ca_ldv_rog_totex",
    ]
    print(t3_pri[cols3].to_string(index=False, float_format=lambda x: f"{x:,.5f}"))

    print("\n=== TABLE 3 (SI SENSITIVITY: AFDC 12.53%, EXCL. MY 1981) ===")
    t3_ex = t3[t3["scaling_basis"].str.contains("Excl. MY 1981")]
    print(
        t3_ex[
            [
                "unchained_share",
                "pathway_code",
                "annual_co2_gross_mt",
                "annual_nox_gross_kg",
                "pct_of_ca_ldv_nox",
                "annual_rog_gross_kg",
                "pct_of_ca_ldv_rog_totex",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:,.4f}")
    )


if __name__ == "__main__":
    main()
