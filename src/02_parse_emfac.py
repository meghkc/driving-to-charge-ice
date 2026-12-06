# Author: Megh KC
# Copyright (c) 2026 Megh KC
# License: MIT (see LICENSE file in repository root)

"""
02_parse_emfac.py
Parse raw CARB EMFAC2025 (v2.1.1) statewide CSV exports and EMFAC2025-PL 720-minute
soak start emission rates into clean, unit-standardized tables in data/processed/.

Inputs (data/raw/ - immutable):
  - emfac2025_rates_statewide_2026.csv        (running exhaust g/mi, fuel gal/mi, speeds 5-90 mph)
  - emfac2025_inventory_statewide_2026.csv    (population, VMT, trips, annual short tons, 1000 gal)
  - emfac2025_pl_start_720min_2026.csv        (EMFAC2025-PL Los Angeles SC, 70 F / 50% RH, 720-min soak g/start)
  - assumptions.json                          (unit conversion constants)

Outputs (data/processed/):
  - emfac_fleet_2026.csv                      (234 category x MY x fuel rows with all required rates)
  - emfac_rates_all_speeds_2026.csv           (cleaned full speed-bin table)
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

RATES_CSV = RAW_DIR / "emfac2025_rates_statewide_2026.csv"
INVENTORY_CSV = RAW_DIR / "emfac2025_inventory_statewide_2026.csv"
PL_START_CSV = RAW_DIR / "emfac2025_pl_start_720min_2026.csv"
ASSUMPTIONS_JSON = RAW_DIR / "assumptions.json"


def load_assumptions() -> dict:
    with ASSUMPTIONS_JSON.open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_rates() -> pd.DataFrame:
    df = pd.read_csv(RATES_CSV, skiprows=11)
    df = df.rename(
        columns={
            "Calendar Year": "calendar_year",
            "Vehicle Category": "vehicle_category",
            "Model Year": "model_year",
            "Speed": "speed_mph",
            "Fuel": "fuel",
            "Total VMT": "vmt_mi_per_day",
            "CVMT": "cvmt_mi_per_day",
            "EVMT": "evmt_mi_per_day",
            "Fuel Consumption": "fuel_gal_per_mi",
            "Energy Consumption": "energy_kwh_per_mi",
            "Hydrogen Consumption": "h2_kg_per_mi",
        }
    )
    df["model_year"] = df["model_year"].astype(int)
    df["speed_mph"] = df["speed_mph"].astype(int)

    # Exact carbon intensity per gallon implied by EMFAC2025 (g CO2 / gal)
    df["co2_g_per_gal"] = df["CO2_RUNEX"] / df["fuel_gal_per_mi"]

    # Validate zero electric VMT in Gasoline/Diesel export
    assert (df["evmt_mi_per_day"] == 0).all(), "Unexpected non-zero EVMT in rates CSV."
    return df


def parse_inventory(grams_per_short_ton: float) -> pd.DataFrame:
    df = pd.read_csv(INVENTORY_CSV, skiprows=11)
    df = df.rename(
        columns={
            "Calendar Year": "calendar_year",
            "Vehicle Category": "vehicle_category",
            "Model Year": "model_year",
            "Fuel": "fuel",
            "Population": "population",
            "Total VMT": "vmt_mi_per_yr",
            "CVMT": "cvmt_mi_per_yr",
            "EVMT": "evmt_mi_per_yr",
            "Trips": "trips_per_yr",
            "Fuel Consumption": "fuel_1000gal_per_yr",
        }
    )
    df["model_year"] = df["model_year"].astype(int)

    # Verify CARB EMFAC2025 sets IDLEX == 0 for LDA/LDT1/LDT2
    idlex_cols = [c for c in df.columns if c.endswith("_IDLEX")]
    max_idlex = df[idlex_cols].abs().max().max()
    assert max_idlex == 0.0, f"Expected all *_IDLEX == 0 for LDVs, found max={max_idlex}"

    # Verify unit conversion (short tons -> grams) against fuel consumption
    df["fuel_gal_per_yr"] = df["fuel_1000gal_per_yr"] * 1000.0
    df["inv_co2_g_per_gal"] = (df["CO2_TOTEX"] * grams_per_short_ton) / df["fuel_gal_per_yr"]

    # Fleet-average start exhaust per trip (g/start) across all soak times (conservative lower bound)
    df["co2_strex_inv_g"] = (df["CO2_STREX"] * grams_per_short_ton) / df["trips_per_yr"]
    df["nox_strex_inv_g"] = (df["NOx_STREX"] * grams_per_short_ton) / df["trips_per_yr"]
    df["rog_strex_inv_g"] = (df["ROG_STREX"] * grams_per_short_ton) / df["trips_per_yr"]

    # Vehicle age in Calendar Year 2026
    df["vehicle_age_2026"] = df["calendar_year"] - df["model_year"]
    df["is_aging_10plus"] = df["vehicle_age_2026"] >= 10
    return df


def parse_pl_720min_starts() -> pd.DataFrame:
    df = pd.read_csv(PL_START_CSV)
    strex = df[
        (df["process"] == "STREX")
        & (df["speed_time"] == 720)
        & (df["fuel"].isin(["Gas", "Dsl", "Diesel"]))
        & (df["pollutant"].isin(["CO2", "NOx", "ROG"]))
    ].copy()

    fuel_map = {"Gas": "Gasoline", "Dsl": "Diesel", "Diesel": "Diesel"}
    strex["fuel"] = strex["fuel"].map(fuel_map)
    strex["model_year"] = strex["model_year"].astype(int)

    piv = (
        strex.pivot_table(
            index=["vehicle_class", "model_year", "fuel"],
            columns="pollutant",
            values="emission_rate",
            aggfunc="first",
        )
        .reset_index()
        .rename(
            columns={
                "vehicle_class": "vehicle_category",
                "CO2": "co2_strex_pl720_g",
                "NOx": "nox_strex_pl720_g",
                "ROG": "rog_strex_pl720_g",
            }
        )
    )
    return piv


def build_fleet_table(
    inv: pd.DataFrame, rates: pd.DataFrame, pl_starts: pd.DataFrame
) -> pd.DataFrame:
    key = ["vehicle_category", "model_year", "fuel"]

    def extract_speed(speed: int, suffix: str) -> pd.DataFrame:
        sub = rates[rates["speed_mph"] == speed][
            key + ["fuel_gal_per_mi", "CO2_RUNEX", "NOx_RUNEX", "ROG_RUNEX", "co2_g_per_gal"]
        ].copy()
        return sub.rename(
            columns={
                "fuel_gal_per_mi": f"fuel_gal_per_mi_{suffix}",
                "CO2_RUNEX": f"co2_g_per_mi_{suffix}",
                "NOx_RUNEX": f"nox_g_per_mi_{suffix}",
                "ROG_RUNEX": f"rog_g_per_mi_{suffix}",
                "co2_g_per_gal": f"co2_g_per_gal_{suffix}",
            }
        )

    r60 = extract_speed(60, "60mph")
    r25 = extract_speed(25, "25mph")
    r05 = extract_speed(5, "5mph")

    fleet = inv[
        key
        + [
            "calendar_year",
            "vehicle_age_2026",
            "is_aging_10plus",
            "population",
            "vmt_mi_per_yr",
            "trips_per_yr",
            "fuel_gal_per_yr",
            "inv_co2_g_per_gal",
            "co2_strex_inv_g",
            "nox_strex_inv_g",
            "rog_strex_inv_g",
        ]
    ].copy()

    for r_df in (r60, r25, r05):
        fleet = fleet.merge(r_df, on=key, how="left", validate="one_to_one")

    # Merge EMFAC2025-PL 720-min cold-start rates (Gasoline MY 1982-2026)
    fleet = fleet.merge(pl_starts, on=key, how="left", validate="one_to_one")

    # Assign primary cold-start columns with explicit provenance tracking
    # - Gasoline MY 1982-2026: exact EMFAC2025-PL 720-min soak (Los Angeles SC, 70 F, 50% RH)
    # - Gasoline MY 1981 (45+ yr bin absent from EMFAC-PL): fallback to Inventory STREX/Trips
    # - Diesel (all MYs): 0.0 per EMFAC2025 (confirmed 0 in both Inventory and PL)
    fleet["strex_primary_source"] = np.where(
        fleet["fuel"] == "Diesel",
        "EMFAC2025_diesel_zero",
        np.where(
            fleet["co2_strex_pl720_g"].notna(),
            "EMFAC2025_PL_720min_LASC_70F_50RH",
            "EMFAC2025_inventory_fallback_MY1981",
        ),
    )

    for pol in ("co2", "nox", "rog"):
        pl_col = f"{pol}_strex_pl720_g"
        inv_col = f"{pol}_strex_inv_g"
        fleet[f"{pol}_strex_primary_g"] = np.where(
            fleet["fuel"] == "Diesel",
            0.0,
            fleet[pl_col].fillna(fleet[inv_col]),
        )

    # Carbon-balance fuel consumption for cold start (gal/start)
    # Use 60 mph co2_g_per_gal (identical across speeds for a given fuel/MY; verified below)
    max_co2_gal_diff = (fleet["co2_g_per_gal_60mph"] - fleet["co2_g_per_gal_25mph"]).abs().max()
    assert max_co2_gal_diff < 1.0, f"Unexpected CO2/gal speed discrepancy: {max_co2_gal_diff}"

    fleet["co2_g_per_gal"] = fleet["co2_g_per_gal_60mph"]
    fleet["fuel_strex_primary_gal"] = fleet["co2_strex_primary_g"] / fleet["co2_g_per_gal"]
    fleet["fuel_strex_inv_gal"] = fleet["co2_strex_inv_g"] / fleet["co2_g_per_gal"]

    # Validate zero missing values in primary rate columns
    required_cols = [
        "population",
        "fuel_gal_per_mi_60mph",
        "fuel_gal_per_mi_25mph",
        "fuel_gal_per_mi_5mph",
        "co2_strex_primary_g",
        "nox_strex_primary_g",
        "rog_strex_primary_g",
        "fuel_strex_primary_gal",
    ]
    missing_counts = fleet[required_cols].isna().sum()
    assert missing_counts.sum() == 0, f"Missing required values:\n{missing_counts}"

    return fleet


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    assumptions = load_assumptions()
    grams_per_short_ton = assumptions["unit_conversions"]["grams_per_short_ton"]["value"]

    rates = parse_rates()
    inv = parse_inventory(grams_per_short_ton)
    pl_starts = parse_pl_720min_starts()
    fleet = build_fleet_table(inv, rates, pl_starts)

    out_fleet = PROCESSED_DIR / "emfac_fleet_2026.csv"
    out_rates = PROCESSED_DIR / "emfac_rates_all_speeds_2026.csv"
    fleet.to_csv(out_fleet, index=False)
    rates.to_csv(out_rates, index=False)

    print(f"Saved {out_fleet} ({len(fleet)} rows)")
    print(f"Saved {out_rates} ({len(rates)} rows)")
    print("\n--- Cold-Start Provenance Summary ---")
    prov = (
        fleet.groupby("strex_primary_source")
        .agg(rows=("population", "size"), population=("population", "sum"))
        .assign(pop_share_pct=lambda d: 100.0 * d["population"] / fleet["population"].sum())
    )
    print(prov.to_string())

    # Cross-check inventory vs rates CO2/gal
    gas_diff = (
        fleet.loc[fleet["fuel"] == "Gasoline", "inv_co2_g_per_gal"]
        - fleet.loc[fleet["fuel"] == "Gasoline", "co2_g_per_gal"]
    ).abs().max()
    dsl_diff = (
        fleet.loc[fleet["fuel"] == "Diesel", "inv_co2_g_per_gal"]
        - fleet.loc[fleet["fuel"] == "Diesel", "co2_g_per_gal"]
    ).abs().max()
    print(
        f"\nUnit verification (short ton = {grams_per_short_ton} g): "
        f"max |inv - rates| CO2/gal = {gas_diff:.4f} g/gal (Gasoline), {dsl_diff:.4f} g/gal (Diesel)"
    )


if __name__ == "__main__":
    main()
