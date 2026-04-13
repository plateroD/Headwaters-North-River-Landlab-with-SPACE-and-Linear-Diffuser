"""
HeadWatersNorthRiver_v2_SPACE.py
=================================
HCNR Landlab v2 — replaces DepthSlopeProductErosion + OverlandFlow with:
    FlowDirectorD8 → FlowAccumulator → SpaceLargeScaleEroder (channel erosion/deposition)
                                     + LinearDiffuser            (hillslope creep)

Key improvements over v1:
  - FlowAccumulator provides upstream drainage area → realistic discharge at each node
  - SPACE handles coupled erosion AND deposition → produces genuine SDR
  - Annual R-factor ip-scaling preserved from patch
  - All sections (0)–(6) unchanged from v1 — only (7) onward is rewritten

Sections rewritten:
  (7)  Component initialization
  (8)  Daily loop — now annual: SPACE runs on annual discharge/precip signal
  (8b) Annual CSV + WaTEM comparison (unchanged structure)
  (9)  Final GeoTIFFs (unchanged)
  (10) Watershed summary (unchanged)
"""

# ============================================================
# KEEP ALL OF SECTIONS (0)–(6) FROM v1 UNCHANGED
# Add these new imports at the top of your notebook alongside existing ones:
# ============================================================
import os, sys, time, json, logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling, transform_bounds
from pyproj import CRS as PJCRS, Transformer

import matplotlib.pyplot as plt
from tqdm import trange

from landlab import RasterModelGrid
from landlab.components import OverlandFlow, LinearDiffuser, DepthSlopeProductErosion
from landlab.grid.mappers import map_link_vector_components_to_node
from landlab import RasterModelGrid
from landlab.components import (
    FlowDirectorD8,
    FlowAccumulator,
    SpaceLargeScaleEroder,
    LinearDiffuser,
)


# ────────────────────────────────────────────────────────────────────
# (0) USER INPUTS
# ────────────────────────────────────────────────────────────────────

START = "2008-01-01"
END   = "2009-12-31"

# CLIGEN .cli file (full CLIGEN output with stmdur, tp, ip per day)
# Use the raw .cli file from your CLIGEN/GeoWEPP run — NOT the simplified CSV
CLIGEN_PATH = r"T:\IA-Erosion_Model_Validation\Cli\Greenfield.cli"
# ============================================================
# CHANGE 1 — Add to section (0) USER INPUTS
# Place this block directly after the CLIGEN_PATH line
# ============================================================

# R-factor CSV (keep from patch — same as before)
RFACTOR_CSV_PATH = r"T:\IA-Erosion_Model_Validation\Daryl_RFactor\HeadWatersNorthRiver.csv"
RFACTOR_COL      = "rfactor_MJ_ha-1_mm"
RFACTOR_YEAR_COL = "year"

# ── SPACE parameters (SpaceLargeScaleEroder) ──
# K_sed: erodibility of sediment (m^(1-m) yr^-1) — tune to match WaTEM mean erosion
# K_br:  erodibility of bedrock  (m^(1-m) yr^-1) — set equal to K_sed for soft Iowa soils
# F_f:   fraction of sediment that is fine (leaves as wash load, contributes to export)
#        0.0 = all bedload (no wash export); 1.0 = all fine (maximum export)
#        ~0.5 is a reasonable starting point for Iowa silt loam
# phi:   sediment porosity (dimensionless) — 0.3–0.5 typical
# H_star: bedrock roughness length scale (m) — 0.1 m typical for soil-mantled hillslopes
# v_s:   settling velocity of sediment (m/yr) — lower = more mobile, higher SDR
#        for silt: ~500–2000 m/yr; for sand: ~10000+ m/yr
# m_sp, n_sp: stream power exponents — standard SPACE defaults are 0.5, 1.0
# threshold_shear_stress: (Pa) — set 0.0 to always erode (tune up if over-erosion)

# Iowa soil-mantled, no bedrock uplift context
SPACE_K_SED   = 1e-3   # lower than before — Iowa silt loam, not hard bedrock
SPACE_K_BR    = 1.0e-8   # effectively zero bedrock erosion — it's all soil
SPACE_F_F     = 0.6      # Iowa silt loam — majority fine fraction exits as wash load
SPACE_PHI     = 0.35     # typical Iowa agricultural soil porosity
SPACE_H_STAR  = 0.1      # 10cm roughness length — consistent with Kwang et al. plow depth
SPACE_V_S     = 0.001   # essentially treat everything as wash load      # m/yr — low settling velocity for fine silt, raises SDR
SPACE_M_SP    = 0.5
SPACE_N_SP    = 1.0
SPACE_SP_CRIT = 0.0

# Annual discharge proxy: convert annual precip (mm) to mean annual discharge (m³/s)
# Q = (precip_m * area_m2 * runoff_fraction) / seconds_per_year
# runoff_fraction for Iowa agricultural watersheds ~ 0.25–0.35
RUNOFF_FRACTION = 0.30

# ────────────────────────────────────────────────────────────────────
# LOAD R-FACTOR SCALING (same as patch — place after CLIGEN load)
# ────────────────────────────────────────────────────────────────────

import pandas as pd  # already imported

if RFACTOR_CSV_PATH is not None:
    _rf_df   = pd.read_csv(RFACTOR_CSV_PATH)
    _rf_df[RFACTOR_YEAR_COL] = _rf_df[RFACTOR_YEAR_COL].astype(int)
    _rf_mean = float(_rf_df[RFACTOR_COL].mean())
    rfactor_scale = {
        int(row[RFACTOR_YEAR_COL]): float(row[RFACTOR_COL]) / _rf_mean
        for _, row in _rf_df.iterrows()
    }
    print(f"\n[R-FACTOR] Loaded {len(rfactor_scale)} annual R-factors")
    print(f"           Long-term mean R = {_rf_mean:.1f}")
    print(f"           Scale range: {min(rfactor_scale.values()):.3f} "
          f"({min(rfactor_scale, key=rfactor_scale.get)}) → "
          f"{max(rfactor_scale.values()):.3f} "
          f"({max(rfactor_scale, key=rfactor_scale.get)})")
else:
    rfactor_scale = {}

# ────────────────────────────────────────────────────────────────────
# LOAD R-FACTOR SCALING (same as patch — place after CLIGEN load)
# ────────────────────────────────────────────────────────────────────

import pandas as pd  # already imported

if RFACTOR_CSV_PATH is not None:
    _rf_df   = pd.read_csv(RFACTOR_CSV_PATH)
    _rf_df[RFACTOR_YEAR_COL] = _rf_df[RFACTOR_YEAR_COL].astype(int)
    _rf_mean = float(_rf_df[RFACTOR_COL].mean())
    rfactor_scale = {
        int(row[RFACTOR_YEAR_COL]): float(row[RFACTOR_COL]) / _rf_mean
        for _, row in _rf_df.iterrows()
    }
    print(f"\n[R-FACTOR] Loaded {len(rfactor_scale)} annual R-factors")
    print(f"           Long-term mean R = {_rf_mean:.1f}")
    print(f"           Scale range: {min(rfactor_scale.values()):.3f} "
          f"({min(rfactor_scale, key=rfactor_scale.get)}) → "
          f"{max(rfactor_scale.values()):.3f} "
          f"({max(rfactor_scale, key=rfactor_scale.get)})")
else:
    rfactor_scale = {}
    
# DEM + DEP tillage raster (DEP band 2 = tillage class)
DEM_PATH = r"T:\IA-Erosion_Model_Validation\Landlab Runs\Headwaters_North_River\10mDEM.tif"
DEP_PATH = r"T:\IA-Erosion_Model_Validation\Landlab Runs\Headwaters_North_River\DEP_2_band.tif"

# Outputs
OUT_DIR = r"T:\IA-Erosion_Model_Validation\Headwaters_North_River\Landlab_CLIGEN_RunOutputs"
TIFF_COMPRESSION = "LZW"

# Outlet node id (None = auto-detect lowest valid edge)
OUTLET_NODE: Optional[int] = None

# Tillage classes → diffusivity (m²/yr)
TILLAGE_TO_D_YR = {1: 0.00025, 2: 0.025, 3: 0.25, 4: 0.35}
D_NATURAL_M2_YR = 0.001

# Bulk density for volume→mass
BULK_DENSITY_KG_M3 = 1350.0

# Hydrology + storm handling
MANNING_N = 0.035
RAIN_SKIP_MM = 1.0

# Storm handling — now driven per-day from CLIGEN .cli columns (stmdur, tp, ip)
# stmdur = storm duration (h), tp = time-to-peak fraction, ip = peak/avg intensity ratio
# These come directly from the .cli file, matching what GeoWEPP/WEPP uses.
STORM_DUR_MIN_H  = 0.1      # floor: if CLIGEN dur < this, treat as 6-min burst
STORM_DUR_MAX_H  = 12.0     # ceiling: cap unrealistically long durations
USE_PEAKED_HYETOGRAPH = True  # True = triangular peak using ip/tp (GeoWEPP-consistent)
                               # False = flat top-hat (legacy behavior)
STORM_MAX_DT_S   = 900.0        # cap dt during storm
DRAIN_MAX_DT_S   = 1800.0       # cap dt during post-storm drainage
DRAIN_STOP_DEPTH_M = 1e-4       # stop draining loop if max water depth < this (m)

RESET_SURFACE_WATER_EACH_DAY = True  # keeps days independent (recommended with daily forcing)

# DepthSlopeProductErosion parameters (tune these!)
K_E = 8e-6     # (m/s)/Pa  ~ order of 1e-6 to 1e-5 in examples
TAU_CRIT = 5.0     # Pa (threshold); try 0–10
A_EXP = 1.0        # exponent on shear stress
FLUID_DENSITY = 1000.0  # kg/m^3
G = 9.81           # m/s^2

# Uplift (optional)
UPLIFT_M_PER_YR = 0.0

# Output controls
WRITE_ANNUAL_BUDGETS = True
WRITE_WATEM_COMPARISON = True

STATUS_EVERY_DAYS = 30
SHOW_PLOTS = False
SAVE_PLOTS = True


# ────────────────────────────────────────────────────────────────────
# (1) CONSTANTS + HELPERS
# ────────────────────────────────────────────────────────────────────

SEC_PER_DAY  = 86400.0
SEC_PER_YEAR = 365.25 * SEC_PER_DAY
INTERNAL_NODATA = -9999.0

RUN_TIMESTAMP = time.strftime("%Y-%m-%d_%H-%M-%S_UTC", time.gmtime())
RUN_TAG = f"HCNR_CLIGEN_DSPe_Storm_{RUN_TIMESTAMP}"

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def to_landlab(arr2d: np.ndarray) -> np.ndarray:
    """Rasterio north-up (row0 top) -> Landlab (row0 bottom)."""
    return np.flipud(arr2d)

def to_raster(arr2d_ll: np.ndarray) -> np.ndarray:
    """Landlab (row0 bottom) -> Rasterio north-up (row0 top)."""
    return np.flipud(arr2d_ll)

def write_tif(path: str, array2d: np.ndarray, dtype: str, crs, transform, nodata):
    profile = dict(
        driver="GTiff",
        height=array2d.shape[0],
        width=array2d.shape[1],
        count=1,
        dtype=dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
    )
    if TIFF_COMPRESSION:
        profile["compress"] = TIFF_COMPRESSION
    ensure_dir(os.path.dirname(path) or ".")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array2d.astype(dtype), 1)

def read_cligen_cli(path: str, start: str, end: str):
    """
    Parse a CLIGEN .cli output file (fixed-width, 13 columns per day).

    Columns (0-indexed after the 14-line header):
      da  mo  year  prcp(mm)  dur(h)  tp(-)  ip(-)  tmax  tmin  rad  w-vl  w-dir  tdew

    Returns
    -------
    idx          : pd.DatetimeIndex  (daily, start→end)
    precip_mm    : np.ndarray float32
    storm_dur_h  : np.ndarray float32  (CLIGEN storm duration, hours)
    timep        : np.ndarray float32  (time-to-peak as fraction of duration)
    ip           : np.ndarray float32  (peak / average intensity ratio)
    """
    rows = []
    header_done = False
    header_lines = 0

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not header_done:
                # data lines start with an integer day field; header has >=14 lines
                # The column-header line contains "da" and "mo"
                if line.startswith("da") or line.startswith(" da"):
                    header_lines += 2   # skip this line + units line
                    header_done = True
                    continue
                header_lines += 1
                continue
            if header_lines > 0:          # skip units line
                header_lines -= 1
                continue
            if not line:
                continue
            parts = line.split()
            if len(parts) < 7:
                continue
            try:
                da, mo, yr = int(parts[0]), int(parts[1]), int(parts[2])
                prcp  = float(parts[3])
                dur   = float(parts[4])
                tp    = float(parts[5])
                ip_   = float(parts[6])
                rows.append((da, mo, yr, prcp, dur, tp, ip_))
            except ValueError:
                continue

    if not rows:
        raise ValueError(f"No data rows parsed from CLIGEN CLI file: {path}")

    df = pd.DataFrame(rows, columns=["da","mo","year","prcp","dur","tp","ip"])
    df["date"] = pd.to_datetime(df[["year","mo","da"]].rename(
        columns={"year":"year","mo":"month","da":"day"}))
    df = df.drop_duplicates(subset=["date"]).sort_values("date").set_index("date")

    idx = pd.date_range(start, end, freq="D")
    df  = df.reindex(idx)

    # fill missing days as dry
    df["prcp"] = df["prcp"].fillna(0.0).clip(lower=0.0)
    df["dur"]  = df["dur"].fillna(0.0).clip(lower=0.0)
    df["tp"]   = df["tp"].fillna(0.5).clip(lower=0.0, upper=1.0)
    df["ip"]   = df["ip"].fillna(1.0).clip(lower=1.0)

    return (idx,
            df["prcp"].to_numpy(dtype="float32"),
            df["dur"].to_numpy(dtype="float32"),
            df["tp"].to_numpy(dtype="float32"),
            df["ip"].to_numpy(dtype="float32"))


def build_hyetograph_steps(precip_mm: float, dur_h: float, tp: float, ip: float,
                            dt_s: float, use_peaked: bool = True):
    """
    Build a list of (duration_s, rain_flux_m/s) tuples representing the
    storm hyetograph, discretised into steps of at most dt_s seconds.

    If use_peaked=True: triangular double-ramp hyetograph consistent with
    CLIGEN/WEPP.  Rising limb goes from 0 to peak at tp*dur, falling limb
    from peak to 0 at end of storm.  Peak intensity = ip * avg_intensity.
    Volume is conserved exactly.

    If use_peaked=False: flat top-hat (legacy).
    """
    storm_s = dur_h * 3600.0
    if storm_s <= 0 or precip_mm <= 0:
        return []

    avg_flux = (precip_mm * 1e-3) / storm_s   # m/s average

    if not use_peaked or ip <= 1.0 or tp <= 0.0 or tp >= 1.0:
        # flat: one segment
        n = max(1, int(np.ceil(storm_s / dt_s)))
        seg = storm_s / n
        return [(seg, avg_flux)] * n

    # Triangular hyetograph
    # peak_flux such that area under triangle = precip_mm/1000 m
    # Triangle: rises linearly 0→peak over [0, tp*dur], falls linearly peak→0 over [tp*dur, dur]
    # Area = 0.5 * peak * tp*dur + 0.5 * peak * (1-tp)*dur = 0.5 * peak * dur
    # So peak = 2 * precip_m / dur_s   ... but that ignores ip.
    # CLIGEN definition: ip = peak_intensity / avg_intensity
    # => peak_flux = ip * avg_flux
    # We then rescale so the total volume is preserved exactly.
    peak_flux  = ip * avg_flux
    tp_s       = tp  * storm_s
    tail_s     = (1.0 - tp) * storm_s
    # verify area: 0.5*peak*tp_s + 0.5*peak*tail_s = 0.5*peak*storm_s
    # target area (m): precip_mm*1e-3
    # actual area with this peak: 0.5 * peak_flux * storm_s
    # scale factor to conserve volume:
    scale = (precip_mm * 1e-3) / (0.5 * peak_flux * storm_s)
    peak_flux *= scale   # adjusted peak that conserves volume

    steps = []
    # rising limb: intensity linearly from 0 to peak_flux over tp_s
    t = 0.0
    while t < tp_s - 1e-6:
        seg = min(dt_s, tp_s - t)
        t_mid = t + seg / 2.0
        flux  = peak_flux * (t_mid / tp_s)
        steps.append((seg, max(flux, 0.0)))
        t += seg
    # falling limb: intensity linearly from peak_flux to 0 over tail_s
    t = 0.0
    while t < tail_s - 1e-6:
        seg = min(dt_s, tail_s - t)
        t_mid = t + seg / 2.0
        flux  = peak_flux * (1.0 - t_mid / tail_s)
        steps.append((seg, max(flux, 0.0)))
        t += seg
    return steps


def find_lowest_valid_edge_cell(dem_ll: np.ndarray, mask_ll: np.ndarray) -> Tuple[int, int]:
    rows, cols = dem_ll.shape
    edge = np.zeros((rows, cols), dtype=bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    edge_open = np.where(edge & (~mask_ll), dem_ll, np.nan)
    if not np.any(np.isfinite(edge_open)):
        raise ValueError(
            "Auto outlet detection failed: no valid cells on DEM edge.\n"
            "Fix: clip DEM so outlet touches edge, or set OUTLET_NODE manually."
        )
    r_ll, c_ll = np.unravel_index(np.nanargmin(edge_open), edge_open.shape)
    return int(r_ll), int(c_ll)

def outlet_lonlat_from_rowcol(dem_transform, dem_crs, rows, r_ll: int, c_ll: int):
    r_native = rows - 1 - r_ll
    c_native = c_ll
    x = dem_transform.c + (c_native + 0.5) * dem_transform.a
    y = dem_transform.f + (r_native + 0.5) * dem_transform.e
    wgs84 = PJCRS.from_epsg(4326)
    xf = Transformer.from_crs(PJCRS.from_user_input(dem_crs), wgs84, always_xy=True)
    lon, lat = xf.transform(x, y)
    return (r_native, c_native, x, y, lon, lat)

def save_outlet_geojson(path: str, lon: float, lat: float):
    gj = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {"run_tag": RUN_TAG, "note": "Outlet point"},
            "geometry": {"type": "Point", "coordinates": [lon, lat]}
        }]
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(gj, f)

def save_qa_plots(dem_native, mask_native, dates, precip_mm,
                  outlet_row_native, outlet_col_native, out_dir):
    ensure_dir(out_dir)
    dem_png  = os.path.join(out_dir, f"{RUN_TAG}_QA_DEM_outlet.png")
    rain_png = os.path.join(out_dir, f"{RUN_TAG}_QA_rain_timeseries.png")

    if SAVE_PLOTS:
        fig, ax = plt.subplots(figsize=(11, 9))
        dem_plot = np.where(mask_native, np.nan, dem_native)
        im = ax.imshow(dem_plot, cmap="terrain", origin="upper")
        ax.scatter(outlet_col_native, outlet_row_native,
                   s=220, marker="*", edgecolors="white", linewidths=2)
        ax.set_title("DEM with outlet (north-up)")
        ax.set_xlabel("Column")
        ax.set_ylabel("Row (north-up)")
        plt.colorbar(im, ax=ax, label="Elevation (m)")
        ax.grid(True, alpha=0.25)
        plt.tight_layout()
        fig.savefig(dem_png, dpi=300, bbox_inches="tight")
        if SHOW_PLOTS:
            plt.show()
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(dates, precip_mm, lw=0.6)
        ax.set_title("Daily precipitation (CLIGEN CSV)")
        ax.set_xlabel("Date")
        ax.set_ylabel("Precipitation (mm/day)")
        ax.grid(True, alpha=0.25)
        plt.tight_layout()
        fig.savefig(rain_png, dpi=300, bbox_inches="tight")
        if SHOW_PLOTS:
            plt.show()
        plt.close(fig)

        print(f"✓ QA plots saved:\n   • DEM+outlet → {dem_png}\n   • Rain TS    → {rain_png}")

def slope_magnitude_at_node(grid: RasterModelGrid, elev_at_node: np.ndarray) -> np.ndarray:
    """
    Compute slope magnitude at nodes from an elevation-at-node array.

    Uses:
      - grid.calc_grad_at_link(elev)
      - map_link_vector_components_to_node
    """
    grad_at_link = grid.calc_grad_at_link(elev_at_node)
    grad_at_link[grid.status_at_link != grid.BC_LINK_IS_ACTIVE] = 0.0
    slp_x, slp_y = map_link_vector_components_to_node(grid, grad_at_link)
    return np.sqrt(slp_x * slp_x + slp_y * slp_y)

def compute_budget_from_dz_1d(dz_1d: np.ndarray, valid_idx_1d: np.ndarray,
                             cell_area_m2: float, bulk_density_kg_m3: float,
                             area_ha: float):
    dz = dz_1d[valid_idx_1d]
    vol_eroded = float(np.sum((-dz[dz < 0.0]) * cell_area_m2))
    vol_depos  = float(np.sum(( dz[dz > 0.0]) * cell_area_m2))
    vol_export = vol_eroded - vol_depos

    mass_eroded = vol_eroded * bulk_density_kg_m3
    mass_depos  = vol_depos  * bulk_density_kg_m3
    mass_export = vol_export * bulk_density_kg_m3

    erosion_t_ha = (mass_eroded / 1000.0) / area_ha if area_ha > 0 else np.nan
    depos_t_ha   = (mass_depos  / 1000.0) / area_ha if area_ha > 0 else np.nan
    export_t_ha  = (mass_export / 1000.0) / area_ha if area_ha > 0 else np.nan
    sdr = (100.0 * export_t_ha / erosion_t_ha) if (np.isfinite(erosion_t_ha) and erosion_t_ha > 0) else np.nan

    return {
        "vol_eroded_m3": vol_eroded,
        "vol_deposited_m3": vol_depos,
        "vol_export_m3": vol_export,
        "mass_eroded_kg": mass_eroded,
        "mass_deposited_kg": mass_depos,
        "mass_export_kg": mass_export,
        "erosion_t_ha": erosion_t_ha,
        "deposition_t_ha": depos_t_ha,
        "export_t_ha": export_t_ha,
        "sdr_pct": sdr
    }


# ────────────────────────────────────────────────────────────────────
# ────────────────────────────────────────────────────────────────────
# (2) LOAD CLIGEN CLIMATE  (from .cli file — full storm parameters)
# ────────────────────────────────────────────────────────────────────

ensure_dir(OUT_DIR)
print(f"Run tag: {RUN_TAG}")

dates, daily_precip_mm, daily_dur_h, daily_tp, daily_ip = read_cligen_cli(CLIGEN_PATH, START, END)
n_days   = len(daily_precip_mm)
wet_days = int((daily_precip_mm > 0).sum())
total_mm = float(daily_precip_mm.sum())

# Clamp storm durations to configured bounds
daily_dur_h = np.clip(daily_dur_h, 0.0, STORM_DUR_MAX_H).astype("float32")
daily_dur_h = np.where(
    (daily_precip_mm > 0) & (daily_dur_h < STORM_DUR_MIN_H),
    STORM_DUR_MIN_H,
    daily_dur_h,
).astype("float32")

print(f"\n[CLIGEN] Source : {CLIGEN_PATH}")
print(f"         Range  : {dates[0].date()} → {dates[-1].date()}  ({n_days} days)")
print(f"         Total  : {total_mm:.1f} mm over {wet_days} wet days")
wet_mask = daily_precip_mm > 0
if wet_mask.any():
    print(f"         Storm dur (h) : mean={daily_dur_h[wet_mask].mean():.2f}  "
          f"min={daily_dur_h[wet_mask].min():.2f}  max={daily_dur_h[wet_mask].max():.2f}")
    print(f"         ip (peak/avg) : mean={daily_ip[wet_mask].mean():.2f}  "
          f"min={daily_ip[wet_mask].min():.2f}  max={daily_ip[wet_mask].max():.2f}")
    print(f"         tp (time-to-peak frac): mean={daily_tp[wet_mask].mean():.2f}")
print(f"         Peaked hyetograph: {USE_PEAKED_HYETOGRAPH}")

# (3) LOAD DEM + BUILD GRID (orientation fixed)
# ────────────────────────────────────────────────────────────────────

with rasterio.open(DEM_PATH) as src:
    dem_native = src.read(1).astype("float64")
    dem_nodata = src.nodata
    dem_transform = src.transform
    dem_crs = src.crs
    dem_bounds = src.bounds

rows, cols = dem_native.shape
dx = float(dem_transform.a)
dy = float(abs(dem_transform.e))

mask_native = (dem_native == dem_nodata) if dem_nodata is not None else ~np.isfinite(dem_native)

dem_ll = to_landlab(dem_native)
mask_ll = to_landlab(mask_native)

print(f"\n[DEM]  Path: {DEM_PATH}")
print(f"      Shape: {(rows, cols)}  Resolution: {dx:.2f} m × {dy:.2f} m")
print(f"      CRS  : {dem_crs}")
print(f"      NoData: {dem_nodata}  masked pixels: {int(mask_native.sum())}")

try:
    wgs84 = PJCRS.from_epsg(4326)
    b_ll = transform_bounds(dem_crs, wgs84, dem_bounds.left, dem_bounds.bottom, dem_bounds.right, dem_bounds.top)
    print(f"      Bounds (WGS84): [{b_ll[0]:.6f}, {b_ll[1]:.6f}, {b_ll[2]:.6f}, {b_ll[3]:.6f}]")
except Exception as e:
    print(f"      Bounds QA skipped: {e}")

grid = RasterModelGrid((rows, cols), dx)

z = grid.add_field(
    "topographic__elevation",
    np.where(mask_ll, INTERNAL_NODATA, dem_ll).ravel(),
    at="node",
)

grid.status_at_node[grid.boundary_nodes] = grid.BC_NODE_IS_CLOSED
grid.status_at_node[mask_ll.ravel()] = grid.BC_NODE_IS_CLOSED

# Basin area for t/ha conversions (valid DEM pixels only)
valid_idx_1d = np.where((~mask_ll).ravel())[0]
n_valid = int(valid_idx_1d.size)
cell_area = float(dem_transform.a) * float(abs(dem_transform.e))
area_m2 = n_valid * cell_area
area_ha = area_m2 / 10000.0

print(f"\n[AREA] Valid cells: {n_valid:,d}")
print(f"       Cell area  : {cell_area:.3f} m²")
print(f"       Basin area : {area_ha:.3f} ha")


# ────────────────────────────────────────────────────────────────────
# (4) OUTLET
# ────────────────────────────────────────────────────────────────────

if OUTLET_NODE is None:
    r_ll, c_ll = find_lowest_valid_edge_cell(dem_ll, mask_ll)
    OUTLET_NODE = grid.grid_coords_to_node_id(r_ll, c_ll)
    outlet_mode = "auto_lowest_edge"
else:
    r_ll = int(OUTLET_NODE // cols)
    c_ll = int(OUTLET_NODE % cols)
    outlet_mode = "manual"

grid.status_at_node[OUTLET_NODE] = grid.BC_NODE_IS_FIXED_VALUE

r_native, c_native, x, y, lon, lat = outlet_lonlat_from_rowcol(dem_transform, dem_crs, rows, r_ll, c_ll)

print(f"\n[OUTLET] Mode: {outlet_mode}")
print(f"         Node id: {OUTLET_NODE}")
print(f"         WGS84 (lon,lat)=({lon:.6f}, {lat:.6f})")
print(f"         Elevation at outlet (m): {float(z[OUTLET_NODE]):.3f}")

out_geojson = os.path.join(OUT_DIR, f"{RUN_TAG}_outlet_point.geojson")
save_outlet_geojson(out_geojson, lon, lat)
print(f"✓ Wrote outlet GeoJSON → {out_geojson}")


# ────────────────────────────────────────────────────────────────────
# (5) LOAD TILLAGE + BUILD DIFFUSIVITY (LinearDiffuser)
# ────────────────────────────────────────────────────────────────────

print(f"\n[TILLAGE] Path: {DEP_PATH}")
with rasterio.open(DEP_PATH) as src:
    if src.count == 1:
        till_native = src.read(1)
        print("[TILLAGE] Using Band 1 (single-band)")
    else:
        till_native = src.read(2)
        print("[TILLAGE] Using Band 2 (multi-band)")

    till_crs = src.crs
    till_tfm = src.transform

    if (till_crs != dem_crs) or (till_tfm != dem_transform) or (src.width != cols) or (src.height != rows):
        print("         Reprojecting/resampling tillage raster to match DEM...")
        tmp = np.full((rows, cols), 0, dtype=till_native.dtype)
        reproject(
            source=till_native,
            destination=tmp,
            src_transform=till_tfm,
            src_crs=till_crs,
            dst_transform=dem_transform,
            dst_crs=dem_crs,
            resampling=Resampling.nearest,
        )
        till_native = tmp

tillage_ll = to_landlab(till_native)

D_map_yr = np.full((rows, cols), float(D_NATURAL_M2_YR), dtype="float64")
for cls, dval in TILLAGE_TO_D_YR.items():
    D_map_yr[tillage_ll == cls] = float(dval)

D_map_yr[mask_ll] = 0.0
D_map_s = D_map_yr / SEC_PER_YEAR

grid.add_field("linear_diffusivity", D_map_s.ravel(), at="node", clobber=True)

out_tillage_tif = os.path.join(OUT_DIR, f"{RUN_TAG}_TillageClass_resampled.tif")
out_Dyr_tif     = os.path.join(OUT_DIR, f"{RUN_TAG}_Diffusivity_m2yr.tif")
write_tif(out_tillage_tif, np.where(mask_native, 0, till_native).astype("int16"), "int16", dem_crs, dem_transform, 0)
write_tif(out_Dyr_tif, to_raster(D_map_yr).astype("float32"), "float32", dem_crs, dem_transform, np.nan)
print(f"✓ QA rasters saved:\n   • Tillage class → {out_tillage_tif}\n   • D (m²/yr)     → {out_Dyr_tif}")


# ────────────────────────────────────────────────────────────────────
# (6) QA PLOTS
# ────────────────────────────────────────────────────────────────────

save_qa_plots(dem_native, mask_native, dates, daily_precip_mm, r_native, c_native, OUT_DIR)





# ────────────────────────────────────────────────────────────────────
# (7) INITIALIZE FIELDS + COMPONENTS  [REPLACES v1 SECTION 7]
# ────────────────────────────────────────────────────────────────────

# Section 7 — replace component initialization block

from landlab.components import (
    FlowAccumulator,
    DepressionFinderAndRouter,
    Space,
    LinearDiffuser,
)

# Required fields
grid.add_zeros("soil__depth",          at="node", clobber=True)
grid.add_zeros("bedrock__elevation",   at="node", clobber=True)
grid.add_zeros("water__unit_flux_in",  at="node", clobber=True)

INITIAL_SOIL_DEPTH_M = 1.0
grid.at_node["soil__depth"][:] = np.where(
    np.isin(np.arange(grid.number_of_nodes), valid_idx_1d),
    INITIAL_SOIL_DEPTH_M, 0.0
)
grid.at_node["bedrock__elevation"][:] = z - grid.at_node["soil__depth"]

# Set outlet as watershed boundary condition (critical — doc uses this)
grid.set_watershed_boundary_condition_outlet_id(
    OUTLET_NODE,
    grid.at_node["topographic__elevation"],
    -9999.0
)

fr = FlowAccumulator(grid, flow_director="D8",
                     runoff_rate="water__unit_flux_in")
df = DepressionFinderAndRouter(grid)
diff = LinearDiffuser(grid, linear_diffusivity="linear_diffusivity")

space = Space(
    grid,
    K_sed=SPACE_K_SED,
    K_br=SPACE_K_BR,
    F_f=SPACE_F_F,
    phi=SPACE_PHI,
    H_star=SPACE_H_STAR,
    v_s=SPACE_V_S,
    m_sp=SPACE_M_SP,
    n_sp=SPACE_N_SP,
    sp_crit_sed=SPACE_SP_CRIT,
    sp_crit_br=SPACE_SP_CRIT,
    solver="adaptive",   # prevents instability on first run
)

print("\n[MODEL v2 — SPACE]")
print(f"  FlowDirectorD8 + FlowAccumulator")
print(f"  SpaceLargeScaleEroder:")
print(f"    K_sed={SPACE_K_SED:.2e}  K_br={SPACE_K_BR:.2e}")
print(f"    F_f={SPACE_F_F}  phi={SPACE_PHI}  H_star={SPACE_H_STAR}")
print(f"    v_s={SPACE_V_S} m/yr  m_sp={SPACE_M_SP}  n_sp={SPACE_N_SP}")
print(f"  LinearDiffuser: D map from DEP tillage")
print(f"  Runoff fraction: {RUNOFF_FRACTION}")
print(f"  R-factor ip-scaling: {'enabled' if rfactor_scale else 'disabled'}")
print(f"  {year}: outlet Q = {grid.at_node['surface_water__discharge'][OUTLET_NODE]:.3e} m³/s, "
      f"max Es = {space.Es[valid_idx_1d].max():.3e}, "
      f"outlet sediment outflux = {grid.at_node['sediment__outflux'][OUTLET_NODE]:.3e} m³/s")

# ────────────────────────────────────────────────────────────────────
# (8) ANNUAL SIMULATION LOOP  [REPLACES v1 SECTION 8]
#
# Design rationale:
#   SPACE is a steady-state-per-timestep model — it takes a dt (yr) and
#   a drainage area field, then computes erosion/deposition for that period.
#   Rather than sub-daily timesteps, we run it ONCE PER YEAR with:
#     - dt = 1.0 yr
#     - drainage area set from annual precip × runoff fraction × area
#     - R-factor scaling applied to effective discharge (via precip scaling)
#   LinearDiffuser still runs daily (unchanged dry-day behavior from v1).
#
#   This is appropriate because:
#     - SPACE needs accumulated upstream discharge, not local water depth
#     - Daily SPACE timesteps at 10m resolution would be numerically unstable
#     - Annual dt is standard in SPACE literature for decadal landscape runs
# ────────────────────────────────────────────────────────────────────

print("\n▶ Starting simulation (v2 — annual SPACE + daily diffusion)…\n")
t0 = time.time()

annual_rows   = []
z_year_start  = z.copy()

# Group daily CLIGEN data by year upfront for efficient annual lookup
dates_series   = pd.Series(dates)
precip_series  = pd.Series(daily_precip_mm, index=dates)
dur_series     = pd.Series(daily_dur_h,     index=dates)
ip_series      = pd.Series(daily_ip,        index=dates)
tp_series      = pd.Series(daily_tp,        index=dates)

unique_years = sorted(set(d.year for d in dates))

for year in unique_years:

    yr_mask  = np.array([d.year == year for d in dates])
    yr_dates = dates[yr_mask]

    yr_precip_mm = daily_precip_mm[yr_mask]
    yr_dur_h     = daily_dur_h[yr_mask]
    yr_ip        = daily_ip[yr_mask]
    yr_tp        = daily_tp[yr_mask]

    annual_precip_mm = float(yr_precip_mm.sum())
    wet_days_year    = int((yr_precip_mm > RAIN_SKIP_MM).sum())

    # ── (a) Daily diffusion loop (dry + wet days) ──────────────────
    # LinearDiffuser runs every day regardless of rain (unchanged from v1)
    for d_local in range(len(yr_dates)):
        precip_mm_day = float(yr_precip_mm[d_local])
        diff.run_one_step(SEC_PER_DAY)
        if UPLIFT_M_PER_YR > 0:
            z[grid.core_nodes] += (UPLIFT_M_PER_YR / SEC_PER_YEAR) * SEC_PER_DAY

   
 # ── (b) Annual SPACE step ──────────────────────────────────────
    r_scale   = rfactor_scale.get(year, 1.0)
    annual_runoff_m   = (annual_precip_mm * 1e-3) * r_scale * RUNOFF_FRACTION
    mean_Q_m3s        = annual_runoff_m * area_m2 / SEC_PER_YEAR
    runoff_rate_ms = annual_runoff_m / SEC_PER_YEAR

    # First pass — route flow and find depressions
    grid.at_node["water__unit_flux_in"][:] = np.where(
        np.isin(np.arange(grid.number_of_nodes), valid_idx_1d),
        runoff_rate_ms, 0.0
    )
    fr.run_one_step()
    df.map_depressions()

    # Second pass — re-set runoff AFTER depression finder (it may reset the field)
    grid.at_node["water__unit_flux_in"][:] = np.where(
        np.isin(np.arange(grid.number_of_nodes), valid_idx_1d),
        runoff_rate_ms, 0.0
    )
    fr.run_one_step()

    # Update bedrock + run SPACE
    grid.at_node["bedrock__elevation"][:] = z - grid.at_node["soil__depth"]
    space.run_one_step(dt=1.0)

    # Diagnostic
    print(f"  {year}: outlet Q = "
          f"{grid.at_node['surface_water__discharge'][OUTLET_NODE]:.3e} m³/s, "
          f"max Es = {space.Es[valid_idx_1d].max():.3e}, "
          f"outlet sediment outflux = {grid.at_node['sediment__outflux'][OUTLET_NODE]:.3e} m³/s")

    # Read SPACE export BEFORE touching any fields
    space_export_m3s  = float(grid.at_node["sediment__outflux"][OUTLET_NODE])
    space_export_m3yr = space_export_m3s * SEC_PER_YEAR
    space_export_kg   = space_export_m3yr * float(BULK_DENSITY_KG_M3)
    space_export_t_ha = (space_export_kg / 1000.0) / area_ha

    # ── (c) Annual budget from dz (hillslope diffusion only) ──────
    dz_year_1d = z - z_year_start
    bud = compute_budget_from_dz_1d(
        dz_1d=dz_year_1d,
        valid_idx_1d=valid_idx_1d,
        cell_area_m2=cell_area,
        bulk_density_kg_m3=float(BULK_DENSITY_KG_M3),
        area_ha=area_ha,
    )
    annual_rows.append({
        "Year":                    year,
        "Precip_mm":               annual_precip_mm,
        "Wet_days":                wet_days_year,
        "R_factor_scale":          r_scale,
        "R_factor_value":          r_scale * _rf_mean if rfactor_scale else np.nan,
        "Runoff_mm":               annual_runoff_m * 1000.0,
        "MeanQ_m3s":               mean_Q_m3s,

        # Budget from dz
        "GrossErosion_m3":         bud["vol_eroded_m3"],
        "GrossDeposition_m3":      bud["vol_deposited_m3"],
        "Export_m3_net":           bud["vol_export_m3"],
        "GrossErosion_kg":         bud["mass_eroded_kg"],
        "GrossDeposition_kg":      bud["mass_deposited_kg"],
        "Export_kg_net":           bud["mass_export_kg"],
        "GrossErosion_t_ha_yr":    bud["erosion_t_ha"],
        "GrossDeposition_t_ha_yr": bud["deposition_t_ha"],
        "Export_t_ha_yr":          space_export_t_ha,
        "SDR_pct":                 (space_export_t_ha / bud["erosion_t_ha"] * 100.0
                                    if bud["erosion_t_ha"] > 0 else np.nan),

        # SPACE outlet flux (independent export check)
        "Outlet_flux_kg_yr":       space_export_kg,

        "Basin_area_ha":           float(area_ha),
        "Bulk_density_kg_m3":      float(BULK_DENSITY_KG_M3),
        "SPACE_K_sed":             SPACE_K_SED,
        "SPACE_F_f":               SPACE_F_F,
        "SPACE_v_s":               SPACE_V_S,
        "Runoff_fraction":         RUNOFF_FRACTION,
    })

    logging.info(
        "ANNUAL %d | P=%.1f mm | R-scale=%.3f | grossE=%.4f t/ha | "
        "depos=%.4f t/ha | export=%.4f t/ha | SDR=%.2f%%",
        year, annual_precip_mm, r_scale,
        bud["erosion_t_ha"], bud["deposition_t_ha"],
        bud["export_t_ha"],  bud["sdr_pct"],
    )

    # Reset year-start snapshot
    z_year_start = z.copy()

runtime_h = (time.time() - t0) / 3600.0
print(f"\n✔ Simulation finished in {runtime_h:.2f} hours.")


# ────────────────────────────────────────────────────────────────────
# (8b) WRITE ANNUAL CSV + WATEM COMPARISON  [same structure as v1]
# ────────────────────────────────────────────────────────────────────

if WRITE_ANNUAL_BUDGETS:
    annual_df = pd.DataFrame(annual_rows)
    out_annual = os.path.join(
        OUT_DIR,
        f"{RUN_TAG}_annual_sediment_budget_{START[:4]}_{END[:4]}.csv"
    )
    annual_df.to_csv(out_annual, index=False)
    print(f"\n✓ Annual sediment budget saved → {out_annual}")
    print(annual_df[[
        "Year", "Precip_mm", "Wet_days", "R_factor_value",
        "GrossErosion_t_ha_yr", "GrossDeposition_t_ha_yr",
        "Export_t_ha_yr", "SDR_pct"
    ]].to_string(index=False))

    if WRITE_WATEM_COMPARISON:
        watem = pd.DataFrame({
    "Year":                  [2008,2009,2010,2011,2012,2013,2014,
                               2015,2016,2017,2018,2019,2020,2021],
    "WaTEM_R":               [2960,2618,3051,1211,958,1588,3829,
                               3153,1936,2251,2872,4072,788,2066],
    "WaTEM_Erosion_t_ha_yr": [0.206,0.183,0.184,0.073,0.058,0.096,0.236,
                               0.225,0.119,0.139,0.177,0.249,0.048,0.125],
    "WaTEM_SDR_pct":         [17.9,18.1,19.2,19.2,19.6,19.3,20.0,
                               21.0,20.0,19.6,19.9,19.8,19.9,19.9],
    "WaTEM_Export_t_ha_yr":  [0.037,0.033,0.035,0.014,0.011,0.018,0.047,
                               0.047,0.024,0.027,0.035,0.049,0.010,0.025],
})

        comp = watem.merge(
            annual_df.rename(columns={
                "GrossErosion_t_ha_yr":    "Landlab_GrossErosion_t_ha_yr",
                "Export_t_ha_yr":          "Landlab_Export_t_ha_yr",
                "SDR_pct":                 "Landlab_SDR_pct",
            }),
            on="Year", how="left"
        )
        comp["Diff_Erosion"] = (comp["Landlab_GrossErosion_t_ha_yr"]
                                 - comp["WaTEM_Erosion_t_ha_yr"])
        comp["Diff_Export"]  = (comp["Landlab_Export_t_ha_yr"]
                                 - comp["WaTEM_Export_t_ha_yr"])

        out_comp = os.path.join(
            OUT_DIR,
            f"{RUN_TAG}_comparison_WaTEM_vs_Landlab_{START[:4]}_{END[:4]}.csv"
        )
        comp.to_csv(out_comp, index=False)
        print(f"\n✓ WaTEM vs Landlab comparison saved → {out_comp}")

        def _stats(x, y):
            x, y = np.asarray(x, float), np.asarray(y, float)
            m = np.isfinite(x) & np.isfinite(y)
            if m.sum() < 2:
                return dict(bias=np.nan, rmse=np.nan, r=np.nan)
            bias = float(np.mean(x[m] - y[m]))
            rmse = float(np.sqrt(np.mean((x[m] - y[m])**2)))
            r    = float(np.corrcoef(x[m], y[m])[0, 1])
            return dict(bias=bias, rmse=rmse, r=r)

        sE = _stats(comp["Landlab_GrossErosion_t_ha_yr"],
                    comp["WaTEM_Erosion_t_ha_yr"])
        sX = _stats(comp["Landlab_Export_t_ha_yr"],
                    comp["WaTEM_Export_t_ha_yr"])
        sSdr = _stats(comp["Landlab_SDR_pct"],
                      comp["WaTEM_SDR_pct"])

        print("\n[COMPARE v2] Landlab vs WaTEM (t/ha/yr)")
        print(f"  Erosion: bias={sE['bias']:.4f}  rmse={sE['rmse']:.4f}"
              f"  r={sE['r']:.3f}")
        print(f"  Export : bias={sX['bias']:.4f}  rmse={sX['rmse']:.4f}"
              f"  r={sX['r']:.3f}")
        print(f"  SDR    : bias={sSdr['bias']:.4f}  rmse={sSdr['rmse']:.4f}"
              f"  r={sSdr['r']:.3f}")


# ────────────────────────────────────────────
# ────────────────────────────────────────────────────────────────────
# (9) FINAL GEOTIFFS (Final DEM + ΔZ)
# ────────────────────────────────────────────────────────────────────

final_z_ll = z.reshape((rows, cols))
final_z_native = to_raster(final_z_ll)

init_native = np.where(mask_native, np.nan, dem_native)
final_native = np.where(mask_native, np.nan, final_z_native)
dz_native = final_native - init_native

nodata_out = dem_nodata if dem_nodata is not None else -9999.0

out_dem = os.path.join(OUT_DIR, f"{RUN_TAG}_DEM_Final_{START[:4]}_{END[:4]}.tif")
out_dz  = os.path.join(OUT_DIR, f"{RUN_TAG}_ElevationChange_{START[:4]}_{END[:4]}.tif")

write_tif(out_dem, np.where(np.isnan(final_native), nodata_out, final_native).astype("float32"),
          "float32", dem_crs, dem_transform, nodata_out)
write_tif(out_dz, np.where(np.isnan(dz_native), nodata_out, dz_native).astype("float32"),
          "float32", dem_crs, dem_transform, nodata_out)

print(f"\n✓ GeoTIFFs saved:\n   • Final DEM        → {out_dem}\n   • Elevation change → {out_dz}")


# ────────────────────────────────────────────────────────────────────
# (10) TOTAL WATERSHED SUMMARY (period total)
# ────────────────────────────────────────────────────────────────────

dz_ll = to_landlab(dz_native)
valid_ll = ~mask_ll

mean_final = float(np.nanmean(final_z_ll[valid_ll]))
mean_dz    = float(np.nanmean(dz_ll[valid_ll]))
absmax_dz  = float(np.nanmax(np.abs(dz_ll[valid_ll])))

vol_eroded_m3    = float(np.nansum((-dz_ll[valid_ll] * cell_area)[dz_ll[valid_ll] < 0]))
vol_deposited_m3 = float(np.nansum(( dz_ll[valid_ll] * cell_area)[dz_ll[valid_ll] > 0]))
vol_lost_m3      = vol_eroded_m3 - vol_deposited_m3

mass_eroded_kg    = vol_eroded_m3 * float(BULK_DENSITY_KG_M3)
mass_deposited_kg = vol_deposited_m3 * float(BULK_DENSITY_KG_M3)
mass_lost_kg      = mass_eroded_kg - mass_deposited_kg

summary = pd.DataFrame({
    "Metric": [
        "Mean final elevation (m)",
        "Mean elevation change (m)",
        "Max |elevation change| (m)",
        "Volume eroded (m³)",
        "Volume deposited (m³)",
        "Volume lost (m³)",
        "Mass eroded (kg)",
        "Mass deposited (kg)",
        "Mass exported (kg) ~ net loss",
        "Bulk density (kg/m³)",
        "Total precipitation (mm)",
        "Wet days (#)",
        "Manning n",
        "Storm dur (mean wet day, h)",
        "k_e ((m/s)/Pa)",
        "tau_crit (Pa)",
        "Basin area (ha)",
        "Runtime (h)",
    ],
    "Value": [
        mean_final, mean_dz, absmax_dz,
        vol_eroded_m3, vol_deposited_m3, vol_lost_m3,
        mass_eroded_kg, mass_deposited_kg, mass_lost_kg,
        float(BULK_DENSITY_KG_M3),
        float(total_mm),
        int(wet_days),
        float(MANNING_N),
        float(np.mean(daily_dur_h[daily_precip_mm > 0])) if (daily_precip_mm > 0).any() else 0.0,
        float(K_E),
        float(TAU_CRIT),
        float(area_ha),
        float(runtime_h),
    ],
})

out_sum = os.path.join(OUT_DIR, f"{RUN_TAG}_watershed_summary_TOTAL_{START[:4]}_{END[:4]}.csv")
summary.to_csv(out_sum, index=False)

print(f"\n▶ Watershed summary saved to {out_sum}")
print(summary.to_string(index=False))
print("\n✔ All outputs saved successfully!")

# ────────────────────────────────────────────────────────────────────
# TUNING GUIDE
# ────────────────────────────────────────────────────────────────────
#
# Run order of priority:
#
# 1. FIRST RUN — use defaults above. Check:
#    - Is GrossErosion_t_ha_yr in ballpark of WaTEM (0.37 t/ha/yr)?
#      • Too high → lower K_sed (try 1e-5) or raise SPACE_SP_CRIT
#      • Too low  → raise K_sed (try 1e-3) or lower SPACE_SP_CRIT
#
# 2. SDR TARGET ~19.5% (WaTEM mean)
#    - SDR is primarily controlled by F_f and v_s:
#      • Higher F_f → more fine sediment exported → higher SDR
#      • Lower  v_s → sediment travels further before settling → higher SDR
#    - Start: F_f=0.5, v_s=1.0
#    - If SDR too low: raise F_f toward 0.7, or lower v_s toward 0.1
#    - If SDR too high: lower F_f toward 0.3, or raise v_s toward 10.0
#
# 3. INTERANNUAL CORRELATION TARGET r > 0 vs WaTEM
#    - This is driven by R-factor scaling via runoff_fraction
#    - If signal is still too flat: raise RUNOFF_FRACTION (0.35–0.40)
#      which amplifies the R-factor contrast between wet/dry years
#
# 4. QUICK 2-YEAR TEST before committing to full 14-year run:
#    Set START="2012-01-01", END="2012-12-31"  (low R year, R=958)
#    Check erosion, then rerun with END="2019-12-31"  (high R, R=4072)
#    The 2019/2012 erosion ratio should be roughly 4072/958 ≈ 4.25×
#    if R-factor scaling is working correctly.
#
# 5. SINK FILLING — if FlowAccumulator throws errors about depressions:
#    Add SinkFillerBarnes before fdir:
#      from landlab.components import SinkFillerBarnes
#      sfb = SinkFillerBarnes(grid, method='Steepest')
#      sfb.run_one_step()
#    Run this ONCE before the simulation loop, not inside it.
