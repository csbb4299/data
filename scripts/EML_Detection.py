#!/usr/bin/env python3
"""
EML Detection Script

This script loads ERA5 data, processes it for EML detection, and saves the results to a NetCDF file.

Usage:
    python EML_Detection.py -S "path/to/S/files/*" -P "path/to/P/files/*" -A "path/to/AD.nc" -M "path/to/MUCAPE.nc" -o "output.nc"
"""

import argparse
import glob
import numpy as np
import pandas as pd
import xarray as xr
import metpy.calc as mpcalc
from metpy.units import units
from collections import Counter

def harmonize_flag_to(flag_da, target, time_tol="30min", keep_nodata_nan=False):
    """
    Harmonize a boolean/0-1 flag DataArray to target:
    - align time (nearest with tolerance)
    - spatial nearest interpolation on lat/lon
    Returns:
      - bool DataArray if keep_nodata_nan=False (NaNs -> False)
      - float DataArray with {0.0, 1.0, NaN} if keep_nodata_nan=True
    """
    if not isinstance(flag_da, xr.DataArray):
        raise TypeError("flag_da must be a DataArray, e.g. ds_AD['AD_colYes']")
    name = flag_da.name or "flag"

    # ensure boolean semantics
    da = flag_da.astype(bool)

    # time alignment
    if "time" in da.coords and "time" in target.coords:
        da = da.assign_coords(time=pd.to_datetime(da.time.values).round("s")).sortby("time")
        tgt_time = pd.to_datetime(target.time.values).round("s")
        da = da.reindex(time=tgt_time, method="nearest", tolerance=pd.to_timedelta(time_tol))

    # spatial nearest on integer 0/1
    if all(d in da.dims for d in ("lat", "lon")) and all(d in target.dims for d in ("lat", "lon")):
        da_num = da.fillna(False).astype("int8")
        da_num = da_num.interp(lat=target.lat, lon=target.lon, method="nearest")
    else:
        da_num = da.fillna(False).astype("int8")

    # back to desired type
    if keep_nodata_nan:
        # keep NaN outside source domain; return 0/1/NaN float
        out = xr.where(xr.ufuncs.isnan(da_num), np.nan, (da_num > 0).astype("float32"))
        out.name = name
        return out
    else:
        # fill outside with False; return boolean
        out = (da_num > 0).fillna(False).astype(bool)
        out.name = name
        return out

def detect_eml_column(
    pressure_pa, height_m, temperature_c, rh, BLH_i, lapse_thresh=7.5, extra_vars=None
):
    """
    Detect one EML layer in a single vertical column.

    Inputs (1D over new_lev unless noted):
      - pressure_pa: pressure [Pa]
      - height_m: height [m]
      - temperature_c: temperature [°C]
      - rh: relative humidity [0..1]
      - BLH_i: scalar interpolated boundary layer height [m]
    Criteria:
      1) Mean lapse rate >= lapse_thresh (°C/km) over a contiguous layer
      2) Layer depth >= 150 hPa
      3) EML base above BLH and p_base >= 500 hPa
      4) RH increases from base to top
    Returns:
      (found_flag, and a dict with details if found)
    """
    # Arrays along vertical:
    p = np.asarray(pressure_pa)    # [Pa]
    z = np.asarray(height_m)       # [m]
    T = np.asarray(temperature_c)  # [°C]
    RH = np.asarray(rh)            # [0..1]
    BLH = float(np.asarray(BLH_i)) # [m above ground]

    # Basic shape/finite checks
    n = p.shape[0]
    if n < 3:
        return False, {"reason": "Too few levels"}
    if not (np.isfinite(p).any() and np.isfinite(z).any() and np.isfinite(T).any()):
        return False, {"reason": "Non-finite inputs"}

    # Compute lapse rates (°C/km), guard against non-increasing z
    dT = T[1:] - T[:-1]
    dz = z[1:] - z[:-1]
    valid = dz > 0
    if not np.any(valid):
        return False, {"reason": "Non-increasing height"}
    lapse = np.full_like(dT, np.nan, dtype=float)
    lapse[valid] = -dT[valid] / dz[valid] * 1000.0

    # Threshold mask
    mask = np.isfinite(lapse) & (lapse >= lapse_thresh)
    if not np.any(mask):
        return False, {"reason": "No steep lapse rates"}

    # Find contiguous regions (index in layer space; top index is +1)
    idx = np.where(mask)[0]
    splits = np.where(np.diff(idx) != 1)[0] + 1
    groups = np.split(idx, splits)

    # Evaluate candidate layers
    for g in groups:
        base = g[0]
        top = g[-1] + 1

        p_base = p[base]
        p_top = p[top]
        z_base = z[base]

        # Depth >= 150 hPa
        if not (np.isfinite(p_base) and np.isfinite(p_top)) or (p_base - p_top) < 15000:
            continue

        # Base above BLH and below 500 hPa
        if not np.isfinite(z_base) or z_base < BLH:
            continue
        if p_base < 50000:
            continue

        # RH increases from base to top
        if not (np.isfinite(RH[base]) and np.isfinite(RH[top])) or (RH[top] <= RH[base]):
            continue

        # Success: collect info
        info = dict(
            p_base=float(p_base),
            p_top=float(p_top),
            z_base=float(z_base),
            z_top=float(z[top]),
            RH_base=float(RH[base]),
            RH_top=float(RH[top]),
            T_base=float(T[base]),
            T_top=float(T[top]),
            lapse_mean_layer=float(np.nanmean(lapse[g[0]:g[-1] + 1])),
            idx_base=int(base),
            idx_top=int(top),
            BLH_i=float(BLH),
        )

        # Optional extra layer diagnostics (e.g., Theta)
        if extra_vars:
            for name, arr in extra_vars.items():
                arr = np.asarray(arr)
                if arr.ndim == 1 and arr.shape[0] == p.shape[0]:
                    info[f"{name}_base"] = float(arr[base])
                    info[f"{name}_top"] = float(arr[top])
                    info[f"{name}_mean_layer"] = float(np.nanmean(arr[base:top + 1]))
                else:
                    info[f"{name}_note"] = "shape_mismatch"

        return True, info

    return False, {"reason": "No layer satisfied all criteria"}

def detect_eml_wrapper(T_col, RH_col, P_col, Z_col, TH_col, TH_E_col, blh):
    """
    Thin wrapper to call detect_eml_column and normalize outputs for apply_ufunc.
    Note: argument order matches the apply_ufunc inputs below.
    """
    found, info = detect_eml_column(
        P_col, Z_col, T_col, RH_col, blh,
        extra_vars={"TH": TH_col, "TH_E": TH_E_col},
    )
    if found:
        return (
            1,
            info["p_base"],
            info["p_top"],
            info["z_base"],
            info["z_top"],
            info["RH_base"],
            info["RH_top"],
            info.get("TH_base", np.nan),
            info.get("TH_top", np.nan),
            info.get("TH_E_base", np.nan),
            info.get("TH_E_top", np.nan),
            info["BLH_i"],
            info["T_base"],
            info["T_top"],
        )
    else:
        return (
            0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan,
            np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
        )

REASONS = {
    0: "EML found",
    2: "Too few levels",
    3: "Non-finite inputs",
    4: "Non-increasing height",
    5: "No steep lapse rates (>= threshold)",
    6: "Layer depth < 150 hPa",
    7: "Base below BLH",
    8: "Base pressure < 500 hPa (too high)",
    9: "RH does not increase from base to top",
    10: "No layer satisfied all criteria",
}

def eml_reason_column(
    pressure_pa, height_m, temperature_c, rh, BLH_i,
    lapse_thresh=7.5, use_mean_lapse=False, diagnose=True
):
    # Arrays (1D over new_lev)
    p  = np.asarray(pressure_pa)
    z  = np.asarray(height_m)
    T  = np.asarray(temperature_c)
    RH = np.asarray(rh)
    # Scalars
    BLH = float(np.asarray(BLH_i))

    # Preconditions
    n = p.shape[0]
    if n < 3:
        return 2
    if not (np.isfinite(p).any() and np.isfinite(z).any() and np.isfinite(T).any()):
        return 3

    # Lapse rates (°C/km) with monotonic z guard
    dT = T[1:] - T[:-1]
    dz = z[1:] - z[:-1]
    valid = dz > 0
    if not np.any(valid):
        return 4

    lapse = np.full_like(dT, np.nan, dtype=float)
    lapse[valid] = -dT[valid] / dz[valid] * 1000.0

    # Candidate segments from stepwise lapse >= threshold
    mask = np.isfinite(lapse) & (lapse >= lapse_thresh)
    if not np.any(mask):
        return 5

    idx = np.where(mask)[0]
    splits = np.where(np.diff(idx) != 1)[0] + 1
    groups = np.split(idx, splits)

    fail_counts = Counter() if diagnose else None

    # Evaluate candidate groups in the same order as detect_eml_column
    for g in groups:
        base = g[0]
        top  = g[-1] + 1
        if top >= n:
            top = n - 1

        p_base = p[base]
        p_top  = p[top]
        z_base = z[base]

        # 1) Depth >= 150 hPa
        if not (np.isfinite(p_base) and np.isfinite(p_top)) or (p_base - p_top) < 15000.0:
            if diagnose:
                fail_counts[6] += 1
            else:
                return 6
            continue

        # 2) Base above BLH
        if not np.isfinite(z_base) or z_base < BLH:
            if diagnose:
                fail_counts[7] += 1
            else:
                return 7
            continue

        # 3) Base pressure ≥ 500 hPa
        if not np.isfinite(p_base) or p_base < 50000.0:
            if diagnose:
                fail_counts[8] += 1
            else:
                return 8
            continue

        # 4) RH increases from base to top
        if not (np.isfinite(RH[base]) and np.isfinite(RH[top])) or (RH[top] <= RH[base]):
            if diagnose:
                fail_counts[9] += 1
            else:
                return 9
            continue

        # All criteria passed for this group
        return 0

    # No group passed: report dominant in-layer failure if requested
    if diagnose and fail_counts:
        reason = sorted(fail_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        return reason
    return 10

def eml_secondary_failure_reason(
    pressure_pa, height_m, temperature_c, rh, BLH_i,
    lapse_thresh=7.5, diagnose=True
):
    """
    Returns:
      - 0: EML found (all criteria met)
      - 2-4: Preconditions fail (too few levels, non-finite, non-increasing z)
      - 5: No steep lapse rates anywhere, or no ≥150 hPa deep layer among steep-lapse groups
      - 7: Base below BLH
      - 8: Base pressure < 500 hPa
      - 9: RH does not increase
    """
    p  = np.asarray(pressure_pa)
    z  = np.asarray(height_m)
    T  = np.asarray(temperature_c)
    RH = np.asarray(rh)
    BLH = float(np.asarray(BLH_i))

    n = p.shape[0]
    if n < 3:
        return 2
    if not (np.isfinite(p).any() and np.isfinite(z).any() and np.isfinite(T).any()):
        return 3

    dT = T[1:] - T[:-1]
    dz = z[1:] - z[:-1]
    if not np.any(dz > 0):
        return 4

    # Compute lapse for all valid, upward segments (K/km; positive when T decreases with height)
    with np.errstate(divide='ignore', invalid='ignore'):
        lapse_all = -(dT / dz) * 1000.0

    # Segments with steep lapse
    seg_mask = (dz > 0) & np.isfinite(lapse_all) & (lapse_all >= lapse_thresh)

    # If no steep-lapse segments anywhere, report 5 immediately
    if not np.any(seg_mask):
        return 5

    # Group contiguous steep-lapse segments
    idx = np.where(seg_mask)[0]
    splits = np.where(np.diff(idx) != 1)[0] + 1
    groups = np.split(idx, splits)

    fail_counts = Counter() if diagnose else None
    found_any_deep_group = False

    for g in groups:
        if g.size == 0:
            continue

        base = g[0]
        top  = min(g[-1] + 1, n - 1)

        p_base = p[base]
        p_top  = p[top]
        z_base = z[base]

        # Depth prerequisite (>= 150 hPa)
        if not (np.isfinite(p_base) and np.isfinite(p_top)):
            continue
        if (p_base - p_top) < 15000.0:
            # steep-lapse exists but this group is too shallow; keep scanning
            continue

        found_any_deep_group = True

        # 7) Base above BLH
        if not np.isfinite(z_base) or z_base < BLH:
            if diagnose:
                fail_counts[7] += 1
            else:
                return 7
            continue

        # 8) Base pressure >= 500 hPa
        if not np.isfinite(p_base) or p_base < 50000.0:
            if diagnose:
                fail_counts[8] += 1
            else:
                return 8
            continue

        # 9) RH increases from base to top
        rh_base = RH[base] if base < RH.size else np.nan
        rh_top  = RH[top]  if top  < RH.size else np.nan
        if not (np.isfinite(rh_base) and np.isfinite(rh_top)) or (rh_top <= rh_base):
            if diagnose:
                fail_counts[9] += 1
            else:
                return 9
            continue

        # All criteria passed for this deep, steep-lapse layer
        return 0

    # If we had steep-lapse segments but none formed a ≥150 hPa deep layer, count as 5
    if not found_any_deep_group:
        return 5

    # We had at least one deep group; if diagnose, return most frequent failing criterion
    if diagnose and fail_counts:
        reason = sorted(fail_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        return reason

    # Fallback (shouldn’t be reached)
    return 5

def main():
    parser = argparse.ArgumentParser(description="EML Detection from ERA5 data")
    parser.add_argument("-S", "--s_files", required=True, help="Glob pattern for S files")
    parser.add_argument("-P", "--p_files", required=True, help="Glob pattern for P files")
    parser.add_argument("-A", "--ad_file", required=True, help="Path to AD NetCDF file")
    parser.add_argument("-M", "--mucape_file", required=True, help="Path to MUCAPE NetCDF file")
    parser.add_argument("-o", "--output", required=True, help="Output NetCDF file path")

    args = parser.parse_args()

    # Discover input files
    files_S = sorted(glob.glob(args.s_files))
    files_P = sorted(glob.glob(args.p_files))

    if not files_S:
        raise FileNotFoundError(f"No files matched pattern: {args.s_files}")
    if not files_P:
        raise FileNotFoundError(f"No files matched pattern: {args.p_files}")

    # Open datasets
    ds_S = xr.open_mfdataset(
        files_S,
        combine="by_coords",
        parallel=False,
        engine="netcdf4",
        chunks="auto",
    )

    ds_P = xr.open_mfdataset(
        files_P,
        combine="by_coords",
        parallel=False,
        engine="netcdf4",
        chunks="auto",
    )

    # Align
    ds_S, ds_P = xr.align(ds_S, ds_P, join="inner")

    # Merge
    ds = xr.merge([ds_S, ds_P], compat='override')

    # Remove hybrid dims
    if "nhyi" in ds.dims and ds.sizes.get("nhyi", 0) > 0:
        ds = ds.isel(nhyi=0, drop=True)
    if "nhym" in ds.dims and ds.sizes.get("nhym", 0) > 0:
        ds = ds.isel(nhym=0, drop=True)

    # Load AD
    ds_AD = xr.open_dataset(args.ad_file, chunks="auto")
    AD_colYes = ds_AD['AD_colYes']
    AD_colYes_on_ds = harmonize_flag_to(AD_colYes, ds, time_tol="30min")

    # Load MUCAPE
    cape_ds = xr.open_dataset(args.mucape_file, chunks="auto")
    rename_map = {}
    if "latitude" in cape_ds.coords:
        rename_map["latitude"] = "lat"
    if "longitude" in cape_ds.coords:
        rename_map["longitude"] = "lon"
    if rename_map:
        cape_ds = cape_ds.rename(rename_map)

    if "time" in cape_ds.coords and "time" in ds.coords:
        cape_ds = cape_ds.assign_coords(time=pd.to_datetime(cape_ds.time.values).round("s")).sortby("time")
        ds = ds.assign_coords(time=pd.to_datetime(ds.time.values).round("s")).sortby("time")

    var_name = "cape"
    mucape_da = cape_ds[var_name]

    if "time" in ds.dims and "time" in mucape_da.dims:
        mucape_da = mucape_da.interp(time=ds.time, method="nearest", kwargs={"fill_value": None}).where(
            abs(mucape_da["time"] - ds["time"]) < np.timedelta64(30, "m")
        )

    if all(dim in mucape_da.dims for dim in ("lat", "lon")) and all(dim in ds.dims for dim in ("lat", "lon")):
        mucape_da = mucape_da.interp(lat=ds.lat, lon=ds.lon, method="linear")

    # Vertical reindex
    if "lev" not in ds.dims:
        raise KeyError("Expected vertical dimension 'lev' not found in ds.dims")

    def should_flip(ds):
        if "hamsl" in ds and "lev" in ds["hamsl"].dims:
            z = ds["hamsl"].isel(time=0, lat=0, lon=0, drop=True)
            z = z.where(np.isfinite(z), drop=True)
            if z.size >= 2:
                dz = np.diff(z.values)
                return (dz > 0).mean() < 0.5
        lev0 = float(ds["lev"].isel(lev=0))
        levN = float(ds["lev"].isel(lev=-1))
        return lev0 < levN

    if should_flip(ds):
        ds = ds.isel(lev=slice(None, None, -1))

    ds = ds.assign_coords(new_lev=("lev", np.arange(ds.sizes["lev"], dtype=np.int32)))
    ds = ds.swap_dims({"lev": "new_lev"})
    ds = ds.chunk({"new_lev": -1})

    # Geographic subset
    lat_bounds = (20, 60)
    lon_bounds = (-10, 20)

    lat_inc = ds.lat.to_index().is_monotonic_increasing if "lat" in ds.coords else True
    lon_inc = ds.lon.to_index().is_monotonic_increasing if "lon" in ds.coords else True

    lat_slice = slice(*lat_bounds) if lat_inc else slice(*lat_bounds[::-1])
    lon_slice = slice(*lon_bounds) if lon_inc else slice(*lon_bounds[::-1])

    ds = ds.sel(lat=lat_slice, lon=lon_slice)

    # Decode CF
    ds = xr.decode_cf(ds)
    ds = ds.metpy.parse_cf()

    # Thermodynamics
    ds["RH"] = mpcalc.relative_humidity_from_specific_humidity(
        ds["pres"],
        ds["T"],
        ds["Q"] * 1e-3 * units.dimensionless
    )
    ds["RH"] = ds["RH"].clip(min=0, max=1)
    ds["RH"] = ds["RH"].metpy.dequantify()
    ds["T"] = ds["T"].metpy.dequantify()
    ds["pres"] = ds["pres"].metpy.dequantify()
    ds["hamsl"] = ds["hamsl"].metpy.dequantify()

    # EML detection
    EML = xr.apply_ufunc(
        detect_eml_wrapper,
        ds["T"],
        ds["RH"],
        ds["pres"],
        ds["hamsl"],
        ds["TH"],
        ds["TH_E"],
        ds["BLH_i"],
        input_core_dims=[["new_lev"], ["new_lev"], ["new_lev"], ["new_lev"],
                         ["new_lev"], ["new_lev"], []],
        output_core_dims=[[], [], [], [], [], [], [], [], [], [], [], [], [], []],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[int, float, float, float, float, float, float,
                       float, float, float, float, float, float, float],
        join="inner",
    )

    eml_found, p_base, p_top, z_base, z_top, RH_base, RH_top, TH_base, TH_top, TH_E_base, TH_E_top, EML_BLH_i, T_base, T_top = EML

    # Assign outputs
    ds["EML"] = eml_found
    ds["EML_p_base"] = p_base
    ds["EML_p_top"] = p_top
    ds["EML_z_base"] = z_base
    ds["EML_z_top"] = z_top
    ds["EML_RH_base"] = RH_base
    ds["EML_RH_top"] = RH_top
    ds["EML_BLH_i"] = EML_BLH_i
    ds["EML_TH_base"] = TH_base
    ds["EML_TH_top"] = TH_top
    ds["EML_TH_E_base"] = TH_E_base
    ds["EML_TH_E_top"] = TH_E_top
    ds["EML_T_base"] = T_base
    ds["EML_T_top"] = T_top
    ds["MUCAPE"] = mucape_da
    ds["MUCAPE"].attrs = {"units": "J kg-1", "description": "Most-unstable CAPE"}
    ds["MUCAPE_masked"] = ds["MUCAPE"].where(ds["EML"] == 1)
    ds["ADYN"] = AD_colYes_on_ds

    # Metadata
    ds["EML"].attrs = {
        "description": "EML detected flag: 1 = detected, 0 = not detected",
        "units": "1",
    }

    ds["ADYN"].attrs = {
        "description": "AD (Atmospheric Desert) column detected flag: 1 = yes, 0 = no",
        "units": "1",
    }

    p_units = ds["pres"].attrs.get("units", "Pa")
    z_units = ds["hamsl"].attrs.get("units", "m")
    t_units = ds["T"].attrs.get("units", "K")

    ds["EML_p_base"].attrs = {"units": p_units, "description": "Pressure at the base of the EML"}
    ds["EML_p_top"].attrs = {"units": p_units, "description": "Pressure at the top of the EML"}
    ds["EML_z_base"].attrs = {"units": z_units, "description": "Height of the EML base above MSL"}
    ds["EML_z_top"].attrs = {"units": z_units, "description": "Height of the EML top above MSL"}
    ds["EML_BLH_i"].attrs = {"units": z_units, "description": "Boundary layer height for the EML column"}
    ds["EML_RH_base"].attrs = {"units": "1", "description": "Relative humidity at the EML base (0-1)"}
    ds["EML_RH_top"].attrs = {"units": "1", "description": "Relative humidity at the EML top (0-1)"}
    ds["EML_T_base"].attrs = {"units": t_units, "description": "Temperature at the EML base"}
    ds["EML_T_top"].attrs = {"units": t_units, "description": "Temperature at the EML top"}
    ds["EML_TH_base"].attrs = {"units": t_units, "description": "Potential temperature at the EML base"}
    ds["EML_TH_top"].attrs = {"units": t_units, "description": "Potential temperature at the EML top"}
    ds["EML_TH_E_base"].attrs = {"units": t_units, "description": "Equivalent potential temperature at the EML base"}
    ds["EML_TH_E_top"].attrs = {"units": t_units, "description": "Equivalent potential temperature at the EML top"}


    # EML reason
    eml_reason = xr.apply_ufunc(
        eml_reason_column,
        ds["pres"],
        ds["hamsl"],
        ds["T"] - 273.15,
        ds["RH"],
        ds["BLH_i"],
        input_core_dims=[["new_lev"], ["new_lev"], ["new_lev"], ["new_lev"], []],
        output_core_dims=[[]],
        vectorize=True,
        dask="parallelized",
        join="inner",
        output_dtypes=[np.int16],
    )

    ds["EML_reason"] = eml_reason
    ds["EML_reason"].attrs = {
        "description": "Failure reason code: 0=EML found, >0 encodes why EML not found",
        "units": "1",
    }

    reason_desc = "; ".join([f"{k}={v}" for k, v in REASONS.items()])
    ds.attrs["EML_reason_codes"] = reason_desc

    #150 hPa secondary reason (only for columns that failed primary detection, to analyze which criteria were most common within 150+ hPa layers)

    # Vectorize over (time, lat, lon)
    eml_secondary_reason = xr.apply_ufunc(
        eml_secondary_failure_reason,
        ds["pres"],          # new_lev
        ds["hamsl"],         # new_lev
        ds["T"] - 273.15,    # ensure °C
        ds["RH"],            # 0..1
        ds["BLH_i"],         # scalar per column
        input_core_dims=[["new_lev"], ["new_lev"], ["new_lev"], ["new_lev"], []],
        output_core_dims=[[]],
        vectorize=True,
        dask="parallelized",
        join="inner",
        output_dtypes=[np.int16],
    )

    # Compute the secondary reason array
    eml_secondary_reason_c = eml_secondary_reason.compute()

    # Analysis: Show reasons for failures within 150 hPa layers
    secondary_reasons = {
        0: "EML found",
        2: "Too few levels (precondition)",
        3: "Non-finite inputs (precondition)",
        4: "Non-increasing height (precondition)",
        5: "No steep lapse rates (actual criterion)",
        7: "Base below BLH (actual criterion)",
        8: "Base pressure < 500 hPa (actual criterion)",
        9: "RH does not increase (actual criterion)",
        10: "No 150+ hPa layer satisfied all criteria",
    }

    print("\n\nSecondary Failure Reasons (within 150+ hPa layers):")
    print("=" * 70)
    print("Note: Layers < 150 hPa are filtered out; only actual criteria failures are reported.")
    print("=" * 70)
    vals_sec, counts_sec = np.unique(eml_secondary_reason_c.values, return_counts=True)
    for v, c in zip(vals_sec, counts_sec):
        v = int(v)
        frac = 100.0 * c / total_cols
        reason_text = secondary_reasons.get(v, f'code {v}')
        print(f"{reason_text:.<55} {c:>6} columns ({frac:>5.1f}%)")

    print("\n\nDetailed Breakdown (first 5 time steps):")
    print("=" * 70)
    times_sample = eml_reason_c.time.values[:min(5, len(eml_reason_c.time))]
    for t in times_sample:
        sub_primary = eml_reason_c.sel(time=t).values.ravel()
        sub_secondary = eml_secondary_reason_c.sel(time=t).values.ravel()
        
        tstr = np.datetime_as_string(t, unit="m")
        print(f"\n{tstr}:")
        
        # Count EML found
        n_found = int(np.sum(sub_secondary == 0))
        nt = len(sub_primary)
        print(f"  EML found: {n_found}/{nt}")
    
        # For columns where primary reason is code 6 (depth), show what secondary reason is
        mask_depth = sub_primary == 6
        n_depth_cols = int(np.sum(mask_depth))
        if n_depth_cols > 0:
            print(f"\n  Columns with depth < 150 hPa (primary=6): {n_depth_cols}")
            secondary_of_depth = sub_secondary[mask_depth]
            vals_depth, counts_depth = np.unique(secondary_of_depth, return_counts=True)
            for v, c in zip(vals_depth, counts_depth):
                v = int(v)
                frac = 100.0 * c / n_depth_cols
                reason_text = secondary_reasons.get(v, f'code {v}')
                print(f"    → {reason_text}: {c} ({frac:.1f}%)")
        
        # For other failures, show the secondary reasons
        mask_other = (sub_primary != 0) & (sub_primary != 6)
        n_other = int(np.sum(mask_other))
        if n_other > 0:
            print(f"\n  Other no-EML columns (non-depth): {n_other}")
            secondary_of_other = sub_secondary[mask_other]
            vals_other, counts_other = np.unique(secondary_of_other, return_counts=True)
            for v, c in zip(vals_other, counts_other):
                v = int(v)
                frac = 100.0 * c / n_other
                reason_text = secondary_reasons.get(v, f'code {v}')
                print(f"    → {reason_text}: {c} ({frac:.1f}%)")

    # Assign to dataset
    ds["EML__reason_150"] = eml_secondary_reason

    ds["EML__reason_150"].attrs = {
        "description": "Secondary failure reason (depth requirement kept, only reports actual criteria failures): 0=EML found, >0 encodes which criterion failed within 150+ hPa layers",
        "units": "1",
    }

    reason_desc_sec = "; ".join([f"{k}={v}" for k, v in secondary_reasons.items()])
    ds.attrs["EML_reason_150_codes"] = reason_desc_sec


    # Compute and save
    ds = ds.compute()
    ds = ds.drop_vars('metpy_crs', errors='ignore')
    
    # Keep only the explicitly assigned output variables and coordinates
    keep_vars = [
        'time', 'lat', 'lon', 'new_lev',
        'EML', 'EML_p_base', 'EML_p_top', 'EML_z_base', 'EML_z_top',
        'EML_RH_base', 'EML_RH_top', 'EML_BLH_i',
        'EML_TH_base', 'EML_TH_top', 'EML_TH_E_base', 'EML_TH_E_top',
        'EML_T_base', 'EML_T_top', 'MUCAPE', 'MUCAPE_masked', 'EML_reason', 'ADYN'
    ]
    drop_vars = [var for var in ds.data_vars if var not in keep_vars]
    ds = ds.drop_vars(drop_vars, errors='ignore')
    
    ds.to_netcdf(args.output)
    print(f"Results saved to {args.output}")

if __name__ == "__main__":
    main()