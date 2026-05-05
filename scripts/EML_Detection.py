#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EML detection pipeline (script version, no plots)

- Reads two input file groups (S*, P*) via glob patterns
- Reads ERA5 CAPE file for MUCAPE proxy
- Aligns, merges, prepares vertical index, computes RH
- Runs EML detection and writes results to a NetCDF file

Usage example:
  python eml_detect.py \
    -S "/media/data/fabian/data/S20220619_*" \
    -P "/media/data/fabian/data/P20220619_*" \
    -E "/media/data/fabian/data/ERA5_sfc_2022_convective_available_potential_energy.nc" \
    -o "/media/data/fabian/output/eml_detection_20220619.nc"
"""

# 0) General Imports
# Standard library
import glob
from optparse import OptionParser

# Third-party
import matplotlib.pyplot as plt  # (not used in script run; kept to match notebook env)
import numpy as np
import pandas as pd
import seaborn as sns           # (not used; kept to match notebook env)
import xarray as xr
import metpy.calc as mpcalc
from metpy.units import units


def main():
    # -------------------------------------------------------------------------
    # CLI: input and output file arguments via optparse
    # -------------------------------------------------------------------------
    parser = OptionParser()
    parser.add_option(
        "-S", "--inS", dest="inS",
        help="Glob pattern for S files (e.g., '/media/data/fabian/data/S20220619_*')",
        default="/media/data/fabian/data/S20220619_*",
    )
    parser.add_option(
        "-P", "--inP", dest="inP",
        help="Glob pattern for P files (e.g., '/media/data/fabian/data/P20220619_*')",
        default="/media/data/fabian/data/P20220619_*",
    )
    parser.add_option(
        "-E", "--era5", dest="era5",
        help="Path to ERA5 CAPE NetCDF (e.g., '/media/data/fabian/data/ERA5_sfc_2022_convective_available_potential_energy.nc')",
        default="/media/data/fabian/data/ERA5_sfc_2022_convective_available_potential_energy.nc",
    )
    parser.add_option(
        "-o", "--out", dest="outpath",
        help="Output NetCDF path (e.g., '/media/data/fabian/output/eml_detection.nc')",
        default="eml_detection_output.nc",
    )
    (options, args) = parser.parse_args()

    # -------------------------------------------------------------------------
    # 1) Discover input files
    # -------------------------------------------------------------------------
    files_S = sorted(glob.glob(options.inS))
    files_P = sorted(glob.glob(options.inP))

    # Basic sanity checks to fail fast if no files are found:
    if not files_S:
        raise FileNotFoundError(f"No files matched pattern: {options.inS}")
    if not files_P:
        raise FileNotFoundError(f"No files matched pattern: {options.inP}")

    # Open as multi-file datasets (lazy; computation done only later)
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

    # -------------------------------------------------------------------------
    # 2) Align (ensure same time, lat, lon coordinates)
    # -------------------------------------------------------------------------
    ds_S, ds_P = xr.align(ds_S, ds_P, join="inner")  # 'inner' = shared coordinates

    # -------------------------------------------------------------------------
    # 3) Merge and clean up empty dimensions
    # -------------------------------------------------------------------------
    ds = xr.merge([ds_S, ds_P])

    # Remove hybrid dimension(s) if present; drop=True removes the dimension from the result
    if "nhyi" in ds.dims and ds.sizes.get("nhyi", 0) > 0:
        ds = ds.isel(nhyi=0, drop=True)

    if "nhym" in ds.dims and ds.sizes.get("nhym", 0) > 0:
        ds = ds.isel(nhym=0, drop=True)

    # -------------------------------------------------------------------------
    # 4) Read MUCAPE from ERA5 file
    # -------------------------------------------------------------------------
    mucape_path = options.era5
    cape_ds = xr.open_dataset(mucape_path, chunks="auto")

    # 4.1) Rename ERA5 coords to lat/lon if needed
    rename_map = {}
    if "latitude" in cape_ds.coords and "lat" in ds.coords:
        rename_map["latitude"] = "lat"
    if "longitude" in cape_ds.coords and "lon" in ds.coords:
        rename_map["longitude"] = "lon"
    if rename_map:
        cape_ds = cape_ds.rename(rename_map)

    # 4.1) Time normalization (rounded to seconds for robust equality)
    if "time" in cape_ds.coords and "time" in ds.coords:
        cape_ds = cape_ds.assign_coords(time=pd.to_datetime(cape_ds.time.values).round("s")).sortby("time")
        ds = ds.assign_coords(time=pd.to_datetime(ds.time.values).round("s")).sortby("time")

    # 4.3) Select CAPE variable
    var_name = "cape"
    if var_name not in cape_ds:
        raise KeyError(f"'{var_name}' not found in ERA5 file. Available: {list(cape_ds.data_vars)}")

    # Interpolate to ds grid
    mucape_da = cape_ds[var_name]

    # Time: nearest neighbor with tolerance
    if "time" in ds.dims and "time" in mucape_da.dims:
        mucape_da = mucape_da.interp(time=ds.time, method="nearest", kwargs={"fill_value": None}).where(
            abs(mucape_da["time"] - ds["time"]) < np.timedelta64(30, "m")
        )

    # Space: bilinear/linear interpolation
    if all(dim in mucape_da.dims for dim in ("lat", "lon")) and all(dim in ds.dims for dim in ("lat", "lon")):
        mucape_da = mucape_da.interp(lat=ds.lat, lon=ds.lon, method="linear")

    # Quick checks that mucape_da matches ds on core dims and coords
    print("mucape_da dims:", mucape_da.dims, {k: mucape_da.sizes.get(k) for k in mucape_da.dims})
    print("ds dims:", ds.dims, {k: ds.sizes.get(k) for k in ds.dims})

    for coord in ("time", "lat", "lon"):
        if coord in ds.dims and coord in mucape_da.dims:
            assert ds.sizes[coord] == mucape_da.sizes[coord], f"Size mismatch for {coord}"
            xr.testing.assert_equal(ds[coord], mucape_da[coord])

    print("Dimension and coordinate checks passed.")

    # -------------------------------------------------------------------------
    # 5) Make vertical index increase from bottom (new_lev: 0 = bottom)
    # -------------------------------------------------------------------------
    if "lev" not in ds.dims:
        raise KeyError("Expected vertical dimension 'lev' not found in ds.dims")

    def should_flip(ds_local):
        """
        Decide whether to flip the vertical dimension so that height increases with index.
        Preference:
          1) If 'hamsl' (height above MSL) is available, use it: want dz > 0.
          2) Else, assume 'lev' is pressure-like: want pressure to decrease with index.
        """
        # 1) Use geometric height if available
        if "hamsl" in ds_local and "lev" in ds_local["hamsl"].dims:
            z = ds_local["hamsl"].isel(time=0, lat=0, lon=0, drop=True)
            z = z.where(np.isfinite(z), drop=True)
            if z.size >= 2:
                dz = np.diff(z.values)
                return (dz > 0).mean() < 0.5  # flip if mostly not increasing
        # 2) Fallback: use lev itself (assume pressure-like, decreasing upward)
        lev0 = float(ds_local["lev"].isel(lev=0))
        levN = float(ds_local["lev"].isel(lev=-1))
        return lev0 < levN  # if lev increases with index, flip

    # Flip only if needed
    if should_flip(ds):
        ds = ds.isel(lev=slice(None, None, -1))

    # Create a clean bottom-up index and use it as the dimension
    ds = ds.assign_coords(new_lev=("lev", np.arange(ds.sizes["lev"], dtype=np.int32)))
    ds = ds.swap_dims({"lev": "new_lev"})
    ds = ds.chunk({"new_lev": -1})

    # Optional sanity check
    if "hamsl" in ds and "new_lev" in ds["hamsl"].dims:
        z_chk = ds["hamsl"].isel(time=0, lat=0, lon=0, drop=True).values
        frac_up = (np.diff(z_chk) > 0).sum() / max(1, len(z_chk) - 1)
        print(f"dz positive fraction after reindex: {frac_up:.2f}")

    # -------------------------------------------------------------------------
    # 6) Geographic subset: Europe and northern Africa (robust to coord direction)
    # -------------------------------------------------------------------------
    lat_bounds = (20, 60)
    lon_bounds = (-10, 20)

    lat_inc = ds.lat.to_index().is_monotonic_increasing if "lat" in ds.coords else True
    lon_inc = ds.lon.to_index().is_monotonic_increasing if "lon" in ds.coords else True

    lat_slice = slice(*lat_bounds) if lat_inc else slice(*lat_bounds[::-1])
    lon_slice = slice(*lon_bounds) if lon_inc else slice(*lon_bounds[::-1])

    ds = ds.sel(lat=lat_slice, lon=lon_slice)

    # -------------------------------------------------------------------------
    # Parse CF conventions and units (needed for MetPy)
    # -------------------------------------------------------------------------
    ds = xr.decode_cf(ds)
    ds = ds.metpy.parse_cf()

    # -------------------------------------------------------------------------
    # 7) Thermodynamics: compute RH (fraction), clip to [0, 1], drop Pint units
    # -------------------------------------------------------------------------
    # Assumptions:
    # - ds["pres"] in Pa, ds["T"] in K
    # - ds["Q"] is specific humidity in kg/kg

    ds["RH"] = mpcalc.relative_humidity_from_specific_humidity(
        ds["pres"],                      # Pressure (Pa) with units
        ds["T"],                         # Temperature (K) with units
        ds["Q"] * 1e-3 * units.dimensionless  # Specific humidity (kg/kg)
    )
    ds["RH"] = ds["RH"].clip(min=0, max=1)

    ds["RH"]    = ds["RH"].metpy.dequantify()
    ds["T"]     = ds["T"].metpy.dequantify()
    ds["pres"]  = ds["pres"].metpy.dequantify()
    ds["hamsl"] = ds["hamsl"].metpy.dequantify()

    # -------------------------------------------------------------------------
    # 8) EML detection per column (vectorized over time/lat/lon)
    # -------------------------------------------------------------------------
    def detect_eml_column(
        pressure_pa, height_m, temperature_c, rh, mucape, BLH_a,
        lapse_thresh=8.0, extra_vars=None
    ):
        """
        Detect one EML layer in a single vertical column.

        Inputs (1D over new_lev unless noted):
          - pressure_pa: pressure [Pa]
          - height_m: geometric height [m]
          - temperature_c: temperature [°C]
          - rh: relative humidity [0..1]
          - mucape: scalar MUCAPE [J kg^-1]
          - BLH_a: scalar boundary layer height [m]
        Criteria:
          1) MUCAPE > 0
          2) Mean lapse rate >= lapse_thresh (°C/km) over a contiguous layer
          3) Layer depth >= 150 hPa
          4) Base above BLH and p_base >= 500 hPa
          5) RH increases from base to top
        Returns:
          (found_flag, and a dict with details if found)
        """
        # Arrays along vertical:
        p = np.asarray(pressure_pa)    # [Pa]
        z = np.asarray(height_m)       # [m]
        T = np.asarray(temperature_c)  # [°C]
        RH = np.asarray(rh)            # [0..1]
        BLH = float(np.asarray(BLH_a)) # [m ASL]

        # Coerce mucape to scalar
        mucape = float(np.asarray(mucape).squeeze())

        # 1) MUCAPE > 0
        if not np.isfinite(mucape) or mucape <= 0:
            return False, {"reason": "MUCAPE <= 0 or NaN"}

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
            top = g[-1] + 1  # inclusive top level in original arrays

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
                BLH_a=float(BLH),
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

    # Wrapper for apply_ufunc: match argument order passed below
    def detect_eml_wrapper(T_col, RH_col, P_col, Z_col, TH_col, TH_E_col, blh, MUCAPE_val):
        """
        Thin wrapper to call detect_eml_column and normalize outputs for apply_ufunc.
        Note: argument order matches the apply_ufunc inputs below.
        """
        found, info = detect_eml_column(
            P_col, Z_col, T_col, RH_col, MUCAPE_val, blh,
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
                info["BLH_a"],
                info["T_base"],
                info["T_top"],
            )
        else:
            return (
                0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan,
                np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
            )

    # 9) Vectorized application over (time, lat, lon); core dim is new_lev
    EML = xr.apply_ufunc(
        detect_eml_wrapper,
        ds["T"],         # new_lev
        ds["RH"],        # new_lev
        ds["pres"],      # new_lev
        ds["hamsl"],     # new_lev
        ds["TH"],        # new_lev
        ds["TH_E"],      # new_lev
        ds["BLH_a"],     # scalar per column (time, lat, lon)
        mucape_da,       # scalar per column (time, lat, lon)
        input_core_dims=[["new_lev"], ["new_lev"], ["new_lev"], ["new_lev"],
                         ["new_lev"], ["new_lev"], [], []],
        output_core_dims=[[], [], [], [], [], [], [], [], [], [], [], [], [], []],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[int, float, float, float, float, float, float,
                       float, float, float, float, float, float, float],
        join="inner",
    )

    # Unpack in the order returned above
    (eml_found, p_base, p_top, z_base, z_top,
     RH_base, RH_top, TH_base, TH_top, TH_E_base, TH_E_top,
     EML_BLH_a, T_base, T_top) = EML

    # -------------------------------------------------------------------------
    # 10) Assign outputs (dims: time, lat, lon)
    # -------------------------------------------------------------------------
    ds["EML"]          = eml_found
    ds["EML_p_base"]   = p_base
    ds["EML_p_top"]    = p_top
    ds["EML_z_base"]   = z_base
    ds["EML_z_top"]    = z_top
    ds["EML_RH_base"]  = RH_base
    ds["EML_RH_top"]   = RH_top
    ds["EML_BLH_a"]    = EML_BLH_a

    # Pot. temperature and equiv. pot. temperature
    ds["EML_TH_base"]   = TH_base
    ds["EML_TH_top"]    = TH_top
    ds["EML_TH_E_base"] = TH_E_base
    ds["EML_TH_E_top"]  = TH_E_top

    ds["EML_T_base"] = T_base
    ds["EML_T_top"]  = T_top

    # -------------------------------------------------------------------------
    # 11) Metadata
    # -------------------------------------------------------------------------
    ds["EML"].attrs = {
        "description": "EML detected flag: 1 = detected, 0 = not detected",
        "units": "1",
    }

    # Units from source variables (fallbacks)
    p_units  = ds["pres"].attrs.get("units", "Pa")
    z_units  = ds["hamsl"].attrs.get("units", "m")
    t_units  = ds["T"].attrs.get("units", "K")
    # RH is stored as fraction (0..1)
    rh_units = ds["RH"].attrs.get("units", "1")

    # Pressure
    ds["EML_p_base"].attrs = {"units": p_units, "description": "Pressure at the base of the EML"}
    ds["EML_p_top"].attrs  = {"units": p_units, "description": "Pressure at the top of the EML"}

    # Geometry
    ds["EML_z_base"].attrs = {"units": z_units, "description": "Height of the EML base above MSL"}
    ds["EML_z_top"].attrs  = {"units": z_units, "description": "Height of the EML top above MSL"}
    ds["EML_BLH_a"].attrs  = {"units": z_units, "description": "Boundary layer height for the EML column"}

    # Humidity
    ds["EML_RH_base"].attrs = {"units": rh_units, "description": "Relative humidity at the EML base (0-1)"}
    ds["EML_RH_top"].attrs  = {"units": rh_units, "description": "Relative humidity at the EML top (0-1)"}

    # Temperature
    ds["EML_T_base"].attrs = {"units": t_units, "description": "Temperature at the EML base"}
    ds["EML_T_top"].attrs  = {"units": t_units, "description": "Temperature at the EML top"}

    # Potential temperature
    ds["EML_TH_base"].attrs = {"units": t_units, "description": "Potential temperature at the EML base"}
    ds["EML_TH_top"].attrs  = {"units": t_units, "description": "Potential temperature at the EML top"}

    # Equivalent potential temperature
    ds["EML_TH_E_base"].attrs = {"units": t_units, "description": "Equivalent potential temperature at the EML base"}
    ds["EML_TH_E_top"].attrs  = {"units": t_units, "description": "Equivalent potential temperature at the EML top"}

    # -------------------------------------------------------------------------
    # Write output
    # -------------------------------------------------------------------------
    out_path = options.outpath
    print(f"Writing results to: {out_path}")
    ds.to_netcdf(out_path)
    print("Done.")


if __name__ == "__main__":
    main()