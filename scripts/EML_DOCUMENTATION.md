# Elevated Mixed Layer (EML) Detection System
## Data Preparation and Detection Algorithm

**Project**: Bachelor Thesis – Elevated Mixed Layers in Atmospheric Columns  
**Date**: Spring 2026  
**Author**: Fabian Siller  
**Supervisors**: Georg Mayr, Fiona Fix-Hewitt

---

## Table of Contents

1. [Overview](#overview)
2. [Data Preparation Pipeline](#data-preparation-pipeline)
3. [EML Detection Algorithm](#eml-detection-algorithm)
4. [Output Variables](#output-variables)
5. [Usage Examples](#usage-examples)
6. [Troubleshooting](#troubleshooting)

---

## Overview

### What is an Elevated Mixed Layer (EML)?

An **Elevated Mixed Layer (EML)** is a well-mixed, warm, dry air mass that is **detached from the planetary boundary layer** and embedded in the middle troposphere. EMLs are significant for atmospheric science because they:

- Modify thermodynamic properties of air parcels
- Influence convective initiation and storm dynamics
- Are often associated with mid-latitude weather patterns
- Can suppress or enhance deep convection

### Detection Strategy

The detection algorithm identifies EMLs by analyzing vertical profiles of atmospheric thermodynamics:

1. **Instability**: MUCAPE > 0 indicates an unstable atmosphere
2. **Steep Lapse Rate**: Mean lapse rate ≥ 8°C/km indicates a well-mixed layer
3. **Sufficient Depth**: At least 150 hPa vertical extent
4. **Elevation Above BLH**: Base pressure ≥ 500 hPa and above boundary layer
5. **Humidity Signature**: RH increases from base to top (marking layer boundaries)

---

## Data Preparation Pipeline

### Step 1: Discover and Load Input Files

The pipeline automatically discovers atmospheric profile data:

```python
files_S = sorted(glob.glob("/media/data/fabian/data/S20220619*"))  # Scalar variables
files_P = sorted(glob.glob("/media/data/fabian/data/P20220619*"))  # Profile variables

ds_S = xr.open_mfdataset(files_S, combine="by_coords", parallel=False, engine="netcdf4", chunks="auto")
ds_P = xr.open_mfdataset(files_P, combine="by_coords", parallel=False, engine="netcdf4", chunks="auto")
```

**Data format**: NetCDF4 with time-varying profiles over a geographic grid

### Step 2: Coordinate Alignment and Merging

Ensures consistent temporal and spatial dimensions across all datasets:

```python
ds_S, ds_P = xr.align(ds_S, ds_P, join="inner")  # Keep only shared coordinates
ds = xr.merge([ds_S, ds_P], compat='override')
```

**Key operations**:
- Remove singleton hybrid dimensions (nhyi, nhym)
- Ensure same time, latitude, longitude grids
- Preserve all profile variables (pressure, temperature, humidity, height, etc.)

### Step 3: Load and Harmonize Atmospheric Desert Dataset

The **Atmospheric Desert (AD) dataset** flags grid cells that are in true desert regions:

```python
ds_AD = xr.open_dataset("/media/data/fabian/data/AD_gridded_all_202206_length120.nc", chunks="auto")
AD_colYes_on_ds = harmonize_flag_to(ds_AD['AD_colYes'], ds, time_tol="30min")
```

**Harmonization steps**:
- Time alignment: nearest neighbor with 30-minute tolerance
- Spatial interpolation: nearest-neighbor to prevent false positives in edge regions
- Fills outside domain with False

### Step 4: Load and Interpolate ERA5 CAPE Data

MUCAPE (Most Unstable CAPE) is used as a proxy for atmospheric instability:

```python
cape_ds = xr.open_dataset("/media/data/fabian/data/ERA5_sfc_2022_convective_available_potential_energy.nc", chunks="auto")
```

**Interpolation**:
- **Temporal**: nearest neighbor with 30-minute tolerance
- **Spatial**: bilinear interpolation to match model grid
- Result: MUCAPE values aligned to (time, lat, lon) grid

### Step 5: Vertical Dimension Processing

Ensures the vertical dimension (pressure levels) is consistently ordered from bottom to top:

```python
if should_flip(ds):  # Check if height increases with index
    ds = ds.isel(lev=slice(None, None, -1))

ds = ds.assign_coords(new_lev=("lev", np.arange(ds.sizes["lev"], dtype=np.int32)))
ds = ds.swap_dims({"lev": "new_lev"})  # Create integer-indexed vertical dimension
```

**Validation**: Check that dz/dlev > 0 (height increases upward)

### Step 6: Geographic Subsetting

Restricts analysis to region of interest (Europe and northern Africa):

```python
lat_bounds = (20, 60)  # °N
lon_bounds = (-10, 20)  # °E
ds = ds.sel(lat=slice(*lat_bounds), lon=slice(*lon_bounds))
```

Handles both increasing and decreasing coordinate directions robustly.

### Step 7: Parse CF Conventions and Attach Units

Prepares data for physical calculations with units:

```python
ds = xr.decode_cf(ds)      # Decode CF conventions
ds = ds.metpy.parse_cf()   # Attach units for MetPy calculations
```

### Step 8: Compute Relative Humidity

Derives relative humidity from model thermodynamic variables:

```python
ds["RH"] = mpcalc.relative_humidity_from_specific_humidity(
    ds["pres"],                      # Pressure [Pa]
    ds["T"],                         # Temperature [K]
    ds["Q"] * 1e-3 * units.dimensionless  # Specific humidity [g/kg]
)
ds["RH"] = ds["RH"].clip(min=0, max=1)  # Enforce bounds [0, 1]
```

After calculation, units are removed for computational efficiency.

---

## EML Detection Algorithm

### Algorithmic Flow

For each atmospheric column (time, lat, lon):

#### 1. Check Instability (MUCAPE > 0)
```
if MUCAPE ≤ 0 or NaN:
    return NOT_FOUND
```

#### 2. Compute Lapse Rates
```
lapse_rate[i] = -ΔT[i] / Δz[i] * 1000  [°C/km]
```
Only where Δz > 0 (height increases).

#### 3. Identify Steep Layers
```
mask[i] = (lapse_rate[i] ≥ 8.0°C/km)
```

#### 4. Find Contiguous Regions
Group consecutive indices where mask is True:
```
regions = find_contiguous_groups(mask)
```

#### 5. Evaluate Each Region Against Criteria

For each contiguous region [base, top]:

**a) Minimum depth**
```
if (p_base - p_top) < 150 hPa:
    continue  # Too thin
```

**b) Elevation above boundary layer**
```
if z_base < BLH or p_base < 500 hPa:
    continue  # Too close to surface
```

**c) RH increase signature**
```
if RH_top ≤ RH_base:
    continue  # No moisture increase
```

#### 6. Success Criteria Met
If all checks pass, record layer properties and return FOUND.

### Detection Parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Min lapse rate | 8.0 °C/km | Indicates well-mixed layer |
| Min depth | 150 hPa | Sufficient vertical extent |
| Max base pressure | 500 hPa | Ensures elevation above BLH |
| Time tolerance (ERA5) | 30 min | Account for model timing |
| Spatial interp (ERA5) | bilinear | Smooth representation of CAPE |

---

## Output Variables

All output variables have dimensions **(time, lat, lon)** unless noted.

### Detection Flag
- **`EML`**: 1 if detected, 0 otherwise

### Pressure & Geometry
- **`EML_p_base`**: Pressure at EML base [Pa]
- **`EML_p_top`**: Pressure at EML top [Pa]
- **`EML_z_base`**: Height of EML base above MSL [m]
- **`EML_z_top`**: Height of EML top above MSL [m]
- **`EML_BLH_a`**: Boundary layer height used in analysis [m]

### Humidity & Temperature
- **`EML_RH_base`**: Relative humidity at EML base [fraction, 0-1]
- **`EML_RH_top`**: Relative humidity at EML top [fraction, 0-1]
- **`EML_T_base`**: Temperature at EML base [K]
- **`EML_T_top`**: Temperature at EML top [K]

### Thermodynamic Properties
- **`EML_TH_base`**: Potential temperature at EML base [K]
- **`EML_TH_top`**: Potential temperature at EML top [K]
- **`EML_TH_E_base`**: Equivalent potential temperature at EML base [K]
- **`EML_TH_E_top`**: Equivalent potential temperature at EML top [K]

### Diagnostics (derived)
```python
# Derived quantities (computed offline):
depth_hPa = EML_p_base - EML_p_top
depth_m = EML_z_top - EML_z_base
lapse_rate = (EML_T_top - EML_T_base) / (EML_z_top - EML_z_base) * 1000  # °C/km (sign-adjusted)
RH_gradient = EML_RH_top - EML_RH_base
elevation_above_BLH = EML_z_base - EML_BLH_a
```

---

## Usage Examples

### Example 1: Run Detection on a Single Day

```bash
python EML_Detection.py \
  -S "/media/data/fabian/data/S20220619_*" \
  -P "/media/data/fabian/data/P20220619_*" \
  -E "/media/data/fabian/data/ERA5_sfc_2022_convective_available_potential_energy.nc" \
  -o "/media/data/fabian/output/eml_20220619.nc"
```

### Example 2: Load and Inspect Results

```python
import xarray as xr
import numpy as np

# Load results
ds_result = xr.open_dataset("/media/data/fabian/output/eml_20220619.nc")

# Count detections per time step
eml_counts = ds_result["EML"].sum(dim=["lat", "lon"])
print(f"EML detections per time: {eml_counts.values}")

# Compute statistics on detected layers
detected = ds_result.where(ds_result["EML"] == 1, drop=True)
if detected.sizes['time'] > 0:
    print(f"Mean EML depth: {(detected['EML_p_base'] - detected['EML_p_top']).mean().values:.0f} hPa")
    print(f"Mean EML base height: {detected['EML_z_base'].mean().values:.0f} m")
    print(f"Mean RH increase: {(detected['EML_RH_top'] - detected['EML_RH_base']).mean().values:.2f}")
```

### Example 3: Geographic Patterns

```python
import matplotlib.pyplot as plt

# Frequency of EML occurrence
eml_freq = (ds_result["EML"] == 1).sum(dim="time") / ds_result.sizes["time"]

plt.figure(figsize=(12, 6))
eml_freq.plot(cmap="Blues", vmin=0, vmax=1)
plt.title("EML Frequency")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.colorbar(label="Frequency")
plt.show()
```

---

## Troubleshooting

### Issue: No files matched pattern

**Cause**: Glob pattern doesn't match any files  
**Solution**: Check file paths and date patterns
```bash
ls /media/data/fabian/data/S202206* | head  # Verify files exist
```

### Issue: Dimension mismatch after merge

**Cause**: S* and P* files have different coordinates  
**Solution**: Check individual files for coordinate names
```python
print(ds_S.dims, ds_S.coords)
print(ds_P.dims, ds_P.coords)
```

### Issue: All RH values are NaN

**Cause**: Specific humidity variable name or units incorrect  
**Solution**: Verify variable names in dataset
```python
print(ds.data_vars)  # Find humidity variable
print(ds["Q"].attrs)  # Check units
```

### Issue: EML detected in too many/few locations

**Cause**: Detection thresholds may need adjustment  
**Solution**: Modify criteria in `detect_eml_column()`:
- Increase `lapse_thresh` to be more selective
- Adjust depth threshold (currently 150 hPa)
- Modify BLH and pressure constraints

### Issue: Computation too slow

**Cause**: Dask chunking not optimal  
**Solution**: Adjust chunk sizes in data loading:
```python
ds = xr.open_mfdataset(..., chunks={"time": 4, "lat": 50, "lon": 50})
```

---

## References and Further Reading

1. **EML Characteristics**: Trier et al. (2015) - "Forecasting Organized Convection"
2. **MUCAPE**: Environmental instability measure commonly used in severe weather prediction
3. **Lapse Rate Thresholds**: Commonly used 8°C/km for "superadiabatic" conditions
4. **Boundary Layer Height**: Often derived from model diagnostics or diagnosed from potential temperature

---

## File Structure

```
scripts/
├── BA_#1_DataPrep.ipynb           # Data preparation notebook
├── EML_Detection.py               # Detection algorithm (command-line)
├── EML_DOCUMENTATION.md           # This file
├── eml_utils.py                   # Helper functions (visualization, stats)
└── eml_detection_output.nc        # Sample output

data/
├── June2022/
│   ├── P20220617_*                # Profile data (24 time steps)
│   ├── S20220617_*                # Scalar data (24 time steps)
│   ├── ERA5_sfc_2022_...          # ERA5 CAPE data
│   └── AD_gridded_...             # Atmospheric Desert flags
├── May2022/
└── June2023/
```

---

**Last Updated**: May 2026
