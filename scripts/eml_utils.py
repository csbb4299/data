#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EML Detection Utilities
======================

Helper functions for visualization, statistics, and diagnostics
on Elevated Mixed Layer detection results.

Usage:
    from eml_utils import *
    
    ds = xr.open_dataset("eml_detection_output.nc")
    eml_stats = compute_eml_statistics(ds)
    plot_eml_occurrence(ds)
"""

import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import TwoSlopeNorm
import seaborn as sns


# ============================================================================
# STATISTICS AND DIAGNOSTICS
# ============================================================================

def compute_eml_statistics(ds):
    """
    Compute summary statistics for detected EMLs.
    
    Parameters
    ----------
    ds : xr.Dataset
        EML detection output dataset with variables: EML, EML_p_base, EML_p_top, etc.
    
    Returns
    -------
    stats : dict
        Dictionary with statistics:
        - n_eml: Total number of EML detections
        - freq_overall: Overall frequency (0-1)
        - n_cells_checked: Total grid cells × time steps
        - depth_mean/std: EML depth statistics [hPa]
        - height_mean/std: EML base height [m ASL]
        - rh_gradient_mean/std: RH increase [fraction]
        - z_above_blh_mean/std: Height above boundary layer [m]
        - and more...
    """
    # Mask detected EMLs
    eml_detected = (ds["EML"] == 1)
    
    # Count and frequency
    n_eml = int(eml_detected.sum().compute().values)
    n_cells = np.prod(ds["EML"].shape)
    freq_overall = n_eml / n_cells if n_cells > 0 else 0.0
    
    # Create masked dataset (keep only detected)
    ds_detected = ds.where(eml_detected, drop=False)
    
    # Compute derived quantities
    depth = ds_detected["EML_p_base"] - ds_detected["EML_p_top"]  # [Pa]
    depth_hpa = depth / 100.0  # Convert to hPa
    height_m = ds_detected["EML_z_top"] - ds_detected["EML_z_base"]
    rh_grad = ds_detected["EML_RH_top"] - ds_detected["EML_RH_base"]
    z_above_blh = ds_detected["EML_z_base"] - ds_detected["EML_BLH_i"]
    
    # Statistics
    stats = {
        "n_eml_detected": n_eml,
        "n_cells_total": n_cells,
        "frequency_overall": float(freq_overall),
        
        # Depth statistics
        "depth_hpa_mean": float(depth_hpa.mean(skipna=True).compute()),
        "depth_hpa_std": float(depth_hpa.std(skipna=True).compute()),
        "depth_hpa_min": float(depth_hpa.min(skipna=True).compute()),
        "depth_hpa_max": float(depth_hpa.max(skipna=True).compute()),
        
        # Height statistics
        "height_m_mean": float(height_m.mean(skipna=True).compute()),
        "height_m_std": float(height_m.std(skipna=True).compute()),
        
        "base_height_m_mean": float(ds_detected["EML_z_base"].mean(skipna=True).compute()),
        "base_height_m_std": float(ds_detected["EML_z_base"].std(skipna=True).compute()),
        
        "top_height_m_mean": float(ds_detected["EML_z_top"].mean(skipna=True).compute()),
        "top_height_m_std": float(ds_detected["EML_z_top"].std(skipna=True).compute()),
        
        # Pressure statistics
        "base_pressure_pa_mean": float(ds_detected["EML_p_base"].mean(skipna=True).compute()),
        "base_pressure_hpa_mean": float(ds_detected["EML_p_base"].mean(skipna=True).compute() / 100),
        
        # Humidity statistics
        "rh_base_mean": float(ds_detected["EML_RH_base"].mean(skipna=True).compute()),
        "rh_top_mean": float(ds_detected["EML_RH_top"].mean(skipna=True).compute()),
        "rh_gradient_mean": float(rh_grad.mean(skipna=True).compute()),
        "rh_gradient_std": float(rh_grad.std(skipna=True).compute()),
        
        # Temperature statistics
        "t_base_k_mean": float(ds_detected["EML_T_base"].mean(skipna=True).compute()),
        "t_top_k_mean": float(ds_detected["EML_T_top"].mean(skipna=True).compute()),
        "t_gradient_k_mean": float((ds_detected["EML_T_top"] - ds_detected["EML_T_base"]).mean(skipna=True).compute()),
        
        # Elevation above BLH
        "z_above_blh_mean": float(z_above_blh.mean(skipna=True).compute()),
        "z_above_blh_std": float(z_above_blh.std(skipna=True).compute()),
    }
    
    return stats


def compute_eml_frequency_grid(ds):
    """
    Compute EML frequency per grid cell (fraction across time).
    
    Parameters
    ----------
    ds : xr.Dataset
        EML detection output
    
    Returns
    -------
    freq : xr.DataArray
        Frequency [0-1] with dimensions (lat, lon)
    """
    eml_detected = (ds["EML"] == 1).astype(float)
    freq = eml_detected.mean(dim="time")
    return freq


def compute_mean_eml_properties(ds):
    """
    Compute mean properties of detected EMLs, spatially and temporally averaged.
    
    Returns
    -------
    props : dict
        Mean properties of EML layer
    """
    eml_detected = (ds["EML"] == 1)
    ds_eml = ds.where(eml_detected, drop=False)
    
    props = {
        "p_base_hpa": float(ds_eml["EML_p_base"].mean().compute()) / 100,
        "p_top_hpa": float(ds_eml["EML_p_top"].mean().compute()) / 100,
        "z_base_m": float(ds_eml["EML_z_base"].mean().compute()),
        "z_top_m": float(ds_eml["EML_z_top"].mean().compute()),
        "rh_base": float(ds_eml["EML_RH_base"].mean().compute()),
        "rh_top": float(ds_eml["EML_RH_top"].mean().compute()),
        "th_base_k": float(ds_eml["EML_TH_base"].mean().compute()),
        "th_top_k": float(ds_eml["EML_TH_top"].mean().compute()),
    }
    return props


def print_eml_summary(ds):
    """
    Print a nicely formatted summary of EML detection results.
    """
    stats = compute_eml_statistics(ds)
    props = compute_mean_eml_properties(ds)
    
    print("\n" + "="*70)
    print("EML DETECTION SUMMARY")
    print("="*70)
    
    print(f"\nOverall Statistics:")
    print(f"  EMLs detected: {stats['n_eml_detected']} / {stats['n_cells_total']}")
    print(f"  Overall frequency: {stats['frequency_overall']:.2%}")
    
    print(f"\nDetected Layer Properties (Mean ± Std):")
    print(f"  Depth: {stats['depth_hpa_mean']:.0f} ± {stats['depth_hpa_std']:.0f} hPa "
          f"(range: {stats['depth_hpa_min']:.0f}–{stats['depth_hpa_max']:.0f} hPa)")
    print(f"  Base height: {stats['base_height_m_mean']:.0f} ± {stats['base_height_m_std']:.0f} m ASL")
    print(f"  Top height: {stats['top_height_m_mean']:.0f} ± {stats['top_height_m_std']:.0f} m ASL")
    print(f"  Base pressure: {stats['base_pressure_hpa_mean']:.0f} hPa")
    
    print(f"\nHumidity & Temperature:")
    print(f"  RH base: {stats['rh_base_mean']:.2f} | RH top: {stats['rh_top_mean']:.2f}")
    print(f"  RH increase: {stats['rh_gradient_mean']:.3f} ± {stats['rh_gradient_std']:.3f}")
    print(f"  Temp base: {stats['t_base_k_mean']:.1f} K | Temp top: {stats['t_top_k_mean']:.1f} K")
    
    print(f"\nElevation Above BLH:")
    print(f"  Mean: {stats['z_above_blh_mean']:.0f} ± {stats['z_above_blh_std']:.0f} m")
    
    print("="*70 + "\n")


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def plot_eml_occurrence(ds, figsize=(14, 8), cmap="Blues", vmin=None, vmax=None, title="EML Frequency"):
    """
    Plot spatial frequency of EML occurrence.
    
    Parameters
    ----------
    ds : xr.Dataset
        EML detection output
    figsize : tuple
        Figure size (width, height)
    cmap : str
        Colormap
    vmin, vmax : float, optional
        Colorbar range
    title : str
        Figure title
    """
    freq = compute_eml_frequency_grid(ds)
    
    if vmin is None:
        vmin = 0
    if vmax is None:
        vmax = 1
    
    fig, ax = plt.subplots(figsize=figsize)
    im = freq.plot(ax=ax, cmap=cmap, vmin=vmin, vmax=vmax, add_colorbar=True)
    
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    
    return fig, ax


def plot_eml_properties_spatial(ds, var_name="EML_z_base", figsize=(14, 8), 
                                 cmap="viridis", title=None):
    """
    Plot spatial distribution of EML property (only where EML detected).
    
    Parameters
    ----------
    ds : xr.Dataset
        EML detection output
    var_name : str
        Variable to plot (e.g., "EML_z_base", "EML_p_base", "EML_RH_top")
    figsize : tuple
        Figure size
    cmap : str
        Colormap
    title : str, optional
        Custom title
    """
    eml_mask = (ds["EML"] == 1)
    data = ds[var_name].where(eml_mask)
    
    # Spatial mean
    data_mean = data.mean(dim="time")
    
    if title is None:
        title = f"{var_name} (where EML detected)"
    
    fig, ax = plt.subplots(figsize=figsize)
    im = data_mean.plot(ax=ax, cmap=cmap, add_colorbar=True)
    
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    
    return fig, ax


def plot_eml_histograms(ds, figsize=(15, 10)):
    """
    Create histograms of EML properties for detected layers.
    
    Parameters
    ----------
    ds : xr.Dataset
        EML detection output
    figsize : tuple
        Figure size
    """
    eml_mask = (ds["EML"] == 1)
    ds_eml = ds.where(eml_mask)
    
    fig, axes = plt.subplots(3, 3, figsize=figsize)
    axes = axes.flatten()
    
    # Define variables and labels
    vars_to_plot = [
        ("EML_p_base", "Base Pressure (Pa)", 0),
        ("EML_p_top", "Top Pressure (Pa)", 1),
        ("EML_z_base", "Base Height (m)", 2),
        ("EML_z_top", "Top Height (m)", 3),
        ("EML_RH_base", "RH at Base", 4),
        ("EML_RH_top", "RH at Top", 5),
        ("EML_T_base", "Temperature at Base (K)", 6),
        ("EML_T_top", "Temperature at Top (K)", 7),
        ("EML_BLH_i", "Boundary Layer Height (m)", 8),
    ]
    
    for var_name, label, idx in vars_to_plot:
        ax = axes[idx]
        data = ds_eml[var_name].values.flatten()
        data = data[~np.isnan(data)]
        
        if len(data) > 0:
            ax.hist(data, bins=30, color="steelblue", alpha=0.7, edgecolor="black")
            ax.set_xlabel(label)
            ax.set_ylabel("Frequency")
            ax.grid(True, alpha=0.3, axis="y")
    
    plt.tight_layout()
    return fig


def plot_vertical_profile_example(ds, time_idx=0, lat_idx=None, lon_idx=None, 
                                   figsize=(12, 8)):
    """
    Plot a vertical atmospheric profile at a specific location, highlighting detected EML.
    
    Note: This requires the full atmospheric profiles in ds (T, RH, height, etc.)
    
    Parameters
    ----------
    ds : xr.Dataset
        Must contain both detection results and original profiles
    time_idx : int
        Time index to plot
    lat_idx, lon_idx : int
        Lat/lon indices. If None, pick first location with EML detected.
    figsize : tuple
        Figure size
    """
    # Find location with EML if not specified
    if lat_idx is None or lon_idx is None:
        eml_mask = (ds["EML"] == 1).isel(time=time_idx)
        if not eml_mask.any():
            print("No EML detected at this time step.")
            return None, None
        lat_idx, lon_idx = np.where(eml_mask.values)[0][0], np.where(eml_mask.values)[1][0]
    
    # Check if full profiles are available
    if "hamsl" not in ds or "T" not in ds:
        print("Full atmospheric profiles not available in dataset.")
        return None, None
    
    # Extract column data
    z = ds["hamsl"].isel(time=time_idx, lat=lat_idx, lon=lon_idx).values
    T = ds["T"].isel(time=time_idx, lat=lat_idx, lon=lon_idx).values
    RH = ds["RH"].isel(time=time_idx, lat=lat_idx, lon=lon_idx).values
    
    # EML layer properties (if detected)
    eml_detected = ds["EML"].isel(time=time_idx, lat=lat_idx, lon=lon_idx).values
    if eml_detected == 1:
        z_eml_base = float(ds["EML_z_base"].isel(time=time_idx, lat=lat_idx, lon=lon_idx).values)
        z_eml_top = float(ds["EML_z_top"].isel(time=time_idx, lat=lat_idx, lon=lon_idx).values)
    else:
        z_eml_base = z_eml_top = None
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Temperature profile
    ax1.plot(T, z, "r-", linewidth=2, label="Temperature")
    ax1.axhline(z_eml_base, color="orange", linestyle="--", linewidth=2, label="EML base" if z_eml_base else "")
    ax1.axhline(z_eml_top, color="orange", linestyle="--", linewidth=2, label="EML top" if z_eml_top else "")
    if z_eml_base and z_eml_top:
        ax1.fill_betweenx([z_eml_top, z_eml_base], ax1.get_xlim()[0], ax1.get_xlim()[1], 
                          alpha=0.2, color="orange", label="EML layer")
    ax1.set_xlabel("Temperature (K)")
    ax1.set_ylabel("Height (m ASL)")
    ax1.set_title("Temperature Profile")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Relative humidity profile
    ax2.plot(RH, z, "b-", linewidth=2, label="Relative Humidity")
    ax2.axhline(z_eml_base, color="orange", linestyle="--", linewidth=2, label="EML base" if z_eml_base else "")
    ax2.axhline(z_eml_top, color="orange", linestyle="--", linewidth=2, label="EML top" if z_eml_top else "")
    if z_eml_base and z_eml_top:
        ax2.fill_betweenx([z_eml_top, z_eml_base], ax2.get_xlim()[0], ax2.get_xlim()[1], 
                          alpha=0.2, color="orange", label="EML layer")
    ax2.set_xlabel("Relative Humidity (fraction)")
    ax2.set_ylabel("Height (m ASL)")
    ax2.set_title("Humidity Profile")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    fig.suptitle(f"Atmospheric Profile: time={ds['time'].isel(time=time_idx).values}, "
                 f"lat={ds['lat'].isel(lat=lat_idx).values:.1f}°, "
                 f"lon={ds['lon'].isel(lon=lon_idx).values:.1f}°")
    
    return fig, (ax1, ax2)


# ============================================================================
# TIME SERIES ANALYSIS
# ============================================================================

def compute_eml_time_series(ds, dim="time"):
    """
    Compute number of EML detections per time step.
    
    Parameters
    ----------
    ds : xr.Dataset
        EML detection output
    dim : str
        Dimension to reduce over (usually "time")
    
    Returns
    -------
    ts : xr.DataArray
        Time series of EML count
    """
    eml_count = (ds["EML"] == 1).sum(dim=["lat", "lon"])
    return eml_count


def plot_eml_time_series(ds, figsize=(14, 5)):
    """
    Plot time series of EML detections.
    """
    ts = compute_eml_time_series(ds)
    
    fig, ax = plt.subplots(figsize=figsize)
    ts.plot(ax=ax, marker="o", linewidth=2, markersize=6)
    
    ax.set_xlabel("Time")
    ax.set_ylabel("Number of EML Detections")
    ax.set_title("EML Occurrences Over Time")
    ax.grid(True, alpha=0.3)
    
    return fig, ax


if __name__ == "__main__":
    print("EML Utilities Module")
    print("Import this module in a script or notebook to use helper functions.")
    print("\nAvailable functions:")
    print("  - compute_eml_statistics(ds)")
    print("  - compute_eml_frequency_grid(ds)")
    print("  - print_eml_summary(ds)")
    print("  - plot_eml_occurrence(ds)")
    print("  - plot_eml_properties_spatial(ds, var_name)")
    print("  - plot_eml_histograms(ds)")
    print("  - plot_vertical_profile_example(ds, time_idx, lat_idx, lon_idx)")
    print("  - compute_eml_time_series(ds)")
    print("  - plot_eml_time_series(ds)")
