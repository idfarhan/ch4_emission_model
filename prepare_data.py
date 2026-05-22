"""
Prepare annual gridded training/prediction stacks for CH4 emission ML over Africa.

Outputs (per year) one NetCDF in DATA_DIR / 'training_data_<year>.nc' with:
    xch4              : annual mean column-averaged CH4 (ppb)
    xch4_count        : number of soundings per cell (QC stats)
    ch4_anom_domain   : XCH4 minus domain mean (Africa)
    ch4_anom_latband  : XCH4 minus 10th-percentile background per latitude band
    ch4_anom_spatial  : XCH4 minus local 5x5° rolling median (background)
    u, v, windspeed   : annual mean ERA5 10-m wind components and speed
    blh               : annual mean ERA5 boundary-layer height
    population        : LandScan annual gridded population (sum-aggregated to 0.1°)
    edgar_emi         : EDGAR total CH4 emissions (kg m-2 s-1)
    africa_mask       : 1 inside Africa polygon, 0 otherwise

Run:
    python prepare_data.py [year1 year2 ...]
If no years are given, all years 2019-2024 are processed.
"""

from __future__ import annotations
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import rioxarray  # noqa: F401  (registers .rio accessor)
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.enums import Resampling
import rasterio
from tqdm import tqdm

import config as C

warnings.filterwarnings('ignore', category=RuntimeWarning)


# ---------------------------------------------------------------------------
# Target grid (matches EDGAR 0.1° within Africa bbox)
# ---------------------------------------------------------------------------
def build_target_grid():
    lat = np.arange(C.LAT_MIN + C.RES / 2, C.LAT_MAX, C.RES)        # ascending
    lon = np.arange(C.LON_MIN + C.RES / 2, C.LON_MAX, C.RES)
    return lat.astype('float64'), lon.astype('float64')


LAT, LON = build_target_grid()
NY, NX = len(LAT), len(LON)
print(f'[grid] target grid: {NY} lat x {NX} lon  ({C.LAT_MIN}..{C.LAT_MAX}, {C.LON_MIN}..{C.LON_MAX})')


# ---------------------------------------------------------------------------
# Africa mask
# ---------------------------------------------------------------------------
def build_africa_mask() -> np.ndarray:
    gdf = gpd.read_file(C.AFRICA_SHP).to_crs('EPSG:4326')
    transform = from_origin(C.LON_MIN, C.LAT_MAX, C.RES, C.RES)     # north-up
    mask_topdown = ~geometry_mask(
        gdf.geometry, out_shape=(NY, NX), transform=transform, invert=False
    )
    # geometry_mask returns True OUTSIDE shapes when invert=False -> we negate.
    mask = mask_topdown[::-1, :]                                    # flip to ascending lat
    return mask.astype(np.uint8)


# ---------------------------------------------------------------------------
# TROPOMI annual gridded mean
# ---------------------------------------------------------------------------
def grid_tropomi_year(year: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean_xch4, count) on the target grid for `year`."""
    files = sorted(C.TROPOMI_DIR.glob(f'ESACCI-GHG-L2-CH4_CO-TROPOMI-WFMD-{year}*.nc'))
    if not files:
        raise FileNotFoundError(f'No TROPOMI files for {year}')

    sum_x = np.zeros((NY, NX), dtype=np.float64)
    cnt   = np.zeros((NY, NX), dtype=np.int64)

    lat_edges = np.linspace(C.LAT_MIN, C.LAT_MAX, NY + 1)
    lon_edges = np.linspace(C.LON_MIN, C.LON_MAX, NX + 1)

    for f in tqdm(files, desc=f'TROPOMI {year}', ncols=80):
        try:
            ds = xr.open_dataset(f)
        except Exception:
            continue
        try:
            qf  = ds['xch4_quality_flag'].values
            lat = ds['latitude'].values
            lon = ds['longitude'].values
            x   = ds['xch4'].values

            # quality filter + domain crop + finite
            m = (qf == 0) & np.isfinite(x) & np.isfinite(lat) & np.isfinite(lon) \
                & (lat >= C.LAT_MIN) & (lat < C.LAT_MAX) \
                & (lon >= C.LON_MIN) & (lon < C.LON_MAX)
            if not m.any():
                continue
            la, lo, xv = lat[m], lon[m], x[m]

            iy = np.digitize(la, lat_edges) - 1
            ix = np.digitize(lo, lon_edges) - 1
            ok = (iy >= 0) & (iy < NY) & (ix >= 0) & (ix < NX)
            iy, ix, xv = iy[ok], ix[ok], xv[ok]

            np.add.at(sum_x, (iy, ix), xv)
            np.add.at(cnt,   (iy, ix), 1)
        finally:
            ds.close()

    with np.errstate(invalid='ignore', divide='ignore'):
        mean = np.where(cnt > 0, sum_x / cnt, np.nan)
    return mean.astype(np.float32), cnt.astype(np.int32)


# ---------------------------------------------------------------------------
# CH4 anomaly methods
# ---------------------------------------------------------------------------
def anomaly_domain(xch4: np.ndarray, mask: np.ndarray) -> np.ndarray:
    bg = np.nanmean(np.where(mask == 1, xch4, np.nan))
    return xch4 - bg


def anomaly_latband(xch4: np.ndarray, mask: np.ndarray, q: float = 10.0) -> np.ndarray:
    """Subtract per-latitude-band background = q-th percentile inside Africa."""
    out = np.full_like(xch4, np.nan, dtype=np.float32)
    arr = np.where(mask == 1, xch4, np.nan)
    bg = np.nanpercentile(arr, q, axis=1)                            # (NY,)
    out = xch4 - bg[:, None]
    return out.astype(np.float32)


def anomaly_spatial(xch4: np.ndarray, win: int = 51) -> np.ndarray:
    """Local 5°x5° rolling-median background (win=51 cells ~5°)."""
    from scipy.ndimage import generic_filter        # local import (heavy)
    bg = generic_filter(np.where(np.isfinite(xch4), xch4, np.nan),
                        np.nanmedian, size=win, mode='nearest')
    return (xch4 - bg).astype(np.float32)


def safe_anomaly_spatial(xch4: np.ndarray) -> np.ndarray:
    """Fallback if scipy unavailable: large box mean via cumulative trick."""
    try:
        return anomaly_spatial(xch4)
    except Exception as e:
        print(f'  [warn] spatial anomaly fallback: {e}')
        # mean over big neighbourhood using xarray rolling
        da = xr.DataArray(xch4, dims=('y', 'x'))
        bg = da.rolling(y=51, x=51, center=True, min_periods=1).mean()
        return (xch4 - bg.values).astype(np.float32)


# ---------------------------------------------------------------------------
# ERA5 annual mean -> target grid
# ---------------------------------------------------------------------------
def era5_annual(year: int, era_ds: xr.Dataset) -> dict[str, np.ndarray]:
    sub = era_ds.sel(valid_time=str(year))
    yearly = sub.mean('valid_time')

    # roll lon 0..360 -> -180..180
    lon = yearly['longitude'].values
    if lon.max() > 180:
        new_lon = ((lon + 180) % 360) - 180
        order = np.argsort(new_lon)
        yearly = yearly.assign_coords(longitude=new_lon).isel(longitude=order)

    # ensure ascending latitude
    if yearly['latitude'].values[0] > yearly['latitude'].values[-1]:
        yearly = yearly.isel(latitude=slice(None, None, -1))

    out = {}
    for v in ('u10', 'v10', 'blh'):
        # bilinear interpolate to target grid
        out[v] = yearly[v].interp(latitude=LAT, longitude=LON, method='linear').values.astype(np.float32)
    out['windspeed'] = np.sqrt(out['u10'] ** 2 + out['v10'] ** 2).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# LandScan annual population -> target grid (sum aggregation)
# ---------------------------------------------------------------------------
def landscan_annual(year: int) -> np.ndarray:
    f = C.LANDSCAN_DIR / f'landscan-global-{year}.tif'
    if not f.exists():
        # fall back to nearest available year
        candidates = sorted(C.LANDSCAN_DIR.glob('landscan-global-*.tif'))
        years = [int(p.stem.split('-')[-1]) for p in candidates]
        nearest = candidates[int(np.argmin([abs(y - year) for y in years]))]
        print(f'  [warn] no landscan for {year}, using {nearest.name}')
        f = nearest

    da = rioxarray.open_rasterio(f, masked=True).squeeze('band', drop=True)
    da = da.rio.clip_box(minx=C.LON_MIN, miny=C.LAT_MIN, maxx=C.LON_MAX, maxy=C.LAT_MAX)

    # Build destination grid as a rioxarray template
    transform = from_origin(C.LON_MIN, C.LAT_MAX, C.RES, C.RES)
    dst = xr.DataArray(
        np.zeros((NY, NX), dtype=np.float32),
        dims=('y', 'x'),
        coords={'y': LAT[::-1], 'x': LON},
    )
    dst.rio.write_crs('EPSG:4326', inplace=True)
    dst.rio.write_transform(transform, inplace=True)

    # Sum aggregation: scale-invariant approximation -> use 'sum' resampling
    re = da.rio.reproject_match(dst, resampling=Resampling.sum)
    arr = re.values.astype(np.float32)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    arr = arr[::-1, :]                                                   # flip to ascending lat
    return arr


# ---------------------------------------------------------------------------
# EDGAR annual emissions -> target grid (just crop, same resolution)
# ---------------------------------------------------------------------------
def edgar_annual(year: int) -> np.ndarray:
    f = C.EDGAR_DIR / f'EDGAR_2025_GHG_CH4_{year}_TOTALS_emi.nc'
    ds = xr.open_dataset(f)
    e = ds['emissions']
    # EDGAR lon is 0.05..359.95 in some products and -179.95..179.95 in others.
    if float(e['lon'].min()) >= 0:
        new_lon = ((e['lon'].values + 180) % 360) - 180
        order = np.argsort(new_lon)
        e = e.assign_coords(lon=new_lon).isel(lon=order)
    e = e.sel(lat=slice(C.LAT_MIN, C.LAT_MAX), lon=slice(C.LON_MIN, C.LON_MAX))
    # interp to align to our exact centres (handles half-pixel offset)
    e = e.interp(lat=LAT, lon=LON, method='nearest')
    return e.values.astype(np.float32)


def flux_annual(year: int) -> np.ndarray:
    """Read EDGAR CH4 flux (kg m-2 s-1) for `year` and crop/align to target grid."""
    f = C.EDGAR_FLUX_DIR / f'EDGAR_2025_GHG_CH4_{year}_TOTALS_flx.nc'
    ds = xr.open_dataset(f)
    e = ds['fluxes']
    if float(e['lon'].min()) >= 0:
        new_lon = ((e['lon'].values + 180) % 360) - 180
        order = np.argsort(new_lon)
        e = e.assign_coords(lon=new_lon).isel(lon=order)
    e = e.sel(lat=slice(C.LAT_MIN, C.LAT_MAX), lon=slice(C.LON_MIN, C.LON_MAX))
    e = e.interp(lat=LAT, lon=LON, method='nearest')
    return e.values.astype(np.float32)


# ---------------------------------------------------------------------------
# Main per-year assembly
# ---------------------------------------------------------------------------
def build_year(year: int, africa_mask: np.ndarray, era_ds: xr.Dataset) -> xr.Dataset:
    print(f'\n=== Building {year} ===')

    print('  -> TROPOMI gridding')
    xch4, cnt = grid_tropomi_year(year)

    print('  -> CH4 anomalies')
    a_dom = anomaly_domain(xch4, africa_mask).astype(np.float32)
    a_lat = anomaly_latband(xch4, africa_mask)
    a_spa = safe_anomaly_spatial(xch4)

    print('  -> ERA5')
    era = era5_annual(year, era_ds)

    print('  -> LandScan')
    pop = landscan_annual(year)

    print('  -> EDGAR (emissions)')
    edgar = edgar_annual(year)

    print('  -> EDGAR (flux)')
    flux = flux_annual(year)

    ds = xr.Dataset(
        data_vars=dict(
            xch4             = (('lat', 'lon'), xch4),
            xch4_count       = (('lat', 'lon'), cnt),
            ch4_anom_domain  = (('lat', 'lon'), a_dom),
            ch4_anom_latband = (('lat', 'lon'), a_lat),
            ch4_anom_spatial = (('lat', 'lon'), a_spa),
            u                = (('lat', 'lon'), era['u10']),
            v                = (('lat', 'lon'), era['v10']),
            windspeed        = (('lat', 'lon'), era['windspeed']),
            blh              = (('lat', 'lon'), era['blh']),
            population       = (('lat', 'lon'), pop),
            edgar_emi        = (('lat', 'lon'), edgar),
            edgar_flux       = (('lat', 'lon'), flux),
            africa_mask      = (('lat', 'lon'), africa_mask.astype(np.uint8)),
        ),
        coords=dict(lat=LAT, lon=LON, year=year),
        attrs=dict(
            description='Annual gridded CH4 emission ML inputs over Africa.',
            year=year,
            resolution_deg=C.RES,
        ),
    )
    return ds


def add_flux_to_existing(years):
    """Append (or overwrite) `edgar_flux` in pre-existing training_data_<year>.nc files.
    Lets users add the flux target without rerunning the heavy TROPOMI gridding."""
    for year in years:
        path = C.DATA_DIR / f'training_data_{year}.nc'
        if not path.exists():
            print(f'[skip] {path} does not exist; run full prep for {year}')
            continue
        print(f'[add-flux] {path}')
        with xr.open_dataset(path) as ds:
            ds = ds.load()
        flux = flux_annual(year)
        ds['edgar_flux'] = (('lat', 'lon'), flux)
        tmp = path.with_suffix('.nc.tmp')
        enc = {v: {'zlib': True, 'complevel': 4} for v in ds.data_vars}
        ds.to_netcdf(tmp, encoding=enc)
        tmp.replace(path)
        print(f'    updated  ({path.stat().st_size / 1e6:.1f} MB)')


def main():
    args = sys.argv[1:]
    if args and args[0] == '--add-flux':
        years = [int(a) for a in args[1:]] or C.ALL_YEARS
        add_flux_to_existing(years)
        return

    years = [int(a) for a in args] or C.ALL_YEARS

    print('[mask] rasterising Africa boundary')
    africa_mask = build_africa_mask()
    print(f'        cells inside Africa: {int(africa_mask.sum())}/{NY * NX}')

    print('[era5] opening monthly wind/blh file')
    era_ds = xr.open_dataset(C.ERA_FILE)

    for year in years:
        ds = build_year(year, africa_mask, era_ds)
        out = C.DATA_DIR / f'training_data_{year}.nc'
        enc = {v: {'zlib': True, 'complevel': 4} for v in ds.data_vars}
        ds.to_netcdf(out, encoding=enc)
        print(f'  written {out}  ({out.stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
