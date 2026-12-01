"""Completion of the AORC field outside its coverage with a second rainfall product, for the tracking only.

AORC has rain only on land (at most 20-45 km offshore, part of Canada and Mexico, nothing south of 25N). Near the
coast and the borders the tracked storm is cut where the data end, and its rain-mass centroid is confined to the land.
A :class:`Completion` builds the tracking field of an event on the AORC 1/30-degree lattice continued beyond the AORC
grid: AORC where it has data, and the second product, mapped to the AORC rain distribution, in the cells without AORC
data and in a seam of a few cells inside the AORC edge (a hard switch; blending the two products would make double
images where they disagree by 10-30 km).

The second product (here IMERG V07 Final, 0.1 degree, hour mean of two half-hours) is placed on the lattice by nearest
cell, without interpolation (interpolation adds weak-rain area). Its rates are mapped to AORC by a quantile curve per
season (``qmap``: rates of AORC at the quantiles of the product on the edges ``bins``; above the last edge the curve
is extended linearly through the origin).

The tracker then receives ``source_valid`` (True where AORC has data): the storm is chosen from the rain of the
screening circle inside the AORC coverage, the analysed hours are those with most storm rain over the tile inside the
coverage, and the flags of missing data (``nodata_touch_hours``, ``valid_frac_storm``) keep reporting the AORC edge.

    from stormcatalog_analyzer.completion import Completion, NpzHourStore
    comp = Completion(product=NpzHourStore(...), aorc_lat=..., aorc_lon=..., aorc_nodata=..., qmap=..., bins=...)
    fld, source_valid = comp.field(aorc_dir, times, west, south, east, north, season)
    # source_valid is None when the product lacks an hour of the event: the field is then AORC only, as without
    # completion.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
from scipy import ndimage

SEASONS = ("DJF", "MAM", "JJA", "SON")
_EPS = 1e-6


@dataclass
class GridProduct:
    """A rainfall product on a regular grid: ascending cell centres ``lat`` and ``lon`` and ``hour(end)``, the field
    (lat, lon) in mm/h for the hour ENDING at ``end`` (the AORC stamp), NaN = no data, or None if the hour is
    missing."""
    name: str
    lat: np.ndarray
    lon: np.ndarray
    hour: Callable[[pd.Timestamp], Optional[np.ndarray]]


def NpzHourStore(folder, lat, lon, name: str = "IMERG V07 Final") -> GridProduct:
    """Hourly store of one .npz file per hour (``<folder>/<YYYY>/imerg_<YYYYmmddHH of the START of the hour>.npz``,
    array ``rain100``: int16 mm/h x 100, negative = no data; rows south to north)."""
    folder = Path(folder)

    def hour(end):
        start = pd.Timestamp(end) - pd.Timedelta(hours=1)
        f = folder / f"{start:%Y}" / f"imerg_{start:%Y%m%d%H}.npz"
        if not f.exists():
            return None
        a = np.load(f)["rain100"].astype("f4")
        return np.where(a < 0, np.nan, a / 100.0)

    return GridProduct(name, np.asarray(lat, float), np.asarray(lon, float), hour)


def extended_lattice(aorc_lat, aorc_lon, west, south, east, north):
    """Latitudes and longitudes of the AORC lattice inside the box, continued by whole cells beyond the AORC grid."""
    out = []
    for A, lo, hi in ((np.asarray(aorc_lat, float), south, north), (np.asarray(aorc_lon, float), west, east)):
        d = (A[-1] - A[0]) / (len(A) - 1)
        k0, k1 = int(np.ceil((lo - A[0]) / d - _EPS)), int(np.floor((hi - A[0]) / d + _EPS))
        k = np.arange(k0, k1 + 1)
        out.append(np.where((k >= 0) & (k < len(A)), A[np.clip(k, 0, len(A) - 1)], A[0] + k * d))
    return out[0], out[1]


def on_lattice(a, aorc_lat, aorc_lon, lat, lon, fill):
    """A (ny, nx) array of the AORC grid on the (possibly extended) lattice; ``fill`` outside the grid."""
    dj = (aorc_lat[-1] - aorc_lat[0]) / (len(aorc_lat) - 1)
    di = (aorc_lon[-1] - aorc_lon[0]) / (len(aorc_lon) - 1)
    j, i = np.rint((lat - aorc_lat[0]) / dj).astype(int), np.rint((lon - aorc_lon[0]) / di).astype(int)
    okj, oki = (j >= 0) & (j < len(aorc_lat)), (i >= 0) & (i < len(aorc_lon))
    out = np.full((len(lat), len(lon)), fill, np.asarray(a).dtype)
    out[np.ix_(okj, oki)] = np.asarray(a)[np.ix_(j[okj], i[oki])]
    return out


def nearest(product: GridProduct, times, lat, lon) -> Optional[np.ndarray]:
    """The product at the AORC stamps ``times`` on the lattice cells, by nearest cell (NaN outside its grid); None if
    an hour is missing."""
    dl, dn = product.lat[1] - product.lat[0], product.lon[1] - product.lon[0]
    ri = np.rint((lat - product.lat[0]) / dl).astype(int)
    ci = np.rint((lon - product.lon[0]) / dn).astype(int)
    okr, okc = (ri >= 0) & (ri < len(product.lat)), (ci >= 0) & (ci < len(product.lon))
    out = np.full((len(times), len(lat), len(lon)), np.nan, "f4")
    for n, t in enumerate(pd.to_datetime(np.asarray(times))):
        a = product.hour(t)
        if a is None:
            return None
        sub = np.full((len(lat), len(lon)), np.nan, "f4")
        sub[np.ix_(okr, okc)] = a[np.ix_(ri[okr], ci[okc])]
        out[n] = sub
    return out


def quantile_map(x, y, bins):
    """Rates ``x`` of the product mapped to AORC by the curve ``y`` on ``bins`` (linear above the last edge)."""
    x = np.asarray(x)
    out = np.interp(x, bins, y).astype("f4")
    out = np.where(x > bins[-1], y[-1] * x / bins[-1], out)
    return np.where(np.isfinite(x), np.where(x <= 0, 0.0, out), np.nan).astype("f4")


@dataclass
class Completion:
    """AORC completed with ``product`` outside the AORC coverage (see the module docstring).

    aorc_lat, aorc_lon   ascending centres of the AORC grid
    aorc_nodata          (len(aorc_lat), len(aorc_lon)) bool, True where AORC never has data (static coverage)
    qmap                 {season: AORC rates at ``bins``}, seasons DJF, MAM, JJA, SON
    seam_cells           cells inside the AORC edge also taken from the product (hard switch)
    """
    product: GridProduct
    aorc_lat: np.ndarray
    aorc_lon: np.ndarray
    aorc_nodata: np.ndarray
    qmap: dict
    bins: np.ndarray
    seam_cells: int = 3

    def __post_init__(self):
        self.aorc_lat, self.aorc_lon = np.asarray(self.aorc_lat, float), np.asarray(self.aorc_lon, float)
        self.aorc_nodata = np.asarray(self.aorc_nodata, bool)
        assert self.aorc_nodata.shape == (len(self.aorc_lat), len(self.aorc_lon)), self.aorc_nodata.shape
        assert set(self.qmap) >= set(SEASONS), sorted(self.qmap)

    @property
    def name(self) -> str:
        return self.product.name

    def from_product(self, lat, lon) -> np.ndarray:
        """Cells of the lattice taken from the product: no AORC data, plus the seam."""
        nod = on_lattice(self.aorc_nodata, self.aorc_lat, self.aorc_lon, lat, lon, True)
        return ndimage.binary_dilation(nod, iterations=self.seam_cells) if self.seam_cells else nod

    def complete(self, aorc_fld, west, south, east, north, season):
        """(Field, source_valid) from an AORC field read on the box (clipped to the AORC grid); (aorc_fld, None)
        when the product lacks an hour."""
        from .enlarged import Field
        lat, lon = extended_lattice(self.aorc_lat, self.aorc_lon, west, south, east, north)
        cand = nearest(self.product, aorc_fld.times, lat, lon)
        if cand is None:
            return aorc_fld, None
        rain = np.full((len(aorc_fld.times), len(lat), len(lon)), np.nan)
        j0, i0 = int(np.argmin(np.abs(lat - aorc_fld.lat[0]))), int(np.argmin(np.abs(lon - aorc_fld.lon[0])))
        if abs(lat[j0] - aorc_fld.lat[0]) > 1e-6 or abs(lon[i0] - aorc_fld.lon[0]) > 1e-6:
            raise ValueError("the AORC field is not on the AORC lattice")
        rain[:, j0:j0 + len(aorc_fld.lat), i0:i0 + len(aorc_fld.lon)] = aorc_fld.rain
        sout = self.from_product(lat, lon)
        qm = quantile_map(cand, self.qmap[season], self.bins)
        blend = np.where(sout[None], qm, rain)
        return Field(blend.astype(float), lat, lon, aorc_fld.times, aorc_fld.missing_hours), ~sout

    def field(self, aorc_dir, times, west, south, east, north, season):
        """Read AORC on the box and complete it (``complete``)."""
        from .enlarged import read_aorc_field
        return self.complete(read_aorc_field(aorc_dir, times, west, south, east, north), west, south, east, north,
                             season)
