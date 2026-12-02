"""Make the example of the README section on rainfall products that end at the coast: one storm tracked twice, on the
main product alone (AORC, which has no rain over the ocean) and on the main product completed with a second gridded
product outside its coverage (``completion``).

    python docs/animations/extract_edge_example.py <AORC folder> <catalog event file> <tile> <storm_uid> <helper folder>

``<helper folder>`` holds a module ``edge_field`` whose ``completion_for(tile)`` returns the
``stormcatalog_analyzer.completion.Completion`` of the study (IMERG V07 Final, mapped to the AORC rain rates by
quantile mapping; see ``completion.py`` for how to build one for other products). Both runs use the tile enlarged by
15 degrees, the linking preset ``partition_keepsplit`` and the 12 hours with most storm rainfall over the tile. The
file written in ``docs/animations/data`` holds, for each run, the hourly rain, the storm core and the rain-mass track
in the same window, and the cells without AORC data.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from stormcatalog_analyzer import enlarged as E

OUT = Path(__file__).resolve().parent / "data"
MARGIN = 15.0
HALF = (800.0, 600.0)                                        # half size of the window kept (km, east and north)


def track(ev, fld, cfg, tile, source_valid=None):
    """The storm of the event on one field: (row, hours, storm mask of every hour of the field)."""
    kw = {} if source_valid is None else {"source_valid": source_valid}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        row, _ = E.analyze_event(ev, fld, cfg, tile=tile, with_tile=False, return_footprints=False, keep_private=True, **kw)
    labels = row.pop("_labels")
    rain0 = np.nan_to_num(fld.rain, nan=0.0)
    r0, c0 = int(np.argmin(np.abs(fld.lat - ev.lat[0]))), int(np.argmin(np.abs(fld.lon - ev.lon[0])))
    circle = np.zeros(rain0.shape[1:])
    circle[r0:r0 + len(ev.lat), c0:c0 + len(ev.lon)] = ev.circle_on_tile()
    if source_valid is not None:
        circle = circle * source_valid                       # the screening circle counts cells of the main product
    k, _ = E.select_circle_storm(E.track_table(labels, rain0, E.pixel_area_km2(fld.lat, fld.lon), circle))
    position = {pd.Timestamp(t): i for i, t in enumerate(pd.to_datetime(fld.times))}
    hrs = np.array([position[pd.Timestamp(t)] for t in row["big_track_time"]])
    return row, hrs, labels == k


def main(aorc, event_file, tile, uid, helper):
    sys.path.insert(0, str(helper))
    import edge_field as F
    ev = E.read_catalog_event(Path(event_file))
    cfg = E.EnlargedConfig(margin_deg=MARGIN, tracker="robust:partition_keepsplit", analysis_hours="tile")
    box = E.tile_bounds_with_margin(ev, MARGIN)
    fld, valid, afld = F.read(E, ev, Path(aorc), *box, tile)             # completed field, cells with AORC data, AORC
    assert valid is not None, "no completion for this event"
    j0 = int(np.argmin(np.abs(fld.lat - afld.lat[0])))
    i0 = int(np.argmin(np.abs(fld.lon - afld.lon[0])))
    runs = {}
    for name, f, sv in (("aorc", afld, None), ("completed", fld, valid)):
        row, hrs, mask = track(ev, f, cfg, tile, sv)
        rain = np.nan_to_num(f.rain, nan=0.0)
        if name == "aorc":                                               # on the lattice of the completed field
            full_r, full_m = np.zeros(fld.rain.shape, "float32"), np.zeros(fld.rain.shape, bool)
            full_r[:, j0:j0 + len(afld.lat), i0:i0 + len(afld.lon)] = rain
            full_m[:, j0:j0 + len(afld.lat), i0:i0 + len(afld.lon)] = mask
            rain, mask = full_r, full_m
        runs[name] = (row, hrs, rain, mask)
    tl = np.concatenate([np.asarray(r[0]["big_track_lon"], float) for r in runs.values()])
    ta = np.concatenate([np.asarray(r[0]["big_track_lat"], float) for r in runs.values()])
    lon0, lat0 = 0.5 * (tl.min() + tl.max()), 0.5 * (ta.min() + ta.max())
    jj = np.flatnonzero(np.abs((fld.lat - lat0) * 111.32) <= HALF[1])
    ii = np.flatnonzero(np.abs((fld.lon - lon0) * 111.32 * np.cos(np.radians(lat0))) <= HALF[0])
    out = dict(lat=fld.lat[jj], lon=fld.lon[ii], center=np.array([lon0, lat0]), tile=str(tile),
               tile_bounds=np.array(ev.tile_bounds), nodata=np.packbits(~valid[np.ix_(jj, ii)], axis=None),
               grid=np.array([len(jj), len(ii)]))
    for name, (row, hrs, rain, mask) in runs.items():
        r = np.round(rain[hrs][:, jj][:, :, ii] * 16)                    # stored in multiples of 1/16 mm/h
        m = mask[hrs][:, jj][:, :, ii]
        out.update({f"{name}_rain16": r.astype("uint16"), f"{name}_mask": np.packbits(m, axis=None),
                    f"{name}_shape": np.array(m.shape),
                    f"{name}_time": np.array(row["big_track_time"]).astype("datetime64[h]").astype(str),
                    f"{name}_track_lon": np.asarray(row["big_track_lon"], float),
                    f"{name}_track_lat": np.asarray(row["big_track_lat"], float),
                    f"{name}_direction_deg": float(row["big_direction_deg"]),
                    f"{name}_net_speed_ms": float(row["big_net_speed_ms"]),
                    f"{name}_path_speed_ms": float(row["big_path_speed_ms"]),
                    f"{name}_angular_variance": float(row["big_angular_variance"]),
                    f"{name}_coherent": bool(row["big_coherent"])})
        print(name, m.shape, "coherent" if row["big_coherent"] else "non-coherent", f"net {row['big_net_speed_ms']:.1f} m/s",
              f"direction {row['big_direction_deg']:.0f}", str(out[f"{name}_time"][0]), "to", str(out[f"{name}_time"][-1]))
    if "completion_rain_share" in runs["completed"][0]:
        out["completion_rain_share"] = float(runs["completed"][0]["completion_rain_share"])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"edge_{uid}.npz", **out)
    print(f"{(OUT / f'edge_{uid}.npz').stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main(*sys.argv[1:6])
