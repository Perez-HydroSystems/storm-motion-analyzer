# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Rain-pattern velocity and propagation** (`stormcatalog_analyzer/motion/pattern.py`, `EnlargedConfig.pattern`,
  CLI `enlarged --pattern`). A storm has two motions. The rain mass is the motion of the rain-weighted centroid. The
  rain pattern is the displacement of the rain features from one hour to the next, measured by a storm-masked
  cross-correlation of consecutive hours with quality control (correlation, speed, reversal). The propagation is the
  difference between the two. Two optical-flow estimates are computed as a cross-check (`pattern_robust`).
- **Stall, turn and meander classes** (`stormcatalog_analyzer/motion/linger.py`, `EnlargedConfig.linger_class`, CLI
  `enlarged --classes`). A storm that keeps a preferred direction travels (coherent). A storm that does not is
  classified from its track and core area as a stall, a turn or a meander (column `linger_class`).
- **Analysed hours** (`EnlargedConfig.analysis_hours`, CLI `--analysis-hours`). A track longer than 12 hours is
  reduced to 12 consecutive hours. `"intensity"` (default, as before) takes the hours of largest mean rain rate inside
  the fitted ellipse. `"rate"` takes the hours of largest mean rain rate of the identified storm, and does not need
  the ellipse. `"tile"` takes the hours with most rain of the storm over the tile.
- **Identification by cores** (`EnlargedConfig.core_threshold_mmhr`, CLI `--core-threshold`). With the robust linking
  presets, the storms are identified from cores of a given rain rate, grown into the rain area. Systems joined only
  by light rain stay separate.
- **Completion of AORC outside its coverage** (`stormcatalog_analyzer/completion.py`; `completion=` in
  `run_catalog`, `analyze_catalog_file` and `analyze_catalog_file_variants`; `analyze_event(source_valid=)`). AORC
  has rain only over land, so a storm that is partly over the ocean or beyond the border is cut where the data end.
  A `Completion` builds the tracking field from AORC and a second gridded product outside the AORC coverage, mapped
  to the AORC rain rates by a quantile curve per season. New columns: `rain_source`, `completion_rain_share`.
- **Animations**: a storm dict accepts `nodata` (cells without data in the main product, shaded in grey) and
  `nodata_label`. The README has a new example of one storm tracked with and without the completion.
- **Conditions of the track** (`stormcatalog_analyzer/conditions.py`, `EnlargedConfig.conditions`, CLI
  `--conditions`). Flags for the situations in which the centroid moves for reasons other than the motion of the
  rain: the storm spans or leaves the tracking window, it has two distant pieces, it absorbs another rain area, or
  its core is scattered (`flag_window`, `flag_two_pieces`, `flag_absorbed`, `flag_scattered`, `track_condition`).
- **Linking presets by name** (`tracker="robust:<preset>"`, CLI `enlarged --linking <preset>`). A preset of
  `tracking.robust` needs no registration and works in worker processes.
- **Animations of storm motion** (`stormcatalog_analyzer/plotting/motion_animation.py`):
  `animate_tracking_steps` (one storm in three steps: the rain, the identified storm with its fitted ellipse and
  centroid, and the track with the motion properties), `animate_storm_motion` (one panel per storm at a common map
  scale; `frame_step` for tracks of several days; an independent reference track with `ref_lon`, `ref_lat`,
  `ref_label`) and `animate_two_motions` (the rain mass and the rain pattern of one storm).
- **README**: section "Storm motion at a glance" with the motion properties, the travel / stall / turn / meander
  classes, the two motions of a storm, a storm followed for a week in one run (Hurricane Harvey, 153 hours), and how
  robust the class of one storm is. The example storms and the scripts that make the animations are in
  `docs/animations/`.

### Changed

- The first animation of the README is `docs/animations/tracking_steps.gif`. It replaces
  `storm_tracking_process.gif`, which is removed. The new animation shows all the rain and the outline of the
  identified storm, so the ellipse is seen as a description of the main rain core and not as the storm that is
  tracked.

### Notes

- All the new options are off by default. The default storm table is unchanged from 1.1.0.

## [1.1.0] - 2026-11-24

### Added

- **Enlarged-window tracking of RainyDay events** (`stormcatalog_analyzer/enlarged.py`, CLI
  `stormcatalog-analyzer enlarged` and `systems`). RainyDay screens events tile by tile, and tracking inside the
  tile clips storms at its edge. `run_catalog` tracks each event on the tile enlarged by a margin (default 5°),
  reading the hourly rain field directly (AORC), and selects the storm of the event by the screening circle. Each
  event records the share of rain outside the tile, the valid-data fraction, edge contacts, jumps of the centroid,
  and the comparison with the tile-only result. `assign_system_ids` groups the events of different tiles that
  belong to the same storm system. `tracking.tracking.track_fast` is a vectorised tracker with the same output as
  `track`, approximately 20 times faster.
- **Jump handling** (`EnlargedConfig.variant`): `v0` flags the jumps of the centroid, `v1` analyses the longest
  jump-free segment, and `v2` uses gated linking (speed gate and mass continuity). Other trackers can be plugged in
  with `enlarged.register_tracker`.
- **Robust linking options** (`stormcatalog_analyzer/tracking/robust.py`, all off by default). `track_robust`
  reproduces the standard linking with its default settings and adds: advection of the parent footprint before the
  overlap is measured, a distance gate, a mass-continuity rule, a split rule, merge rules (largest volume, or a
  partition of the merged object among its parents), one-to-one assignment, a fix of the labels at the second hour,
  and identification by cores. `PRESETS` names the combinations; `partition_keepsplit` is the one used in the
  storm-motion paper. `robust.enlarged_tracker` returns a tracker for `enlarged.register_tracker`.
- **Test suite** (`pytest`, `pip install -e .[test]`). `tests/test_regression_v6.py` runs the pipeline on `testing_data` (51 Iowa events) and checks it against the paper's V6 tracking code (`Storm_Motion_CONUS` @ e00e55b, fixture `tests/fixtures/v6_reference_testing_data_B7test.csv`): same retained events, analysed windows and coherence classes, motion descriptors equal to 1e-9. `tests/test_coherence_window.py` checks the analysis window and the coherence test (straight track coherent, U-turn not, zero-length segments dropped, seeded reproducibility, null calibration).
- **Envelope drift of the rain field** (`motion.drift`, `pipeline.summarize_drift` /
  `generate_drift_diagnostics` / `run_drift`, CLI `stormcatalog-analyzer drift [--axis AZ]`).
  The slow, sustained displacement of the whole rain field over an event, as opposed to
  the storm-cell motion of the most-intense window. Method: 6-h block totals, their
  rain-weighted centroids (EPSG:5070), blocks with at least 2% of the event total,
  and a rain-weighted linear trend of x(t) and y(t). Reported for the whole event and for
  its wettest `window_hr` hours (prefix `w{window_hr}_`). Outputs: velocity components,
  speed, compass bearing and package-convention direction, track R², and (with
  `drift.axis_azimuth_deg`) the along- and cross-axis components. Writes
  `storm_drift_<domain>.csv` and `storm_drift_diagnostic_<domain>.png` (drift vectors, and
  empirical CDFs of speed and along-axis drift). Reads each event directly, so every
  catalog event is included (no tracking or selection). An optional `drift.mask_path`
  restricts the centroids to a polygon. New config section `drift` (defaults: `block_hr` 6,
  `min_step_frac` 0.02, `window_hr` 72, `axis_azimuth_deg` null, `projected_crs`
  "EPSG:5070", `mask_path` null). Tests: `tests/test_drift.py` (synthetic translating storms).

- **Directional-coherence test.** `stats.circular.weighted_rayleigh_test` (length-weighted
  Rayleigh test with a Monte Carlo null conditional on the segment lengths; with equal weights it
  reduces to the classical Rayleigh test), `stats.circular.rayleigh_p_unweighted`, and
  `motion.direction.coherence_test`, which tests one centroid track (defined segments only,
  borderline p-values refined with more replicates). `summarize_motion` runs it for every storm,
  with a reproducible seed per `<domain_name>/<event>`, and the properties table gains
  `n_segments`, `r_weighted`, `p_weighted`, `n_sim_used`, `r_unweighted`, `p_unweighted`,
  `tested`, and `coherent`. New config section `coherence` (`n_sim`, `alpha`, `min_segments`,
  `refine_n_sim`, `seed`). The classification describes how concentrated the hourly movement
  directions are; it is not a test of trajectory straightness or tracking accuracy.
- **Analysed-window columns** in the properties table: `n_positions`, `track_positions`
  (whole continuous track), `truncated`, and `window_start`.
- **Direction-probability field options.** `build_storm_motion_grid` accepts
  `motion_source` (`"ellipse"` or `"centroid"`, the precipitation-weighted centroids of the
  storm trajectory), `window` (restrict a storm to its analysed window), and
  `min_segment_length_m`; `calculate_direction_probability_field` also returns `storm_counts`
  (distinct storms per cell). `build_direction_probability_field` takes them from the new
  `direction_grid` keys `motion_source`, `use_analysis_window`, and `min_segment_length_m`. The
  function defaults reproduce the earlier behaviour.
- `motion.min_positions` (default 5): analysed windows with fewer centroid positions are dropped.
- `endpoint_direction_deg` (first-to-last centroid geodesic direction, CCW from E). Legacy
  grid-plane columns `mean_direction_grid_deg`, `angular_variance_grid`,
  `mean_speed_grid_ms`, `trajectory_length_grid_km` are kept for comparison.
- `motion.direction`: `segment_geodesics`, `mean_bearing`, `endpoint_bearing`, `bearing_to_math`,
  `line_length_geodesic`, `mean_speed_geodesic`.
- `mean_ellipse_area_km2` in `storm_properties_<domain>.csv`: area of the fitted ellipse,
  π·(major/2)·(minor/2), computed per time step and averaged over the most-intense window.
  Unlike `storm_area_km2` (all tracked pixels ≥ the rainfall threshold), it describes the
  storm core that the ellipse is fitted to (pixels above each step's median rainfall).

### Fixed

- **`mean_direction_weighted` crashed for stationary tracks.** It now returns `(nan, nan)` when a track has no
  step of non-zero length; `compute_storm_trajectory` unpacks two values.
- **The most-intense window dropped the last centroid and was one field longer for intensity
  and area.** `get_max_accumulated_value(series, '12H')` selected an inclusive window of 13
  hourly fields, while the centroids were sliced `[start:end]` (12 positions, so a track of
  12 or fewer positions lost its last one) and intensity, area and ellipse properties used
  `[start:end + 1]`. `compute_storm_trajectory` now uses `select_analysis_window`: at most
  `intensity_window_hr` consecutive fields with the largest sum of in-ellipse mean rainfall,
  end index exclusive, and the same slice for every descriptor. Effect on the 50 test storms
  with the previous test settings (2 mm/h, 6 h): one more position in every window of a track
  with 12 or fewer fields; mean direction changes by a median of 4.2° (more than 10° in 16
  storms, up to 168° for tracks that turn back); trajectory length +8 % (median); speed,
  angular variance, intensity and area unchanged in median but up to about ±20 % for
  individual storms. The per-event figures already sliced `[start:end)`; the title of
  `plot_storm_track` now shows the last field of the window.
- **Repeated centroids produced spurious segment directions.** pyproj returns ~1e-10 m, not 0,
  for two identical points, so `segment_geodesics` (`dist > 0`) kept these segments with an
  arbitrary azimuth. Segments shorter than `MIN_SEGMENT_LENGTH_M = 1 m` now have no direction
  (they still count for speed and track length; `line_length_geodesic` uses every segment).
- **`circular_trend_permutation_test` underestimated the angular rate.** The rate multiplied
  the U/V slopes by the unit mean vector, i.e. divided by the mean resultant length R̄ instead
  of R̄²; it is now `(V̄ U′ − Ū V′) / (Ū² + V̄²)`. The result also reports
  `mean_resultant_length` and `rate_stable` (R̄ ≥ 0.3), since the rate is unstable for widely
  spread directions. p-values are unchanged.

- **Moments ellipse fit (`fit_ellipse_to_rainfall`, the default `ellipse_fit_method = "moments"`)
  used inconsistent moments.** `m00` and the centroid were computed from the thresholded
  rainfall field, but the second central moments (`mu20`, `mu02`, `mu11`) summed the
  unthresholded field, so they were not weighted variances of either field and the ellipse
  was inflated. All moments now use the thresholded field.
  Because the ellipse also masks the rainfall used for `mean_intensity_mmh` (which selects
  the most-intense window), results produced with the moments fit change. On the Iowa and
  Texas 24 h catalogs (median per storm): major axis −13 to −14 %, minor axis −20 %,
  elongation ratio +7 to +8 %, mean intensity and total rainfall +17 %, and the most-intense
  window moves for ~6 % of storms. Area, speed, and direction change only for those storms.
  Outputs generated with v1.0.0 and the moments fit should be regenerated.
- **`tracking.overlap_ratio_threshold`, `tracking.dry_spell_hr`, and `selection.min_area_fraction`
  were ignored.** They were validated in the config but `storm_tracking_event` and
  `continuos_storm` used hardcoded values (`0.2`, `0`, `0.05`). They are now passed through by
  `run_catalog_tracking` and `track_one_event` (new keyword arguments `ratio_threshold`,
  `dry_spell_time`, `area_fraction`, defaulting to the old values). Results are unchanged for
  configs that use the defaults.
- **Storm area used a hardcoded 1/24° pixel size.** `continuos_storm` and
  `storm_tracking_features` assumed 0.04166° cells, but catalogs on the AORC 1/30° grid
  (including `testing_data/`) have 0.03333° cells, so each pixel was counted as
  (0.04166/0.03333)² = 1.5625× its real area. The cell size is now read from the catalog
  coordinates (`compute_pixel_area`). Only `storm_area_km2` changes (×0.64 on 1/30° grids);
  the area-weighted mean rainfall and the `min_area_fraction` test are ratios and were
  unaffected.
- **`mean_ellipse_angle_deg` was an arithmetic mean of axial angles.** Hourly ellipse
  orientations are axis angles in (−90°, 90°], where +89° and −89° are both nearly
  north–south, but they were averaged with `np.nanmean`, which returns ~0° (east–west) for
  such storms. The per-storm value is now the axial circular mean (angles doubled, circular
  mean, halved), still in (−90°, 90°]. On the Iowa and Texas 24 h catalogs about a third of
  storms change by more than 10° and ~15 % by more than 30° (up to ~85°); the catalog-level
  orientation consistency was overstated (e.g., Iowa resultant length 0.58 → 0.30).
  `mean_direction_deg` (direction of motion) was already a circular mean and is unchanged.

### Changed

- **Defaults follow the settings of the storm-motion paper (CONUS, AORC):**
  `selection.min_duration_hr` 6 → 5, `direction_grid.cell_size_km` 50 → 20,
  `direction_grid.motion_source = "centroid"`, `use_analysis_window = true`,
  `min_segment_length_m = 1.0`, and `configs/testing_data.json` uses
  `rainfall_threshold_mmhr = 0.5` (was 2) with these values. With the test catalog, all 51
  events are retained (50 before) and 14 (27.5 %) are classified as directionally coherent.
- **`duration_hours` is now the elapsed time between the first and last centroid of the window**
  (`n_positions − 1`); it previously counted the fields of the inclusive window. `end_time` is
  the time of the last field of the window.

- **Storm-motion directions are now geodesic bearings relative to true north.**
  Before, directions came from `arctan2(dy, dx)` in the EPSG:2163 plane, so they
  were measured from *grid* north. That differs from true north by the local
  meridian convergence: about 0° at 100°W, about 4–5° in Iowa, and up to about
  20° at the CONUS edges. The result was a rotation that depended on the tile.
  Direction, speed, trajectory length, and angular variance now come from
  WGS84 geodesics (`pyproj.Geod`) between centroid lon/lat.
- `storm_properties_<domain>.csv`: `mean_direction_deg` and
  `mean_direction_vector_deg` keep the counterclockwise-from-east convention
  (0° = E, 90° = N), now relative to true east/north and in [0, 360).
  Figure labels read "° CCW from E".
- The motion grid (`build_storm_motion_grid`, `build_trajectory_direction_grid`)
  assigns geodesic `bearing_deg`/`direction_deg`. `u`/`v` remain
  projected-plane unit vectors, used for drawing on EPSG:2163 maps.
- Direction arrows on the lon/lat maps are drawn along the true bearing.

## [1.0.0] - 2026-07-15

First stable public release.

### Added

- Storm detection from NetCDF gridded rainfall data via rainfall thresholding,
  8-connectivity connected-component labeling, and morphological
  dilation/erosion (`stormcatalog_analyzer/tracking/identification.py`).
- Overlap-based Lagrangian storm tracking adapted from the STEP protocol
  (`stormcatalog_analyzer/tracking/tracking.py`).
- Storm characterization: precipitation-weighted centroids, moment-based
  ellipse fitting, trajectory, translation speed, direction, angular variance,
  intensity (mean/peak/total rainfall), and spatial morphology metrics.
- Catalog-level pipeline (`stormcatalog_analyzer/pipeline.py`) producing a
  per-storm properties CSV, diagnostic figures (trajectory map, wind rose,
  direction vectors, statistics pairplot), and a per-cell direction-probability
  field.
- Command-line interface (`stormcatalog-analyzer diagnostics|event`) and
  `run_diagnostics.py` entry script, driven by a single JSON config.
- Notebooks for catalog-level (`notebooks/storm_motion_catalog.ipynb`) and
  per-event (`notebooks/storm_motion_event.ipynb`) analysis.
- Demo storm catalog (RainyDay output built from NOAA AORC rainfall data) and
  transposition domain under `testing_data/`.
- Conda (`environment.yml`) and pip (`requirements.txt`) dependency
  specifications.

[1.1.0]: https://github.com/Perez-HydroSystems/storm-motion-analyzer/releases/tag/v1.1.0
[1.0.0]: https://github.com/Perez-HydroSystems/storm-motion-analyzer/releases/tag/v1.0.0
