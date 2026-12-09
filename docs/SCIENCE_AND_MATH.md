# Science, Geodesy & Mathematical Report

This document details the physical models, geospatial data pipelines, scoring equations, route optimization algorithms, and 3D WebGL math implemented across `api/` and `frontend/`.

---

## Table of Contents

1. [Lunar Geodesy & 3D Coordinate Transformations](#1-lunar-geodesy--3d-coordinate-transformations)
2. [Remote DEM Streaming & Topographic Hazard Extraction](#2-remote-dem-streaming--topographic-hazard-extraction)
3. [Terrain Safety Scoring Model](#3-terrain-safety-scoring-model)
4. [360° Spherical Geometry Horizon Ray-Casting](#4-360-spherical-geometry-horizon-ray-casting)
5. [Orbital Ephemeris & Line-of-Sight Visibility Physics](#5-orbital-ephemeris--line-of-sight-visibility-physics)
6. [3D Spatial Indexing, Rover Orienteering & Science Score](#6-3d-spatial-indexing-rover-orienteering--science-score)
7. [Lambertian Hillshade Rover Traverse Rendering](#7-lambertian-hillshade-rover-traverse-rendering)
8. [Multi-Criteria Decision-Making (MCDM) & Gemini AI Synthesis](#8-multi-criteria-decision-making-mcdm--gemini-ai-synthesis)
9. [3D WebGL Globe Displacement & Raycasting](#9-3d-webgl-globe-displacement--raycasting)
10. [Offline Data Pipeline & Schemas](#10-offline-data-pipeline--schemas)

---

## 1. Lunar Geodesy & 3D Coordinate Transformations

The Moon is modeled as a reference sphere of mean volumetric radius (`R_MOON_KM = 1737.4` km, `R_MOON_M = 1,737,400.0` m).

### Selenographic to 3D Cartesian (Body-Fixed) Projection

Standard 2D equirectangular metrics $(\Delta\phi, \Delta\lambda)$ suffer from meridian convergence near the lunar poles ($\cos\phi \to 0$ as $\phi \to \pm 90^\circ$) and antimeridian wrap-around discontinuities at $\lambda = \pm 180^\circ$. In `api/analysis/inspect_point.py` (`latlon_to_xyz`) and `raw_data/`, selenographic latitude $\phi \in [-90^\circ, 90^\circ]$ and east-positive longitude $\lambda \in [-180^\circ, 180^\circ]$ are projected onto 3D body-fixed coordinates $(x, y, z) \in \mathbb{R}^3$ (km):

$$x = R_{\text{moon}} \cos\phi \cos\lambda, \qquad y = R_{\text{moon}} \cos\phi \sin\lambda, \qquad z = R_{\text{moon}} \sin\phi$$

### 3D Chord Distance & `cKDTree` Range Queries

Two surface points $\mathbf{p}_1, \mathbf{p}_2$ separated by geodesic arc distance $d_{\text{surface}}$ subtend central angle $\Delta\sigma = d_{\text{surface}} / R_{\text{moon}}$ and 3D Euclidean chord distance:

$$d_{\text{chord}} = \|\mathbf{p}_1 - \mathbf{p}_2\|_2 = 2 R_{\text{moon}} \sin\left(\frac{d_{\text{surface}}}{2 R_{\text{moon}}}\right)$$

For local rover traverse radii ($r_{\max} \le 50\text{ km} \ll R_{\text{moon}}$), $d_{\text{chord}}$ agrees with $d_{\text{surface}}$ to better than $0.0035\%$, enabling exact, polar-singularity-free spatial queries with `scipy.spatial.cKDTree`.

### Raster Map Projections

When `inspect_point.py` and `render_route_map.py` sample NASA LRO LOLA Digital Elevation Models:

- **South Polar Region ($\phi \le -80^\circ$):** Queries the Polar Stereographic DEM (`raw_data/south_pole/LDEM_80S_80MPP_ADJ.tiff` if available locally, falling back to `ldem_64.tif` via HTTPS `/vsicurl/`). Selenographic $(\lambda, \phi)$ is projected into planar metric coordinates via `rasterio.warp.transform("+proj=longlat +R=1737400 +no_defs", src.crs, ...)` and mapped to pixel indices via `src.index(x, y)`.
- **Global Coverage ($|\phi| < 80^\circ$ / North Pole):** Queries `raw_data/ldem_64.tif`, `raw_data/ldem_16.tif`, or streams `https://svs.gsfc.nasa.gov/vis/a000000/a004700/a004720/ldem_64.tif` on demand.

---

## 2. Remote DEM Streaming & Topographic Hazard Extraction

In `api/analysis/inspect_point.py` (`inspect_site_terrain`):

1. **Deduplicated Cache Lookup (`_find_nearby_existing_site`):** Searches the 52,090 precomputed baseline sites (`processed_data/landing_sites.csv`) and custom user sites (`processed_data/user_inspected_sites.csv`) within `dedup_radius_km = 0.15` km. Hits return in $< 2\text{ ms}$ without network I/O.
2. **HTTP Range `/vsicurl/` Streaming:** On cache miss, `rasterio` opens `/vsicurl/https://...` with `GDAL_HTTP_MULTIRANGE=YES` and `GDAL_HTTP_MERGE_CONSECUTIVE_RANGES=YES`, reading only the bounded pixel window `rasterio.windows.Window(pc0, pr0, w, h)` covering the landing dispersion radius (`area_radius_m`, defaulting to `250 m` on projected polar DEMs or `1.5 * res_m` on global DEMs).
3. **2D Surface Slope & Roughness:** Given patch elevations $z(i, j)$ in meters with pixel spacing $\Delta y = \text{res}_m$ and $\Delta x = \max(100\text{ m}, \text{res}_m \cos\phi)$ (or $\text{res}_m$ when projected), orthogonal partial derivatives are computed via `numpy.gradient(patch, res_m, dx_m)`:

$$\theta(i, j) = \arctan\left(\sqrt{\left(\frac{\partial z}{\partial x}\right)^2 + \left(\frac{\partial z}{\partial y}\right)^2}\right) \times \frac{180^\circ}{\pi}$$

From the patch $\Omega$, the pipeline extracts:

$$\text{elevation\_m} = \bar{z}_\Omega, \qquad \text{max\_slope\_deg} = \max_{(i,j)\in\Omega} \theta(i, j), \qquad \text{mean\_slope\_deg} = \frac{1}{|\Omega|} \sum_{(i,j)\in\Omega} \theta(i, j)$$

$$\text{roughness\_m} = \sqrt{\frac{1}{|\Omega|} \sum_{(i,j)\in\Omega} \big(z(i, j) - \bar{z}_\Omega\big)^2}$$

---

## 3. Terrain Safety Scoring Model

Implemented in `api/analysis/score_calculator.py` (`calculate_safety_score_vectorized` and `calculate_safety_score`), the terrain safety score $s_{\text{safety}} \in [0.0, 1.0]$ evaluates touchdown stability against the chosen lander hardware constraints:

### Feasibility Gate

A candidate site must satisfy all three hard lander engineering limits:

$$\text{max\_slope\_deg} \le \theta_{\max,\text{lim}}, \qquad \text{mean\_slope\_deg} \le \theta_{\text{mean},\text{lim}}, \qquad \text{roughness\_m} \le R_{\text{lim}}$$

If any limit is exceeded, the site is marked infeasible (`s_safety = 0.0`, and excluded when `filter_infeasible=True`).

### Normalized Margin Aggregation

For feasible sites, linear safety margins are computed as:

$$m_{\max} = \operatorname{clip}\left(1 - \frac{\text{max\_slope\_deg}}{\theta_{\max,\text{lim}}},\; 0,\; 1\right), \quad m_{\text{mean}} = \operatorname{clip}\left(1 - \frac{\text{mean\_slope\_deg}}{\theta_{\text{mean},\text{lim}}},\; 0,\; 1\right), \quad m_{\text{rough}} = \operatorname{clip}\left(1 - \frac{\text{roughness\_m}}{R_{\text{lim}}},\; 0,\; 1\right)$$

Slope sub-score and composite safety score (`slope_weight` $\alpha = 0.60$ by default):

$$s_{\text{slope}} = 0.65\, m_{\max} + 0.35\, m_{\text{mean}}$$

$$s_{\text{safety}} = \alpha\, s_{\text{slope}} + (1 - \alpha)\, m_{\text{rough}}$$

Default parameters: $\theta_{\max,\text{lim}} = 15.0^\circ$, $\theta_{\text{mean},\text{lim}} = 10.0^\circ$, $R_{\text{lim}} = 25.0\text{ m}$, $\alpha = 0.60$.

---

## 4. 360° Spherical Geometry Horizon Ray-Casting

At lunar polar latitudes ($|\phi| > 80^\circ$), the Sun and Earth remain near $0^\circ$ elevation, and lunar curvature drops the horizon by $\approx d^2 / (2 R_{\text{moon}}) \approx 1,840\text{ m}$ at $d = 80\text{ km}$. Flat-tangent approximations severely overestimate terrain occlusion, so `api/analysis/inspect_point.py` (`inspect_site_horizon`) performs **spherical trigonometry ray-casting** out to `HORIZON_MAX_DIST_M = 80,000 m`:

```text
       Observer (r0 = R_moon + z0)          Target Terrain (r1 = R_moon + z1)
                * - - - - - - - - - - - - - *
                | \  alpha (Elevation)    /
                |  \                     /
                |   *-------------------*  Local Horizontal Tangent Plane
             r0 |  /                   / r1
                | /  delta = d / R    /
                *--------------------*
                   Lunar Center
```

1. **Radial Sampling Grid:** Across all 360 azimuths $\psi \in \{0^\circ, 1^\circ, \dots, 359^\circ\}$, geodesic rays sample step distances $d_m$:
   - Every $250\text{ m}$ from $\max(\text{res}_m, 150\text{ m})$ out to $5,000\text{ m}$ (near-field rim accuracy)
   - Every $1,250\text{ m}$ from $5,000\text{ m}$ out to $80,000\text{ m}$ (distant massifs)
2. **Bilinear DEM Sampling:** Sample coordinates $(r, c)$ (planar offsets on projected polar DEMs, or spherical forward geodesic coordinates $(\phi_2, \lambda_2)$ on equirectangular DEMs) are interpolated via `scipy.ndimage.map_coordinates(..., order=1)`.
3. **Exact Spherical Elevation Angle:** With central angle $\delta_m = d_m / R_{\text{moon}}$, $r_0 = R_{\text{moon}} + z_0$, and $r_1 = R_{\text{moon}} + z_1$:

$$\alpha(\psi, d_m) = \operatorname{atan2}\big(r_1 \cos\delta_m - r_0,\; r_1 \sin\delta_m\big) \times \frac{180^\circ}{\pi}$$

4. **Horizon Mask:** $H(\psi) = \max_{d_m} \alpha(\psi, d_m)$ yields the 360-element profile $\mathbf{H} = [H(0^\circ), \dots, H(359^\circ)]$.
5. **Binary `.npz` Caching:** Baseline horizons (`processed_data/landing_site_horizons.csv`, 52,090 sites) are compiled automatically on first read into `landing_site_horizons_cache.npz` for millisecond lookups.

---

## 5. Orbital Ephemeris & Line-of-Sight Visibility Physics

### Single-Site Exact Ephemeris (`api/analysis/horizon.py` & `api/main.py`)

For any requested site and mission window $[t_{\text{start}}, t_{\text{end}}]$:

1. `GetHorizonsEphemeris` queries `https://ssd.jpl.nasa.gov/api/horizons.api` with `CENTER='coord@301'`, `COORD_TYPE='GEODETIC'`, `SITE_COORD='lon,lat,alt_km'`, `QUANTITIES='4'`, `COMMAND='10'` (Sun), and `COMMAND='399'` (Earth).
2. Resolution adapts automatically to window duration (`minute`, `hour`, `day`, `month`, or `year`).
3. `api/main.py` linearly interpolates (`numpy.interp`) the wrapped 360° horizon profile $H(\psi)$ at each ephemeris azimuth $\psi_{\text{body}}(t_k) \bmod 360^\circ$ and computes the unobstructed Line-of-Sight visibility fraction $s_{\text{sun}}, s_{\text{earth}} \in [0.0, 1.0]$:

$$s_{\text{body}} = \frac{1}{K} \sum_{k=1}^{K} \mathbb{I}\Big(\theta_{\text{body}}(t_k) > H\big(\psi_{\text{body}}(t_k)\big)\Big)$$

### Fast 52,090-Site Batch Heuristic (`api/analysis/score_calculator.py`)

Calling external JPL APIs 104,000 times during real-time parameter sweeps is infeasible. Instead, `GET /api/sites/scores` uses `calculate_astronomical_scores_batch` to screen all 52,090 candidates in milliseconds:
- **Earth Visibility ($s_{\text{earth}}$):** Nearside cosine factor accounting for $\pm 8^\circ$ libration: $\operatorname{clip}\big((\cos\phi\cos\lambda + 0.14) / 0.28,\; 0,\; 1\big)$.
- **Solar Illumination ($s_{\text{sun}}$):** Polar elevation illumination gradient ($|\phi| \ge 80^\circ$) attenuated by local rim slope obstruction $\operatorname{clip}(1 - \text{max\_slope\_deg}/45^\circ, 0.35, 1.0)$, with $0.50$ baseline at mid-latitudes.

Top-ranked candidates returned by `/api/sites/scores` are then queried against live JPL Horizons when added to the dashboard.

---

## 6. 3D Spatial Indexing, Rover Orienteering & Science Score

Implemented in `api/analysis/scores_calculator.py` (`solve_best_rover_route_with_path`) and `api/analysis/score_calculator.py` (`calculate_ssi_score`):

1. **Spatial Ball Filter:** All 12,357 Sites of Scientific Interest (`processed_data/ssis.csv`) are indexed in a 3D `cKDTree`. Candidate SSIs are filtered by `search_r = r_max_km` (or `0.5 * r_max_km` when `return_to_lander=True`).
2. **Greedy Construction + 2-Opt Route Optimization:** Up to `max_stops = 20` targets, the rover selects an ordered route $\pi = (v_1, \dots, v_L)$ respecting total distance budget $D(\pi) \le r_{\max}$ (including return leg to the lander if enabled).
   - Greedy step maximizes marginal decayed science gain per kilometer:

     $$\frac{v_j \cdot \exp(-k_{\text{decay}} \cdot d_{\text{cum}, j})}{\max(0.05,\; d_{\text{step}})}$$

   - A 2-opt segment-reversal pass untangles path crossings while verifying total distance stays within $r_{\max}$.
   - Cumulative route science weight:

     $$W_{\text{raw}}(\pi) = \sum_{k=1}^{L} v_{v_k} \exp\big(-k_{\text{decay}} \cdot d_{\text{cum}, k}\big)$$

3. **Exponential Half-Saturation Normalization:** Maps $W_{\text{raw}} \in [0, \infty)$ into $s_{\text{science}} \in [0.0, 1.0)$ where $W_{\text{raw}} = H_{1/2}$ (`science_half_sat = 5.0` by default) gives exactly $0.50$:

$$s_{\text{science}} = 1 - \exp\left(-\frac{\ln 2 \cdot W_{\text{raw}}}{H_{1/2}}\right)$$

---

## 7. Lambertian Hillshade Rover Traverse Rendering

`GET /api/site/route-map` (`api/analysis/render_route_map.py`) renders a borderless PNG in memory (`io.BytesIO`, Matplotlib `Agg` backend):

1. Streams the DEM patch bounding $\max(2.5\text{ km},\; 1.35\, r_{\max})$.
2. Applies `matplotlib.colors.LightSource(azdeg=315, altdeg=35)` with `vert_exag=1.8`, grayscale colormap, and `blend_mode="overlay"`.
3. Overlays:
   - True-to-scale red landing dispersion ellipse (`area_radius_m`)
   - Unvisited reachable SSIs (slate dots), optimal cyan traverse polyline (`#38bdf8`), and visited targets (gold dots)
   - Red triangular lander marker at center and adaptive metric scale bar (`m` / `km`).

---

## 8. Multi-Criteria Decision-Making (MCDM) & Gemini AI Synthesis

### Weighted Linear Combination (WLC)

Given user weights $\mathbf{w} = (w_{\text{safety}}, w_{\text{science}}, w_{\text{sun}}, w_{\text{earth}}) \in [0, 1]^4$, both `api/main.py` (`/api/sites/scores`) and `frontend/src/App.svelte` compute the composite score:

$$S_{\text{total}} = \frac{w_{\text{safety}}\, s_{\text{safety}} + w_{\text{science}}\, s_{\text{science}} + w_{\text{sun}}\, s_{\text{sun}} + w_{\text{earth}}\, s_{\text{earth}}}{w_{\text{safety}} + w_{\text{science}} + w_{\text{sun}} + w_{\text{earth}}}$$

### Gemini AI Mission Parameter Synthesis (`api/analysis/GeminiAPICaller.py`)

`GET /api/ai` sends the user's natural-language mission brief to Google Gemini (`google-genai`, `gemini-3.5-flash-lite`) with structured prompt instructions to synthesize $(w_{\text{safety}}, w_{\text{science}}, w_{\text{sun}}, w_{\text{earth}})$, recommended coordinates $(\phi, \lambda)$, and per-criterion engineering justifications.

---

## 9. 3D WebGL Globe Displacement & Raycasting

Implemented in `frontend/src/lib/Moon.svelte` with Three.js (`SphereGeometry(1, 192, 96)`):

- **Vertex Displacement:** Uses NASA LOLA 8-bit global elevation texture `ldem_3_8bit.jpg` (`MIN_KM = -9.1`, `MAX_KM = 10.8`, `EXAGGERATION = 10`) and LROC albedo texture `lroc_color_poles_1k.jpg`:
  $$\text{displacementScale} = \frac{10.8 - (-9.1)}{1737.4} \times 10, \qquad \text{displacementBias} = \frac{-9.1}{1737.4} \times 10$$
- **Marker Placement (`latLonToVector3`):** Places site pins at radial distance $r = 1 + (\text{alt}_{\text{km}} \times 10) / 1737.4$ using Three.js spherical coordinates $(\phi = 90^\circ - \text{lat},\; \theta = \text{lon} + 90^\circ)$.
- **Click-to-Inspect Raycasting:** `THREE.Raycaster` reads the hit UV coordinates $(u, v) \in [0, 1]^2$ on the lunar mesh and converts directly to selenographic coordinates:
  $$\lambda = (u - 0.5) \times 360^\circ, \qquad \phi = (v - 0.5) \times 180^\circ$$

---

## 10. Offline Data Pipeline & Schemas

### Offline Generation Scripts (`raw_data/`)

| Script | Purpose |
| :--- | :--- |
| `raw_data/generate_landing_sites.py` | Samples LOLA DEMs across south pole + global grid to produce `processed_data/landing_sites.csv` (52,090 sites). |
| `raw_data/generate_horizons.py` | Precomputes 360° spherical horizon elevation profiles into `processed_data/landing_site_horizons.csv`. |
| `raw_data/build_ssis.py` | Builds the primary Sites of Scientific Interest catalog (`processed_data/ssis.csv`, 12,357 targets). |
| `raw_data/expanded_ssis/expanded_ssis.py` | Augments SSIs with LROC lunar pit catalogs (`lroc_lunar_pits.csv`) and polar cold traps. |

### 12-Column Terrain Schema (`landing_sites.csv`, `user_inspected_sites.csv`)

| Index | Column | Type | Units | Description |
| :--- | :--- | :--- | :--- | :--- |
| `0` | `site_id` | `str` | — | Unique site identifier (e.g., `SP_...` or `USER_XXXXXX`) |
| `1` | `tier` | `str` | — | Dataset tier (`south_pole` or `global`) |
| `2` | `lat` | `float` | deg | Selenographic latitude $\phi \in [-90, 90]$ |
| `3` | `lon` | `float` | deg | Selenographic longitude $\lambda \in [-180, 180]$ |
| `4–6` | `x_km`, `y_km`, `z_km` | `float` | km | 3D lunar body-fixed Cartesian coordinates |
| `7` | `area_radius_m` | `int` | m | Landing dispersion radius used for terrain evaluation |
| `8` | `elevation_m` | `float` | m | Mean surface elevation relative to $1,737.4\text{ km}$ sphere |
| `9` | `max_slope_deg` | `float` | deg | Worst-case pixel slope within the landing window |
| `10` | `mean_slope_deg` | `float` | deg | Mean slope across the landing window |
| `11` | `roughness_m` | `float` | m | Elevation RMS standard deviation across the window |
