<div align="center">

<img src="docs/banner.png" alt="Lunar Landing Site Navigator Banner" width="100%" />

# Lunar Landing Site Navigator

**Interactive 3D lunar mission planning, geospatial hazard analysis, orbital ephemeris, and AI-assisted landing site evaluation.**

[![Live App](https://img.shields.io/badge/Live%20App-GitHub%20Pages-0ea5e9?style=for-the-badge&logo=githubpages&logoColor=white)](https://theo7c.github.io/Lunar-landing-site-nav/)
[![NASA Space Apps 2026](https://img.shields.io/badge/NASA%20Space%20Apps%202026-Local%20Winner%3A%20Best%20Use%20of%20Data-f59e0b?style=for-the-badge&logo=nasa&logoColor=white)](https://www.spaceappschallenge.org/2026/find-a-team/moonfall/?tab=project)
[![Release](https://img.shields.io/github/v/release/Theo7c/Lunar-landing-site-nav?style=for-the-badge&color=6366f1)](https://github.com/Theo7c/Lunar-landing-site-nav/releases)

[![Deploy to GitHub Pages](https://github.com/Theo7c/Lunar-landing-site-nav/actions/workflows/pages.yml/badge.svg)](https://github.com/Theo7c/Lunar-landing-site-nav/actions/workflows/pages.yml)
[![CI](https://github.com/Theo7c/Lunar-landing-site-nav/actions/workflows/ci.yml/badge.svg)](https://github.com/Theo7c/Lunar-landing-site-nav/actions/workflows/ci.yml)
![Svelte 5](https://img.shields.io/badge/Svelte-5-ff3e00?logo=svelte&logoColor=white)
![Three.js](https://img.shields.io/badge/Three.js-0.187-black?logo=threedotjs)
![FastAPI](https://img.shields.io/badge/FastAPI-Python%203.12-009688?logo=fastapi&logoColor=white)
![NASA LRO LOLA](https://img.shields.io/badge/Data-NASA%20LRO%20LOLA%20%2B%20JPL%20Horizons-0b3d91)
![License: MIT](https://img.shields.io/badge/License-MIT-22c55e)

[Live Demo](https://theo7c.github.io/Lunar-landing-site-nav/) ·
[Visual Walkthrough Slides](https://docs.google.com/presentation/d/1L2ga50d0BYGZ_xTR7sy67_gp1S9Lelfc/edit?usp=sharing&ouid=114225838610489975589&rtpof=true&sd=true) ·
[Features](#key-features) ·
[Architecture](#system-architecture) ·
[API](#rest-api-reference) ·
[Science & Math](docs/SCIENCE_AND_MATH.md) ·
[Deployment](docs/DEPLOYMENT.md)

</div>

---

## At a Glance

| Candidate Sites Screened | Scientific Targets (SSIs) | Horizon Ray-Casting | Evaluation Engine |
| :---: | :---: | :---: | :---: |
| **52,090** | **12,357** | **360° / 80 km** | **4 MCDM Criteria + Gemini AI** |
| Precomputed South Pole & global LOLA hazard grid | PSR ice traps, geologic sites & LROC lunar pits | Exact spherical trigonometry terrain masks | Safety, Science, Solar Illumination & Direct-to-Earth |

---

## Preview

| 3D Lunar Globe & Mission Controls | Site Comparison & Hillshaded Traverse Maps |
| :---: | :---: |
| ![3D Lunar Globe and Mission Controls](docs/app-overview.png) | ![Site Telemetry Cards, Ephemeris Charts, and Rover Route Maps](docs/site-comparison.png) |

---

## Key Features

- **Interactive 3D LRO Lunar Globe:** Displacement-mapped WebGL Moon rendered in Three.js using NASA LROC albedo (`lroc_color_poles_1k.jpg`) and LOLA elevation (`ldem_3_8bit.jpg`) textures with click-to-inspect coordinate raycasting and color-coded landing site pins.
- **52,090-Site Vectorized Screening (`cKDTree` + NumPy):** Ranks candidate landing sites across the lunar South Pole and global grid in milliseconds against configurable touchdown slope, surface roughness, and rover range limits.
- **On-Demand Remote DEM Streaming (`/vsicurl/`):** Inspect any custom lunar coordinate `(lat, lon)` via HTTP byte-range streaming against NASA SVS LRO LOLA GeoTIFFs (`ldem_64.tif`) with automatic CSV persistence.
- **360° Spherical Horizon Ray-Casting & Live JPL Horizons Ephemeris:** Computes exact spherical-geometry horizon profiles out to 80 km and integrates real-time NASA JPL Horizons Sun & Earth topocentric elevation curves for solar power and Direct-to-Earth (DTE) line-of-sight communications.
- **Rover Orienteering & Hillshaded Route Maps:** Solves the distance-constrained rover traverse problem (up to 20 stops via marginal-gain greedy search + 2-opt optimization) across **12,357 Sites of Scientific Interest (SSIs)** and streams 2D Lambertian-hillshaded PNG traverse maps.
- **Gemini AI Mission Weighting:** Translates natural-language mission descriptions (power architecture, hazard tolerance, science goals) into MCDM weights, candidate coordinates, and engineering justifications via Google Gemini.

---

## System Architecture

```mermaid
flowchart LR
    User["Browser"] --> GHPages["GitHub Pages<br/>theo7c.github.io/Lunar-landing-site-nav/<br/>(Svelte 5 + Vite + Three.js + Chart.js)"]
    GHPages -->|"HTTPS REST API<br/>(VITE_API_URL)"| API["FastAPI Scientific Backend<br/>(Docker · Render)"]
    API --> Data["Precomputed Catalogs<br/>52,090 sites · 360° horizons · 12,357 SSIs"]
    API -->|"/vsicurl/ HTTP Range"| LOLA["NASA SVS LRO LOLA DEM"]
    API -->|"Topocentric Ephemeris"| JPL["NASA JPL Horizons API"]
    API -->|"Mission Synthesis"| Gemini["Google Gemini API"]
```

| Layer | Stack | Role |
| :--- | :--- | :--- |
| **Web Client (`frontend/`)** | Svelte 5, Vite, Three.js, Chart.js | 3D displaced lunar globe, mission window & lander presets, time scrubbing, site telemetry comparison cards |
| **Scientific API (`api/`)** | Python 3.12, FastAPI, NumPy, SciPy, Rasterio, Matplotlib, Google GenAI | Vectorized MCDM ranking, 360° horizon ray-casting, `/vsicurl/` DEM streaming, JPL Horizons integration, PNG route rendering |
| **Offline Data Pipeline (`raw_data/`, `processed_data/`)** | Python, Rasterio, SciPy | Precomputes 52,090 baseline landing sites, 360° horizon profiles, and 12,357 SSIs (including LROC lunar pits) |

---

## Lander Hardware Presets

Selectable directly in the dashboard (`frontend/src/shared/lander.js`), enforcing hard touchdown feasibility gates and scaling the landing dispersion ellipse:

| Preset | Dispersion Radius | Max Slope Limit | Mean Slope Limit | Roughness Limit |
| :--- | :---: | :---: | :---: | :---: |
| **Micro-Lander (Unguided)** | `1,000 m` | `8.0°` | `5.0°` | `12.0 m` |
| **Commercial CLPS-Class Lander** | `500 m` | `12.0°` | `8.0°` | `20.0 m` |
| **Standard Exploration Lander** | `250 m` | `15.0°` | `10.0°` | `25.0 m` |
| **Heavy Cargo / Ascent Lander** | `100 m` | `18.0°` | `12.0°` | `30.0 m` |
| **Crewed / Pinpoint Autonomous Lander** | `50 m` | `20.0°` | `14.0°` | `35.0 m` |

Includes quick-select presets for **Apollo 11–17**, **Chang'e 3 / 4 / 5**, **Chandrayaan-3**, **Shackleton Crater**, **Mons Malapert**, and **Peary Crater**.

---

## Project Structure

<details>
<summary><strong>View full repository tree</strong></summary>

```text
Lunar-landing-site-nav/
├── .github/
│   ├── ISSUE_TEMPLATE/                      # Structured YAML bug report & feature request forms
│   ├── workflows/
│   │   ├── ci.yml                           # Frontend build check + backend syntax/encoding verification
│   │   └── pages.yml                        # Automated GitHub Pages build & deployment
│   ├── CODE_OF_CONDUCT.md
│   ├── CONTRIBUTING.md
│   ├── PULL_REQUEST_TEMPLATE.md
│   └── SECURITY.md
├── Dockerfile                               # Multi-platform API container (Render, local Docker)
├── render.yaml                              # Render Blueprint pointing to root Dockerfile
├── .env.example                             # Environment variable template (API + frontend)
├── docs/
│   ├── DEPLOYMENT.md                        # Step-by-step Render & GitHub Pages setup guide
│   ├── SCIENCE_AND_MATH.md                  # Full geodesy, DEM, horizon, ephemeris, orienteering & WebGL math
│   ├── app-overview.png                     # Dashboard overview screenshot
│   ├── banner.png                           # Project hero & social preview banner
│   └── site-comparison.png                  # Site telemetry cards & route maps screenshot
├── api/
│   ├── main.py                              # FastAPI routes, CORS/security headers, rate limit & /health
│   ├── requirements.txt                     # Python backend dependencies (UTF-8)
│   ├── processed_data/                      # Cached custom user-inspected sites & 360° horizons
│   └── analysis/
│       ├── AstronomicalScore.py             # Solar/Earth horizon visibility helpers
│       ├── GeminiAPICaller.py               # Google Gemini client for natural-language mission weighting
│       ├── horizon.py                       # NASA JPL Horizons REST API client
│       ├── inspect_point.py                 # Rasterio /vsicurl/ DEM sampler & 360° spherical horizon ray-caster
│       ├── landing_site_scoring_methodology.md
│       ├── render_route_map.py              # In-memory Matplotlib Lambertian hillshade & rover route renderer
│       ├── score_calculator.py              # Terrain safety, rover science & fast batch visibility scorers
│       └── scores_calculator.py             # 52k-site batch MCDM ranker & greedy + 2-opt orienteering solver
├── frontend/
│   ├── index.html                           # App entry document & SVG favicon
│   ├── package.json                         # Svelte 5, Three.js, Chart.js & Vite dependencies
│   ├── vite.config.js                       # Subpath-aware Vite config (VITE_BASE_PATH)
│   ├── public/                              # NASA LROC color & LOLA elevation displacement textures
│   └── src/
│       ├── App.svelte                       # Split dashboard layout & live weighted site ranking
│       ├── lib/                             # Moon.svelte, SiteSelector, ParameterSelector, SiteCard, TimeSlider
│       └── shared/                          # Reactive Svelte 5 stores, config (VITE_API_URL), lander & site presets
├── processed_data/                          # Precomputed baseline datasets (52,090 sites, horizons, 12,357 SSIs)
└── raw_data/                                # Offline DEM ingestion & SSI catalog build scripts
```

</details>

---

## REST API Reference

| Method | Endpoint | Key Parameters | Response |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | — | `{"status": "ok"}` |
| `GET` | `/` | `lat`, `lng`, `time_start`, `time_end`, lander/rover constraints | Full site telemetry, 360° horizon profile, Sun/Earth ephemeris time series & exact `[0, 1]` scores |
| `GET` | `/api/site/inspect` | `lat`, `lng`, `area_radius_m`, lander/rover constraints | Fast 12-column terrain metrics, `s_safety`, `s_science`, and step timings |
| `GET` | `/api/site/route-map` | `lat`, `lng`, `r_max_km`, `return_to_lander`, `size_px`, `dpi` | `image/png` stream of Lambertian hillshaded DEM, landing dispersion zone, and optimal rover route |
| `GET` | `/api/sites/scores` | `w_safety`, `w_science`, `w_sun`, `w_earth`, `top_n`, constraints | Batch-evaluated top-N ranked candidate coordinates and scores across 52,090 sites |
| `GET` | `/api/ai` | `query` | Gemini-synthesized `[w_safety, w_science, w_sun, w_earth]`, `(lat, lon)`, and justifications |

---

## Local Development

### 1. Run the Backend (`api/`)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r api/requirements.txt

# Optional: enable AI mission parameter synthesis
export GEMINI_API_KEY="your_gemini_api_key"

cd api
uvicorn main:app --host 0.0.0.0 --port 7860 --reload
```

Or launch with Docker:

```bash
docker build -t lunar-landing-site-nav-api .
docker run --rm -p 7860:7860 -e GEMINI_API_KEY="your_key" lunar-landing-site-nav-api
```

### 2. Run the Frontend (`frontend/`)

```bash
cd frontend
npm ci
VITE_API_URL=http://127.0.0.1:7860/ npm run dev
```

Open `http://localhost:5173`.

---

## Deployment & Security

- **Frontend (GitHub Pages):** Every push to `main` touching `frontend/**` automatically builds and deploys the static bundle to **`https://theo7c.github.io/Lunar-landing-site-nav/`** via [`.github/workflows/pages.yml`](.github/workflows/pages.yml).
- **Backend (Render Free Tier):** Deployed from the root [`Dockerfile`](Dockerfile) and [`render.yaml`](render.yaml) Blueprint, then wired to GitHub Pages via the `VITE_API_URL` Actions variable.
- **Security:** `GEMINI_API_KEY` stays strictly server-side in Render environment variables (never committed to git or bundled into `frontend/dist`); `/api/ai` is per-IP rate-limited (`10 req/min`) and prompt-bounded (`600 chars`), all coordinate/range/image parameters are validated, CORS is locked to `https://theo7c.github.io` and local dev ports, and security response headers are enforced.

See **[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)** for full step-by-step instructions and **[.github/CONTRIBUTING.md](.github/CONTRIBUTING.md)** if you'd like to contribute.

---

## Team & Acknowledgments

Built by **Team Moonfall** for **NASA Space Apps Challenge 2026** (*Local Winner — Best Use of Data*):

- [@Theo7c](https://github.com/Theo7c)
- [@isaacbarker](https://github.com/isaacbarker)
- [@TheCodeKing110](https://github.com/TheCodeKing110)

**Data & Ephemeris Sources:** NASA Lunar Reconnaissance Orbiter (LRO) LOLA Digital Elevation Models & LROC WAC imagery (NASA GSFC SVS), and the NASA JPL Horizons System.

Released under the [MIT License](LICENSE).
