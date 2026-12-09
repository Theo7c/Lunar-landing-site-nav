# Self-Hosting & Deployment Guide

Lunar Landing Site Navigator consists of two decoupled services:

1. **Static Frontend (`frontend/`):** Svelte 5 + Vite + Three.js app deployed automatically to **GitHub Pages** (`https://theo7c.github.io/Lunar-landing-site-nav/`).
2. **Scientific Backend (`api/` + `processed_data/`):** FastAPI + NumPy/SciPy/Rasterio/Matplotlib service packaged in the root [`Dockerfile`](../Dockerfile).

---

## 1. Deploy the Backend API

> [!TIP]
> **Recommended host: Hugging Face Spaces (Docker SDK)**
> `processed_data/` totals **131 MB** (`landing_site_horizons.csv` is 94 MB and `ssis.csv` is 31 MB). Hugging Face Spaces' free Docker tier provides **2 vCPU and 16 GB RAM**, which loads the full dataset and renders Matplotlib route maps comfortably—whereas Render's free tier (512 MB RAM) can hit memory pressure on large batch evaluations.

### Option A: Hugging Face Spaces (Recommended, Free 16 GB RAM)

1. Sign in at [huggingface.co/spaces](https://huggingface.co/spaces) and click **Create new Space**.
2. Configure the Space:
   - **Space name:** `lunar-landing-site-nav`
   - **SDK:** **Docker** → **Blank**
   - **Hardware:** **CPU basic (2 vCPU, 16 GB RAM — Free)**
   - **Visibility:** Public
3. Push this repository to your Hugging Face Space remote:
   ```bash
   git remote add hf https://huggingface.co/spaces/<YOUR_HF_USERNAME>/lunar-landing-site-nav
   git push hf main
   ```
   *(Hugging Face Spaces automatically builds the root `Dockerfile` on port `7860` as non-root `uid 1000`.)*
4. In your Space **Settings → Variables and secrets**, add:
   - **Secret** `GEMINI_API_KEY`: your Google Gemini API key (for AI mission weighting on `/api/ai`)
   - *(Optional)* **Variable** `FRONTEND_URL`: comma-separated extra allowed CORS origins (`https://theo7c.github.io` is already allowed by default).
5. Once the Space status shows **Running**, verify the health endpoint:
   ```bash
   curl https://<YOUR_HF_USERNAME>-lunar-landing-site-nav.hf.space/health
   # {"status":"ok","gemini_configured":true}
   ```

### Option B: Render (`render.yaml` Blueprint)

The repository includes a root [`render.yaml`](../render.yaml) pointing to `./Dockerfile`:

1. Go to [dashboard.render.com](https://dashboard.render.com) → **New → Blueprint** and select `Theo7c/Lunar-landing-site-nav`.
2. Enter your `GEMINI_API_KEY` when prompted (`FRONTEND_URL` is prefilled to `https://theo7c.github.io`).
3. Deploy and verify `https://<your-service>.onrender.com/health`.

---

## 2. Connect GitHub Pages to Your Backend

Once your backend URL is live (e.g. `https://<YOUR_HF_USERNAME>-lunar-landing-site-nav.hf.space`):

1. On GitHub, open **Settings → Secrets and variables → Actions → Variables**.
2. Click **New repository variable**:
   - **Name:** `VITE_API_URL`
   - **Value:** `https://<YOUR_HF_USERNAME>-lunar-landing-site-nav.hf.space/`
3. Go to **Actions → Deploy to GitHub Pages → Run workflow** (on `main`).
4. Open **`https://theo7c.github.io/Lunar-landing-site-nav/`** — the 3D globe and dashboard will now communicate directly with your backend with zero CORS issues.

---

## 3. Run Locally with Docker

```bash
# 1. Build the API container (includes api/ + processed_data/)
docker build -t lunar-landing-site-nav-api .

# 2. Run on port 7860
docker run --rm -p 7860:7860 \
  -e GEMINI_API_KEY="your_key_here" \
  lunar-landing-site-nav-api

# 3. Verify health
curl http://127.0.0.1:7860/health
```

In a second terminal, point the frontend dev server at your local API:

```bash
cd frontend
npm ci
VITE_API_URL=http://127.0.0.1:7860/ npm run dev
```
