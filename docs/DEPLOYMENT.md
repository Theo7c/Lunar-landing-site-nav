# Self-Hosting & Deployment Guide

Lunar Landing Site Navigator consists of two decoupled services:

1. **Static Frontend (`frontend/`):** Svelte 5 + Vite + Three.js app deployed automatically to **GitHub Pages** (`https://theo7c.github.io/Lunar-landing-site-nav/`).
2. **Scientific Backend (`api/` + `processed_data/`):** FastAPI + NumPy/SciPy/Rasterio/Matplotlib service packaged in the root [`Dockerfile`](../Dockerfile).

---

## 1. Deploy the Backend API

### Option A: Render Free Tier (`render.yaml` Blueprint — Recommended)

The repository includes a root [`render.yaml`](../render.yaml) pointing to `./Dockerfile`:

1. Sign in at [dashboard.render.com](https://dashboard.render.com) → **New → Blueprint** and select `Theo7c/Lunar-landing-site-nav`.
2. Enter your `GEMINI_API_KEY` secret when prompted (`FRONTEND_URL` is prefilled to `https://theo7c.github.io`).
3. Click **Apply** and verify your service URL once live:
   ```bash
   curl https://<your-service>.onrender.com/health
   # {"status":"ok"}
   ```

### Option B: Hugging Face Spaces *(Requires HF PRO)*

Hugging Face's free tier only hosts Static Spaces; **Docker Spaces require a Hugging Face PRO subscription**. If you have HF PRO:

1. Create a **Docker** Space (`Blank`), set **App port** `7860`, and push this repository:
   ```bash
   git remote add hf https://huggingface.co/spaces/<YOUR_HF_USERNAME>/lunar-landing-site-nav
   git push hf main
   ```
2. Add `GEMINI_API_KEY` under **Settings → Variables and secrets**.

---

## 2. Connect GitHub Pages to Your Backend

Once your backend URL is live (e.g. `https://<your-service>.onrender.com`):

1. On GitHub, open **Settings → Secrets and variables → Actions → Variables**.
2. Create or update the repository variable:
   - **Name:** `VITE_API_URL`
   - **Value:** `https://<your-service>.onrender.com/`
3. Go to **Actions → Deploy to GitHub Pages → Run workflow** (on `main`).
4. Open **`https://theo7c.github.io/Lunar-landing-site-nav/`** — the 3D globe and dashboard will communicate directly with your backend.

---

## 3. Security Posture

- **No Secrets in Git or Frontend:** `GEMINI_API_KEY` lives exclusively in Render/hosting server-side environment variables and is never committed to git, stored in GitHub Actions variables, or bundled into `frontend/dist`.
- **Strict CORS Allowlist:** Only `https://theo7c.github.io`, `http://localhost:5173`, `http://localhost:4173`, and `FRONTEND_URL` origins are permitted (`allow_credentials=False`, `GET`/`OPTIONS` only).
- **Rate Limiting & Input Bounds:** `/api/ai` enforces a per-IP sliding-window limit (10 requests/minute), prompt length cap (600 chars), and generic error responses; coordinate, rover range, stop count, and route-map image dimensions are validated via FastAPI `Query` bounds.
- **Container Hardening:** The root `Dockerfile` runs as non-root `uid 1000` (`appuser`) and emits `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy` headers on every response.

---

## 4. Run Locally with Docker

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
