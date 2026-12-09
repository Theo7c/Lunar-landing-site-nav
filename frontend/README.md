# Lunar Landing Site Navigator — Frontend

Interactive 3D lunar globe and mission planning dashboard built with **Svelte 5**, **Vite**, **Three.js**, and **Chart.js**.

For project overview, architecture, and backend deployment, see the [root README](../README.md) and [Deployment Guide](../docs/DEPLOYMENT.md).

## Development

```bash
npm ci
npm run dev
```

By default the client queries the backend specified in `VITE_API_URL` (falling back to the default deployment URL in `src/shared/config.svelte.js`). To point at a local FastAPI instance:

```bash
VITE_API_URL=http://127.0.0.1:7860/ npm run dev
```

## Production Build

```bash
# Relative base path (works from any folder or local preview)
npm run build

# GitHub Pages subpath build
VITE_BASE_PATH=/Lunar-landing-site-nav/ VITE_API_URL=https://your-api-url/ npm run build
```

## Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `VITE_API_URL` | `https://lunar-landing-site-nav-api.onrender.com/` | FastAPI backend base URL |
| `VITE_BASE_PATH` | `./` | Public base path for Vite assets (set to `/Lunar-landing-site-nav/` on GitHub Pages) |
