# Contributing to Lunar Landing Site Navigator

Thank you for your interest in contributing to **Lunar Landing Site Navigator**!

## Development Setup

### Backend (`api/`)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r api/requirements.txt

cd api
uvicorn main:app --host 0.0.0.0 --port 7860 --reload
```

### Frontend (`frontend/`)

```bash
cd frontend
npm ci
VITE_API_URL=http://127.0.0.1:7860/ npm run dev
```

## Before Opening a Pull Request

1. **Frontend build passes** under both relative and GitHub Pages base paths:
   ```bash
   cd frontend
   npm run build
   VITE_BASE_PATH=/Lunar-landing-site-nav/ npm run build
   ```
2. **Backend Python syntax check passes:**
   ```bash
   python3 -m py_compile api/main.py api/analysis/*.py raw_data/*.py raw_data/expanded_ssis/*.py
   ```
3. **No secrets or local caches committed:** Never commit `.env` files, API keys, `node_modules/`, `dist/`, or generated `.npz` files.
4. Keep PRs focused, reference any related issue, and include screenshots for UI changes.
