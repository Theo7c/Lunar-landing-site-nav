# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in **Lunar Landing Site Navigator**, please **do not** open a public issue with exploit details.

Instead, report it privately via GitHub's **Security → Advisories → Report a vulnerability** (if enabled) or contact the repository owner ([@Theo7c](https://github.com/Theo7c)) directly with:

- A description of the vulnerability and affected endpoint/component
- Steps to reproduce
- Potential impact

## Built-In Security Controls

- **Zero Client-Side Secrets:** API keys (such as `GEMINI_API_KEY`) are stored exclusively in server-side environment variables and are never committed to git or bundled into `frontend/dist`.
- **Strict CORS Policy:** Cross-origin API requests are restricted to `https://theo7c.github.io`, local Vite dev/preview ports, and explicit `FRONTEND_URL` entries (`allow_credentials=False`, `GET`/`OPTIONS` only).
- **Rate Limiting & Input Validation:** `/api/ai` enforces a per-IP sliding-window limit (`10 req/min`), prompt length bounds (`<= 600` chars), and sanitized error responses; coordinates, rover distances, stop caps, and map dimensions are validated by FastAPI `Query` schemas.
- **Hardened Container & Headers:** Production containers run as non-root `uid 1000` and return `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy` headers.
