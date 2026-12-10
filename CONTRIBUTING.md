# Contributing to SAHAJ

Start with the Windows setup in [README.md](README.md). When reporting a bug, include the commit or release, expected vs. observed behavior, and a short reproduction. For tracking or Engine 3 issues, include the clip timestamp, playback state, and a synthetic or redistributable example.

Keep pull requests focused on one behavior, describe what changed, and list the checks you ran.

## Local Checks

Run the Python suite from the repository root, and run the production build and Playwright Edge suite from `frontend/`:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -q
Set-Location frontend
npm.cmd run build
npx.cmd playwright test --reporter=list
```

## Generated & Ignored Directories

- `tests/.generated/` — synthetic recordings and test receipts created during Playwright runs
- `frontend/test-results/` — Playwright failure artifacts
- `frontend/dist/` — Vite production build output
- `data/clips/`, `models/`, `runtime/disputes/` — local clips, downloaded model weights, and locked review evidence

Keep local recordings, downloaded weights, `.env` credentials, and generated dispute clips out of commits. Preserve third-party license notices and identify external sources in pull requests. Contributions of original code use the project's [AGPL-3.0-only license](LICENSE). Report sensitive security issues via [SECURITY.md](SECURITY.md).
