# Contributing to SAHAJ

Start with the Windows setup in the [README](README.md). For a bug report, include the release or commit, expected and observed behavior, and a short reproduction. For tracking issues, include the clip timestamp, playback state and a synthetic or redistributable example.

Keep pull requests focused on one behavior. Describe what changed and list the checks you ran. Run the Python suite from the repository root. For frontend changes, build and run the Edge suite from the frontend directory.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -q
Set-Location frontend
npm.cmd run build
npx.cmd playwright test --reporter=list
```

The browser suite recreates its synthetic recordings and test receipts in `tests/.generated/`. Playwright writes its results to `frontend/test-results/`, and the frontend build regenerates `frontend/dist/`. These directories can be cleared after verification. The application stores local footage in `data/clips/`, model weights in `models/`, and saved review evidence in `runtime/disputes/`.

Keep local recordings, downloaded weights, credentials and generated dispute clips out of commits. Preserve license notices when using third-party material and identify its source in the pull request. Contributions of original code use the project's [AGPL-3.0-only license](LICENSE). Report sensitive issues through the [security policy](SECURITY.md).
