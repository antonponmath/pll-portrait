Interactive phase portrait of the SRF-PLL under unbalanced voltage.

To run locally, start a web server in this folder and open <http://localhost:8000>:

```bash
python3 -m http.server
```

Opening `index.html` directly does not work: browsers do not load JavaScript modules from files.

To test (requires [uv](https://docs.astral.sh/uv/)):

```bash
uv run playwright install chromium  # only once
uv run pytest
```
