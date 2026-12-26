To run: `streamlit run app.py`.

Standalone web page: open `web/index.html` in a browser.

To test the web page against the Python models and SciPy:

```bash
uv run playwright install chromium  # only once
uv run pytest
```
