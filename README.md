# SRF-PLL Portrait

Live at [GitHub&nbsp;Pages](https://antonponmath.github.io/pll-portrait/).

The *synchronous reference frame phase-locked loop* (SRF-PLL) under unbalanced voltage at 50&nbsp;Hz experiences a steady oscillation at 100&nbsp;Hz. This interactive simulation finds the oscillation and estimates its *lock-in domain* using the method of comparison systems [[1]](#1).

[![Dragging the initial point of the trajectory in the phase portrait](docs/demo.gif)](https://antonponmath.github.io/pll-portrait/)

## To run locally

1. Start a web server in this folder:

    ```bash
    python3 -m http.server
    ```

2. Open <http://localhost:8000>.

## To test

(requires [uv](https://docs.astral.sh/uv/))

```bash
uv run playwright install chromium  # only once
uv run pytest
```

## To cite

If you use this simulation in your work, please cite the paper [[1]](#1). *Cite this repository* in the sidebar on GitHub gives you its BibTeX entry.

## License

[MIT](LICENSE), except for the files in [lib](lib), which have their own licenses: [Temml](https://temml.org) and [Octicons](https://github.com/primer/octicons) (MIT), and the font [Latin Modern Math](https://ctan.org/pkg/lm-math) (GUST Font License).

---
<a id="1">[1]</a> A.&nbsp;Ponomarev, V.&nbsp;Hagenmeyer, L.&nbsp;Gröll. *Nonlinear analysis of the synchronous reference frame phase-locked loop under unbalanced grid voltage*. Nonlinear Dynamics **112**: 9225–9243. 2024. [At publisher](https://doi.org/10.1007/s11071-024-09532-9). [At TechRxiv](https://doi.org/10.36227/techrxiv.24433444.v3).
