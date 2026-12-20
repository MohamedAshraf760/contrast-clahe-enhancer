# Contrast Enhancement & CLAHE Enhancer

Compares spatial contrast enhancement pipelines using OpenCV and NumPy — contrasting naive independent-channel BGR histogram equalization against luminance-only CIELAB global HE, tuned CLAHE clip limits (`2.0` vs. `6.0` on an `8×8` tile grid), and auto-gamma exposure correction followed by CLAHE. Renders a 3×3 diagnostic panel complete with grayscale histograms and normalized CDF curves directly in OpenCV (no `matplotlib` dependency). Built as a single-file classical computer vision pipeline for CSE381 at MSA University.

![Contrast enhancement diagnostic panel showing BGR HE, CIELAB HE, CLAHE clip limits, auto-gamma, and histograms/CDFs](clahe_1_panel.jpg)

## Results (`clahe_1_panel.jpg`)

| Stage | Parameters | Panel-Reported Metrics |
| :--- | :--- | :--- |
| Original | — | RMS `55.3` · Entropy `7.16` bits |
| Naive BGR HE | Equalize B, G, R independently | Chroma shift `dAB = 15.6` |
| CIELAB Global HE | Equalize `L` channel only | Chroma shift `dAB = 0.8` |
| CIELAB CLAHE (balanced) | `clipLimit = 2.0`, `tileGridSize = (8, 8)` | RMS `57.4` · Laplacian var `1190` |
| CIELAB CLAHE (aggressive) | `clipLimit = 6.0`, `tileGridSize = (8, 8)` | RMS `59.8` · Laplacian var `2775` |
| Auto-Gamma + CIELAB CLAHE | `gamma = 2.20` (upper clamp), `clipLimit = 2.0`, `(8, 8)` | Mean `151.0` · Entropy `7.68` bits |

*(If you want the full `Mean / RMS / P99-P1 / H(bits) / Clip0% / Clip255% / LapVar / dAB` matrix here, paste your printed Colab stdout table into this section.)*

## How to run
```bash
git clone [https://github.com/MohamedAshraf760/contrast-clahe-enhancer.git](https://github.com/MohamedAshraf760/contrast-clahe-enhancer.git)
cd contrast-clahe-enhancer
pip install -r requirements.txt
python contrast_clahe.py --image your_image.jpg
```
Optional tuning flags:
```bash
python contrast_clahe.py --image your_image.jpg --clip-low 2.0 --clip-high 6.0 --grid-size 8 --gamma-target 0.50 --gamma-min 0.45 --gamma-max 2.2
```
Outputs written to `outputs/`: `*_panel.jpg`, `*_clahe.jpg`, and `*_gamma_clahe.jpg`.

## What I learned
Equalizing the B, G, and R channels independently distorted color balance (`dAB = 15.6`), introducing a cool blue cast over the shadowed ridge and haze, whereas restricting histogram equalization to the CIELAB `L` channel preserved hues closely (`dAB = 0.8`). On local enhancement, pushing CLAHE `clipLimit` from `2.0` to `6.0` raised RMS contrast from `57.4` to `59.8` and more than doubled Laplacian variance (`1190` → `2775`), demonstrating the classic trade-off between sharper micro-contrast and stronger texture/noise amplification. Because the hazy sky and lake pushed the original histogram toward `255`, auto-gamma clamped at `2.20` to pull highlights down before CLAHE lifted local structure, raising entropy from `7.16` to `7.68` bits while keeping the histogram distribution smoother than global HE's comb-like spikes.

## Built with
Python · OpenCV · NumPy

## License
MIT
