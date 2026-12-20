import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


def resize_max_dim(image: np.ndarray, max_dim: int) -> np.ndarray:
    """Downscale image so its longest side <= max_dim."""
    h, w = image.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return image.copy()
    scale = max_dim / float(largest)
    return cv2.resize(
        image,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def apply_naive_bgr_he(bgr: np.ndarray) -> np.ndarray:
    """Equalize B, G, R independently (intentionally shifts color balance)."""
    b, g, r = cv2.split(bgr)
    return cv2.merge([cv2.equalizeHist(b), cv2.equalizeHist(g), cv2.equalizeHist(r)])


def apply_lab_global_he(bgr: np.ndarray) -> np.ndarray:
    """Equalize only the CIELAB L channel to preserve chromaticity."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l_eq = cv2.equalizeHist(l)
    return cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2BGR)


def apply_lab_clahe(bgr: np.ndarray, clip_limit: float, grid_size: int) -> np.ndarray:
    """Apply CLAHE strictly on the CIELAB L channel."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    l_cl = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l_cl, a, b]), cv2.COLOR_LAB2BGR)


def apply_auto_gamma_lab_clahe(
    bgr: np.ndarray,
    target_mean: float = 0.50,
    gamma_bounds: Tuple[float, float] = (0.45, 2.2),
    clip_limit: float = 2.0,
    grid_size: int = 8,
) -> Tuple[np.ndarray, float]:
    """Adjust global exposure on L via auto-gamma LUT, then apply CLAHE."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    mean_norm = float(np.clip(np.mean(l) / 255.0, 0.02, 0.98))
    gamma = float(np.clip(np.log(target_mean) / np.log(mean_norm), gamma_bounds[0], gamma_bounds[1]))

    lut = np.round(((np.arange(256, dtype=np.float64) / 255.0) ** gamma) * 255.0)
    lut_u8 = np.clip(lut, 0, 255).astype(np.uint8)
    l_gamma = cv2.LUT(l, lut_u8)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    l_out = clahe.apply(l_gamma)
    out_bgr = cv2.cvtColor(cv2.merge([l_out, a, b]), cv2.COLOR_LAB2BGR)
    return out_bgr, gamma


def compute_metrics(orig_bgr: np.ndarray, enh_bgr: np.ndarray) -> Dict[str, float]:
    """Compute luminance statistics, Shannon entropy, clipping, sharpness, and chroma shift."""
    gray = cv2.cvtColor(enh_bgr, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float64)

    mean_val = float(np.mean(gray_f))
    rms_contrast = float(np.std(gray_f))
    p1, p99 = np.percentile(gray_f, [1.0, 99.0])
    dyn_range = float(p99 - p1)

    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel().astype(np.float64)
    probs = hist / max(float(hist.sum()), 1.0)
    nz = probs[probs > 0.0]
    entropy = float(-np.sum(nz * np.log2(nz)))

    clip_lo = float(np.mean(gray == 0) * 100.0)
    clip_hi = float(np.mean(gray == 255) * 100.0)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    lab_orig = cv2.cvtColor(orig_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    lab_enh = cv2.cvtColor(enh_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    da = lab_enh[:, :, 1] - lab_orig[:, :, 1]
    db = lab_enh[:, :, 2] - lab_orig[:, :, 2]
    chroma_shift = float(np.mean(np.sqrt(da * da + db * db)))

    return {
        "mean": mean_val,
        "rms": rms_contrast,
        "dyn_range": dyn_range,
        "entropy": entropy,
        "clip_lo": clip_lo,
        "clip_hi": clip_hi,
        "lap_var": lap_var,
        "chroma_shift": chroma_shift,
    }


def make_tile(img: np.ndarray, title: str, tile_w: int = 480, tile_h: int = 340) -> np.ndarray:
    """Letterbox image into a uniform tile with a labeled header bar."""
    bar_h = 36
    canvas = np.full((tile_h + bar_h, tile_w, 3), 26, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (tile_w, bar_h), (42, 42, 42), -1)
    cv2.putText(
        canvas, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA
    )

    ih, iw = img.shape[:2]
    scale = min(tile_w / float(iw), tile_h / float(ih))
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    resized = cv2.resize(
        img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    )
    x0 = (tile_w - nw) // 2
    y0 = bar_h + (tile_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def render_hist_cdf_tile(
    bgr: np.ndarray, title: str, tile_w: int = 480, tile_h: int = 340
) -> np.ndarray:
    """Render a dark-themed grayscale histogram + normalized CDF plot using OpenCV."""
    bar_h = 36
    canvas = np.full((tile_h + bar_h, tile_w, 3), 20, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (tile_w, bar_h), (42, 42, 42), -1)
    cv2.putText(
        canvas, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA
    )

    left, right, top, bottom = 30, 18, 22, 30
    x0, y0 = left, bar_h + top
    x1, y1 = tile_w - right, bar_h + tile_h - bottom
    plot_w = x1 - x0
    plot_h = y1 - y0

    cv2.rectangle(canvas, (x0, y0), (x1, y1), (28, 28, 34), -1)
    for frac in (0.25, 0.50, 0.75):
        gx = int(round(x0 + frac * plot_w))
        gy = int(round(y0 + frac * plot_h))
        cv2.line(canvas, (gx, y0), (gx, y1), (52, 52, 60), 1)
        cv2.line(canvas, (x0, gy), (x1, gy), (52, 52, 60), 1)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel().astype(np.float64)
    h_max = max(float(hist.max()), 1.0)
    cdf = np.cumsum(hist) / max(float(hist.sum()), 1.0)

    for i in range(256):
        bx0 = int(round(x0 + i * (plot_w / 256.0)))
        bx1 = int(round(x0 + (i + 1) * (plot_w / 256.0)))
        bh = int(round((hist[i] / h_max) * (plot_h - 4)))
        if bh > 0:
            cv2.rectangle(canvas, (bx0, y1 - bh), (max(bx0, bx1), y1), (205, 170, 75), -1)

    xs = np.round(x0 + np.arange(256) * ((plot_w - 1) / 255.0)).astype(np.int32)
    ys = np.round(y1 - cdf * (plot_h - 4)).astype(np.int32)
    pts = np.column_stack([xs, ys]).reshape(-1, 1, 2)
    cv2.polylines(canvas, [pts], isClosed=False, color=(0, 215, 255), thickness=2, lineType=cv2.LINE_AA)

    cv2.rectangle(canvas, (x0, y0), (x1, y1), (110, 110, 120), 1)
    for label, lx in (("0", x0 - 4), ("128", x0 + plot_w // 2 - 14), ("255", x1 - 24)):
        cv2.putText(
            canvas, label, (lx, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (195, 195, 200), 1, cv2.LINE_AA
        )
    cv2.putText(
        canvas, "Hist (bars)  |  CDF (yellow)", (x0 + 8, y0 + 18),
        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 225), 1, cv2.LINE_AA
    )
    return canvas


def process_image(
    img_path: Path,
    out_dir: Path,
    max_dim: int = 900,
    clip_low: float = 2.0,
    clip_high: float = 6.0,
    grid_size: int = 8,
    gamma_target: float = 0.50,
    gamma_bounds: Tuple[float, float] = (0.45, 2.2),
) -> None:
    raw = cv2.imread(str(img_path))
    if raw is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")

    orig = resize_max_dim(raw, max_dim)
    bgr_he = apply_naive_bgr_he(orig)
    lab_he = apply_lab_global_he(orig)
    clahe_lo = apply_lab_clahe(orig, clip_low, grid_size)
    clahe_hi = apply_lab_clahe(orig, clip_high, grid_size)
    gamma_clahe, gamma = apply_auto_gamma_lab_clahe(
        orig,
        target_mean=gamma_target,
        gamma_bounds=gamma_bounds,
        clip_limit=clip_low,
        grid_size=grid_size,
    )

    m_orig = compute_metrics(orig, orig)
    m_bgr = compute_metrics(orig, bgr_he)
    m_lab = compute_metrics(orig, lab_he)
    m_lo = compute_metrics(orig, clahe_lo)
    m_hi = compute_metrics(orig, clahe_hi)
    m_gc = compute_metrics(orig, gamma_clahe)

    results: List[Tuple[str, Dict[str, float]]] = [
        ("Original", m_orig),
        ("Naive BGR HE", m_bgr),
        ("CIELAB Global HE", m_lab),
        (f"CIELAB CLAHE ({clip_low:.1f})", m_lo),
        (f"CIELAB CLAHE ({clip_high:.1f})", m_hi),
        (f"Auto-Gamma ({gamma:.2f}) + CLAHE", m_gc),
    ]

    row1 = np.hstack([
        make_tile(orig, f"1. Original | RMS {m_orig['rms']:.1f} | H {m_orig['entropy']:.2f}"),
        make_tile(bgr_he, f"2. Naive BGR HE | dAB {m_bgr['chroma_shift']:.1f}"),
        make_tile(lab_he, f"3. CIELAB Global HE | dAB {m_lab['chroma_shift']:.1f}"),
    ])
    row2 = np.hstack([
        make_tile(clahe_lo, f"4. CLAHE clip={clip_low:.1f} | RMS {m_lo['rms']:.1f} | Lap {m_lo['lap_var']:.0f}"),
        make_tile(clahe_hi, f"5. CLAHE clip={clip_high:.1f} | RMS {m_hi['rms']:.1f} | Lap {m_hi['lap_var']:.0f}"),
        make_tile(gamma_clahe, f"6. Gamma={gamma:.2f}+CLAHE | Mean {m_gc['mean']:.1f} | H {m_gc['entropy']:.2f}"),
    ])
    row3 = np.hstack([
        render_hist_cdf_tile(orig, "7. Hist & CDF: Original"),
        render_hist_cdf_tile(lab_he, "8. Hist & CDF: CIELAB Global HE"),
        render_hist_cdf_tile(clahe_lo, f"9. Hist & CDF: CIELAB CLAHE ({clip_low:.1f})"),
    ])
    panel = np.vstack([row1, row2, row3])

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = img_path.stem
    panel_path = out_dir / f"{stem}_panel.jpg"
    clahe_path = out_dir / f"{stem}_clahe.jpg"
    gamma_path = out_dir / f"{stem}_gamma_clahe.jpg"
    cv2.imwrite(str(panel_path), panel)
    cv2.imwrite(str(clahe_path), clahe_lo)
    cv2.imwrite(str(gamma_path), gamma_clahe)

    print(f"\n=== {img_path.name} ===")
    print(
        f"Input: {raw.shape[1]}x{raw.shape[0]} px | Evaluated: {orig.shape[1]}x{orig.shape[0]} px "
        f"| Auto-gamma: {gamma:.3f}"
    )
    print(
        f"{'Method':<26} {'Mean':>6} {'RMS':>6} {'P99-P1':>7} {'H(bits)':>8} "
        f"{'Clip0%':>7} {'Clip255%':>9} {'LapVar':>8} {'dAB':>6}"
    )
    for name, m in results:
        print(
            f"{name:<26} {m['mean']:>6.1f} {m['rms']:>6.1f} {m['dyn_range']:>7.1f} {m['entropy']:>8.2f} "
            f"{m['clip_lo']:>7.2f} {m['clip_hi']:>9.2f} {m['lap_var']:>8.1f} {m['chroma_shift']:>6.2f}"
        )
    print(f"Saved: {panel_path} | {clahe_path} | {gamma_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare BGR vs. CIELAB histogram equalization, CLAHE, and auto-gamma correction."
    )
    parser.add_argument("--image", required=True, help="Path to input image.")
    parser.add_argument("--out-dir", default="outputs", help="Folder for saved outputs.")
    parser.add_argument("--max-dim", type=int, default=900, help="Max input side (px).")
    parser.add_argument("--clip-low", type=float, default=2.0, help="Balanced CLAHE clipLimit.")
    parser.add_argument("--clip-high", type=float, default=6.0, help="Aggressive CLAHE clipLimit.")
    parser.add_argument("--grid-size", type=int, default=8, help="CLAHE tile grid size (N x N).")
    parser.add_argument(
        "--gamma-target", type=float, default=0.50, help="Target normalized L mean for auto-gamma."
    )
    parser.add_argument("--gamma-min", type=float, default=0.45, help="Lower clamp for auto-gamma.")
    parser.add_argument("--gamma-max", type=float, default=2.2, help="Upper clamp for auto-gamma.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_dim < 1:
        raise ValueError("--max-dim must be >= 1.")
    if args.clip_low <= 0 or args.clip_high <= 0:
        raise ValueError("--clip-low and --clip-high must be > 0.")
    if args.grid_size < 1:
        raise ValueError("--grid-size must be >= 1.")
    if not (0.0 < args.gamma_target < 1.0):
        raise ValueError("--gamma-target must be strictly between 0 and 1.")
    if args.gamma_min <= 0 or args.gamma_max < args.gamma_min:
        raise ValueError("Require 0 < --gamma-min <= --gamma-max.")

    process_image(
        img_path=Path(args.image),
        out_dir=Path(args.out_dir),
        max_dim=args.max_dim,
        clip_low=args.clip_low,
        clip_high=args.clip_high,
        grid_size=args.grid_size,
        gamma_target=args.gamma_target,
        gamma_bounds=(args.gamma_min, args.gamma_max),
    )


if __name__ == "__main__":
    main()
