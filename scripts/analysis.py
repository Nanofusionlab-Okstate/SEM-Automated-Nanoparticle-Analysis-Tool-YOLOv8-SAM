# -*- coding: utf-8 -*-
"""
Particle-level analysis for SEM/TEM micrographs.

Computes per-particle size, shape and spacing metrics, the global FFT spacing and
the surface coverage, and builds the interactive (Plotly) dashboard and the static
figure. Works with Standard and Perspective mode results.

@author: Karishma
Updated: July 2026
"""

from pathlib import Path
from skimage.measure import label, regionprops
import numpy as np
import pandas as pd
from scipy.spatial import distance
from scipy.stats import norm
import cv2
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sam_visualize import visualize_mask, detect_metric_column


def calculate_nnd(df, ratio):
    """Nearest-neighbour distance of every particle centroid, in physical units (ratio = units per pixel)."""
    if len(df) < 2: return [0.0] * len(df)
    coords = df[['X', 'Y']].values
    dist_matrix = distance.cdist(coords, coords)
    np.fill_diagonal(dist_matrix, np.inf)  # a particle is not its own neighbour
    return np.min(dist_matrix, axis=1) * ratio


def format_results_for_export(df, ratio=1.0, unit="nm"):
    """
    Return an export-ready copy of the particle table; the original `df` is not modified.

    X and Y (pixel centroids) are converted to physical units so every spatial column
    shares one unit, numeric values are rounded to 2 decimals, and each column header
    carries its unit, e.g.

    """
    if df is None or df.empty:
        return df

    export_df = df.copy()
    unit_label = unit if unit else "nm"

    # 1) Pixel centroids -> physical units
    if 'X' in export_df.columns and 'Y' in export_df.columns:
        export_df['X'] = export_df['X'] * ratio
        export_df['Y'] = export_df['Y'] * ratio

    # 2) Round numeric columns; IDs stay integers
    for col in export_df.columns:
        if col == "Particle_ID":
            export_df[col] = export_df[col].astype(int)
        elif pd.api.types.is_numeric_dtype(export_df[col]):
            export_df[col] = export_df[col].round(2)

    # 3) Add units to the headers (only columns that exist are renamed)
    rename_map = {
        "Particle_ID": "Particle_ID",
        "X": f"X ({unit_label})",
        "Y": f"Y ({unit_label})",
        "Area": f"Area ({unit_label}^2)",
        "Eq_Diameter": f"Eq_Diameter ({unit_label})",
        "Aspect_Ratio": "Aspect_Ratio (ratio)",
        "Circularity": "Circularity (index)",
        "Nearest_Neighbor_Dist": f"Nearest_Neighbor_Dist ({unit_label})",
        # Perspective-mode columns
        "Contact_Angle_deg": "Contact_Angle (deg)",
        "Height_nm": "Height (nm)",
        "Diameter_nm": "Diameter (nm)",
        "Height_um": "Height (um)",
        "Diameter_um": "Diameter (um)",
        "diameter_px": "Diameter (px)",
        "height_px": "Height (px)",
    }
    existing_renames = {k: v for k, v in rename_map.items() if k in export_df.columns}
    export_df = export_df.rename(columns=existing_renames)

    return export_df


def calculate_surface_coverage(masks_np, img_for_detection, crop_row=None):
    """
    Surface coverage (%) as the union of the particle masks and an Otsu-thresholded image.

    The particle masks give the exact extent of detected particles. The Otsu pass adds
    bright material the shape filters excluded (e.g. still-connected ligaments), so the
    result is never lower than either source alone.

    """
    if img_for_detection is None:
        return 0.0

    # Analyse only the image area above the info strip
    img_source = img_for_detection[:crop_row, :] if (crop_row is not None and 0 < crop_row < img_for_detection.shape[0]) else img_for_detection
    gray = cv2.cvtColor(img_source, cv2.COLOR_RGB2GRAY) if img_source.ndim == 3 else img_source
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, otsu_mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_mask = (otsu_mask > 0).astype(np.uint8)

    # Merge all particle masks into one and match it to the cropped image
    if masks_np is not None and len(masks_np) > 0:
        particle_mask = np.clip(np.sum(masks_np, axis=0), 0, 1).astype(np.uint8)
        if crop_row is not None and 0 < crop_row < particle_mask.shape[0]:
            particle_mask = particle_mask[:crop_row, :]
        if particle_mask.shape != otsu_mask.shape:
            particle_mask = particle_mask[:otsu_mask.shape[0], :otsu_mask.shape[1]]
    else:
        particle_mask = np.zeros_like(otsu_mask)

    combined_mask = np.clip(particle_mask + otsu_mask, 0, 1)
    total_pixels = combined_mask.size
    foreground_pixels = np.count_nonzero(combined_mask)
    return float((foreground_pixels / total_pixels) * 100) if total_pixels > 0 else 0.0


def calculate_fft_spacing(img_gray, ratio, save_path=None, save_profile_path=None):
    """
    Dominant particle spacing from the radial profile of the 2D FFT.

    The largest centred power-of-2 square crop is windowed (Hann), transformed and
    reduced to a radial profile. The strongest peak above r = 10 gives the spatial
    frequency; spacing = crop size x ratio / peak radius.

    """
    if img_gray is None: return 0.0, 0
    h, w = img_gray.shape
    dim = min(h, w)

    # Centred square crop with a power-of-2 side
    power_of_2 = 2 ** int(np.floor(np.log2(dim)))
    y0 = (h - power_of_2) // 2
    x0 = (w - power_of_2) // 2
    crop = img_gray[y0:y0 + power_of_2, x0:x0 + power_of_2]

    if save_path is not None:
        cv2.imwrite(str(save_path), crop)

    # Hann window reduces edge leakage in the spectrum
    window = np.outer(np.hanning(power_of_2), np.hanning(power_of_2))
    crop_windowed = crop.astype(np.float64) * window

    dft = np.fft.fft2(crop_windowed)
    dft_shift = np.fft.fftshift(dft)
    magnitude_spectrum = np.log(np.abs(dft_shift) + 1)

    cy, cx = power_of_2 // 2, power_of_2 // 2

    # Radial average of the spectrum around the centre
    y, x = np.indices(magnitude_spectrum.shape)
    r_matrix = np.sqrt((x - cx)**2 + (y - cy)**2).astype(int)

    max_radius = power_of_2 // 2
    radial_profile = np.zeros(max_radius)

    for r in range(max_radius):
        radial_profile[r] = np.mean(magnitude_spectrum[r_matrix == r])

    # Moving-average smoothing before peak search
    smooth_window = 5
    kernel = np.ones(smooth_window) / smooth_window
    smoothed_profile = np.convolve(radial_profile, kernel, mode="same")

    if save_profile_path is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.plot(radial_profile, alpha=0.4, label="raw")
        ax.plot(smoothed_profile, label="smoothed")
        ax.axvline(10, color="gray", linestyle="--", linewidth=0.8, label="scan floor (r=10)")
        ax.set_xlabel("Radius (frequency bin)")
        ax.set_ylabel("Mean log magnitude")
        ax.legend()
        fig.tight_layout()
        fig.savefig(str(save_profile_path), dpi=120)
        plt.close(fig)

    # Strongest local maximum above the low-frequency floor (r >= 10)
    best_R = 0
    highest_peak_intensity = -1

    for r in range(10, max_radius - 1):
        if smoothed_profile[r] > smoothed_profile[r-1] and smoothed_profile[r] > smoothed_profile[r+1]:
            if smoothed_profile[r] > highest_peak_intensity:
                highest_peak_intensity = smoothed_profile[r]
                best_R = r

    if best_R == 0:
        # No peak found: use the brightest pixel outside the central region
        magnitude_spectrum[cy-18:cy+18, cx-18:cx+18] = 0
        y_peak, x_peak = np.unravel_index(np.argmax(magnitude_spectrum), magnitude_spectrum.shape)
        best_R = np.sqrt((x_peak - cx)**2 + (y_peak - cy)**2)
    else:
        # Refine the peak radius with an intensity-weighted centroid around it
        centroid_half_width = 8
        r_lo = max(10, best_R - centroid_half_width)
        r_hi = min(max_radius - 1, best_R + centroid_half_width)
        window_radii = np.arange(r_lo, r_hi + 1)
        window_vals = smoothed_profile[r_lo:r_hi + 1]
        weights = np.clip(window_vals - window_vals.min(), 0, None)
        if weights.sum() > 0:
            best_R = float(np.sum(window_radii * weights) / np.sum(weights))

    spacing = (power_of_2 * ratio) / best_R if best_R > 0 else 0
    return spacing, power_of_2


def calculate_fft_spacing_multi(img_gray, ratio, n_windows=5):
    """
    FFT spacing from several windows of one micrograph, as mean and standard deviation.
    Each window has the same power-of-2 size as in calculate_fft_spacing(). Windows sit
    at the centre and the four corners; n_windows > 5 adds windows along the diagonals.
    On small images windows overlap, so the standard deviation shows variation across
    the image, not an independent statistical error.
    """
    if img_gray is None:
        return 0.0, 0.0, 0, [], 0
    h, w = img_gray.shape
    p = 2 ** int(np.floor(np.log2(min(h, w))))
    ys = [0, h - p]
    xs = [0, w - p]
    origins = [((h - p) // 2, (w - p) // 2)]                      # centre
    origins += [(y0, x0) for y0 in ys for x0 in xs]                # four corners
    if n_windows > 5:                                              # extra windows
        for t in np.linspace(0.25, 0.75, n_windows - 5):
            origins.append((int(round((h - p) * t)), int(round((w - p) * (1 - t)))))
    values = []
    seen = set()
    for (y0, x0) in origins:
        if (y0, x0) in seen:  # skip duplicate positions on small images
            continue
        seen.add((y0, x0))
        crop = img_gray[y0:y0 + p, x0:x0 + p]
        spacing, _ = calculate_fft_spacing(crop, ratio)
        if spacing and spacing > 0:
            values.append(float(spacing))
    if not values:
        return 0.0, 0.0, 0, [], p
    arr = np.array(values)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return float(arr.mean()), std, len(arr), values, p


def particle_analysis(masks, boxes, ratio, path_to_csv_file, save=True, unit="nm",
                      img_for_detection=None, crop_row=None, user_bins=None, user_x_limit=None,
                      user_y_limit=None, df_input=None):
    """
    Measure every particle and build the interactive dashboard figures.

    Per particle: area, equivalent diameter, aspect ratio, circularity and nearest-neighbour
    distance. Per image: surface coverage and global / multi-window FFT spacing (stored
    in df.attrs). If `df_input` is given, the measuring step is skipped and only the
    figures are rebuilt.
    """
    # Areas and distances are reported in nm (or the perspective-mode unit)
    actual_ratio = ratio * 1000 if unit.lower() == "um" else ratio
    figs = {}

    # --- STEP 1: MEASURE PARTICLES ---
    if df_input is not None:
        df = df_input
    else:
        if masks is None or len(boxes) == 0: return pd.DataFrame(), {}
        try:
            masks_np = masks.detach().cpu().numpy() if hasattr(masks, "detach") else np.asarray(masks)
        except Exception:
            masks_np = np.asarray(masks)

        # Normalise to a binary (N, H, W) stack
        if masks_np.ndim == 2: masks_np = masks_np[None, ...]
        masks_np = (masks_np > 0).astype(np.uint8)

        rows = []
        for i in range(masks_np.shape[0]):
            mask = masks_np[i]
            if mask.sum() == 0: continue
            lab = label(mask)
            regions = regionprops(lab)
            if not regions: continue
            prop = max(regions, key=lambda r: r.area)  # keep the largest connected region

            area = float(prop.area) * (actual_ratio**2)
            # Perimeter from the contour (same estimator as the detector's circularity filter)
            cnts, _ = cv2.findContours((lab == prop.label).astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            perim_px = cv2.arcLength(max(cnts, key=cv2.contourArea), True) if cnts else float(prop.perimeter)
            perim = perim_px * actual_ratio
            rows.append({
                "Particle_ID": i + 1,
                "X": prop.centroid[1],
                "Y": prop.centroid[0],
                "Area": area,
                "Eq_Diameter": 2.0 * np.sqrt(area / np.pi) if area > 0 else 0.0,
                "Aspect_Ratio": (prop.axis_major_length / prop.axis_minor_length) if prop.axis_minor_length > 0 else 1.0,
                "Circularity": min(4.0 * np.pi * area / (perim**2), 1.0) if perim > 0 else 0.0
            })
        df = pd.DataFrame(rows)
        if not df.empty:
            df['Nearest_Neighbor_Dist'] = calculate_nnd(df, actual_ratio)

            # Image-level metrics are stored in df.attrs for the UI and the figures
            surface_cov = calculate_surface_coverage(masks_np, img_for_detection, crop_row=crop_row)
            df.attrs['surface_coverage'] = surface_cov
            df.attrs['pixel_size'] = actual_ratio
            _h = crop_row if (crop_row is not None and img_for_detection is not None and 0 < crop_row < img_for_detection.shape[0]) else (img_for_detection.shape[0] if img_for_detection is not None else masks_np.shape[1])
            df.attrs['image_shape'] = (int(_h), int(img_for_detection.shape[1] if img_for_detection is not None else masks_np.shape[2]))

            # Global FFT spacing (single central window)
            fft_val = 0.0
            fft_dim = 0
            if img_for_detection is not None:
                if crop_row is not None and 0 < crop_row < img_for_detection.shape[0]:
                    fft_source_img = img_for_detection[:crop_row, :]
                else:
                    fft_source_img = img_for_detection
                gray = cv2.cvtColor(fft_source_img, cv2.COLOR_RGB2GRAY) if fft_source_img.ndim == 3 else fft_source_img

                img_stem = Path(path_to_csv_file).stem.replace("_results", "")
                fft_img_path = Path(path_to_csv_file).parent / f"{img_stem}_fft.png"
                fft_profile_path = Path(path_to_csv_file).parent / f"{img_stem}_fft_profile.png"

                fft_val, fft_dim = calculate_fft_spacing(
                    gray, actual_ratio,
                    save_path=fft_img_path,
                    save_profile_path=fft_profile_path
                )

            df.attrs['fft_spacing'] = fft_val
            df.attrs['fft_dimension'] = fft_dim
            # Multi-window FFT spacing (mean +/- standard deviation over 5 windows)
            if img_for_detection is not None:
                _m, _sd, _n, _vals, _p = calculate_fft_spacing_multi(gray, actual_ratio, n_windows=5)
                df.attrs['fft_spacing_mean'] = _m
                df.attrs['fft_spacing_std'] = _sd
                df.attrs['fft_n_windows'] = _n
                df.attrs['fft_window_values'] = _vals
            if save:
                img_stem = Path(path_to_csv_file).stem.replace("_results", "")
                seg_path = str(Path(path_to_csv_file).parent / f"{img_stem}_segmented.png")
                visualize_mask(masks_np, img_for_detection, seg_path, save=True, df=df, crop_row=crop_row)

    if df.empty: return df, {}

    # --- STEP 2: SELECT THE METRIC TO PLOT ---
    # Standard mode uses Eq_Diameter; Perspective mode may use contact angle or height
    metric_col, detected_unit = detect_metric_column(df)
    if metric_col is None or metric_col not in df.columns:
        metric_col = 'Eq_Diameter'
        detected_unit = unit

    working_unit = detected_unit if detected_unit else unit
    metric_label = metric_col.replace('_', ' ').replace('deg', '').replace('nm', '').replace('um', '').strip()

    # --- STEP 3: AXIS LIMITS AND BINNING ---
    data = df[metric_col].dropna()

    dynamic_x_max = float(np.ceil(data.max())) if len(data) > 0 else 100.0
    active_x_limit = user_x_limit if user_x_limit is not None and user_x_limit > 0 else dynamic_x_max

    visible_data = data[data <= active_x_limit]

    # Default bin count: square-root rule, at least 5 bins (otherwise 10)
    active_bins = user_bins if user_bins is not None and user_bins > 0 else int(np.ceil(np.sqrt(len(visible_data))))
    if active_bins < 5: active_bins = 10

    display_bin_width = active_x_limit / active_bins

    counts, _ = np.histogram(visible_data, bins=active_bins, range=(0, active_x_limit))
    dynamic_y_max = int(counts.max()) if len(counts) > 0 else 10
    active_y_limit = user_y_limit if user_y_limit is not None and user_y_limit > 0 else dynamic_y_max

    # --- STEP 4: TRENDS DASHBOARD (ellipticity, spacing, coverage) ---
    fig1 = make_subplots(
        rows=1, cols=3,
        subplot_titles=("Ellipticity Trend", "Local Spacing (NND)", "Surface Coverage"),
        specs=[[{"type": "xy"}, {"type": "xy"}, {"type": "domain"}]]
    )
    fig1.add_trace(go.Scatter(x=df[metric_col], y=df['Aspect_Ratio'], mode='markers', marker=dict(color='#e67e22'), text=df['Particle_ID']), row=1, col=1)

    nnd_vals = df['Nearest_Neighbor_Dist'] if 'Nearest_Neighbor_Dist' in df.columns else np.zeros(len(df))
    fig1.add_trace(go.Scatter(x=df[metric_col], y=nnd_vals, mode='markers', marker=dict(color='#3498db'), text=df['Particle_ID']), row=1, col=2)

    # Surface coverage gauge
    cov_val = df.attrs.get('surface_coverage', 0.0)
    fig1.add_trace(go.Indicator(
        mode="gauge+number",
        value=cov_val,
        number={'suffix': "%"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "#2ecc71"},
            'steps': [
                {'range': [0, 50], 'color': "#ecf0f1"},
                {'range': [50, 100], 'color': "#bdc3c7"}
            ]
        }
    ), row=1, col=3)

    fig1.update_xaxes(range=[0, active_x_limit], title_text=f"{metric_label} ({working_unit})", row=1, col=1)
    fig1.update_xaxes(range=[0, active_x_limit], title_text=f"{metric_label} ({working_unit})", row=1, col=2)
    fig1.update_yaxes(title_text="Aspect Ratio", row=1, col=1)
    fig1.update_yaxes(title_text=f"Spacing ({working_unit})", row=1, col=2)
    fig1.update_layout(height=450, template="plotly_white", showlegend=False)
    figs['trends'] = fig1

    # --- STEP 5: SIZE DISTRIBUTION AND CIRCULARITY ---
    fig2 = make_subplots(rows=1, cols=2, subplot_titles=(f"{metric_label} Distribution & Gaussian Fit", f"Circularity vs {metric_label}"))

    # Gaussian fit scaled to histogram counts (pdf x N x bin width)
    if len(visible_data) > 1:
        mu, std = norm.fit(visible_data)
        x_fit = np.linspace(0, active_x_limit, 300)
        raw_pdf_y = norm.pdf(x_fit, mu, std)
        y_fit_scaled = raw_pdf_y * len(visible_data) * display_bin_width
    else:
        mu, std = (data.mean(), data.std()) if len(data) > 0 else (0.0, 0.0)
        x_fit, y_fit_scaled = np.array([0, active_x_limit]), np.array([0, 0])

    fig2.add_trace(go.Histogram(
        x=visible_data, marker_color='#2ecc71', opacity=0.6, name="Histogram",
        xbins=dict(start=0, end=active_x_limit, size=display_bin_width),
        autobinx=False, showlegend=False
    ), row=1, col=1)

    fig2.add_trace(go.Scatter(
        x=x_fit, y=y_fit_scaled, mode='lines',
        line=dict(color='red', width=3),
        name='Gaussian Fit'
    ), row=1, col=1)

    circ_vals = df['Circularity'] if 'Circularity' in df.columns else np.ones(len(df))
    fig2.add_trace(go.Scatter(
        x=df[metric_col], y=circ_vals,
        mode='markers', marker=dict(color='#9b59b6'),
        name='Circularity Trace'
    ), row=1, col=2)

    fig2.add_annotation(
        text=f"<b>Stats</b><br>μ: {mu:.1f} {working_unit}<br>σ: {std:.1f} {working_unit}",
        xref="x2", yref="y2",
        x=active_x_limit * 0.95, y=0.95,
        showarrow=False, align="right",
        bgcolor="rgba(255,255,255,0.8)", bordercolor="black", borderwidth=1
    )

    x_tick_spacing = active_x_limit / 10
    fig2.update_xaxes(range=[0, active_x_limit], dtick=x_tick_spacing, title_text=f"{metric_label} ({working_unit})", row=1, col=1)
    fig2.update_yaxes(range=[0, active_y_limit * 1.15], title_text="Frequency", row=1, col=1)

    fig2.update_xaxes(range=[0, active_x_limit], dtick=x_tick_spacing, title_text=f"{metric_label} ({working_unit})", row=1, col=2)
    fig2.update_yaxes(range=[0, 1.5], title_text="Circularity Index", row=1, col=2)

    fig2.update_layout(
        height=450,
        template="plotly_white",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1)
    )
    figs['dist'] = fig2

    if save and df_input is None:
        df.to_csv(path_to_csv_file, index=False)

    return df, figs


# =====================================================================
# Static matplotlib figure, separate from the interactive
# =====================================================================
def generate_publication_figure(df, save_path=None, metric_col="Eq_Diameter",
                                 metric_label="Equivalent Diameter", unit="nm",
                                 save=True, cmap_name="viridis",
                                 pixel_size=None, image_shape=None, fft_spacing=None):
    """
    Build the 4-panel figure from the particle table.

    Panels: (a) size histogram with Gaussian fit, (b) radial distribution function g(r),
    (c) nearest-neighbour distance vs. size, (d) aspect ratio vs. size.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.colors import Normalize
    from scipy.stats import norm as scipy_norm

    if df is None or df.empty or metric_col not in df.columns:
        return None

    # Resolve the theme name with the same priority as sam_visualize.py,
    # so the figure matches the segmented image
    def _resolve_cmap(name):
        if name == "random_vivid":
            return plt.colormaps["viridis"]
        try:
            import colorcet as cc
            if hasattr(cc.cm, name):
                return getattr(cc.cm, name)
        except Exception:
            pass
        try:
            import cmasher as cmr
            if hasattr(cmr, name):
                return getattr(cmr, name)
        except Exception:
            pass
        try:
            return plt.colormaps[name]
        except Exception:
            return plt.colormaps["viridis"]

    theme_cmap = _resolve_cmap(cmap_name)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "axes.labelsize": 13,
    })
    TITLE_COLOR = "#1a1a1a"

    values = df[metric_col].dropna().values
    if len(values) < 2:
        return None

    fig = plt.figure(figsize=(13, 10))
    gs = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.42)

    cmap = theme_cmap
    norm_metric = Normalize(vmin=values.min(), vmax=values.max())

    # Pixel size and image shape for the spatial panels (fall back to pixels)
    px_size = pixel_size if pixel_size is not None else df.attrs.get("pixel_size")
    img_shape = image_shape if image_shape is not None else df.attrs.get("image_shape")
    sp_unit = unit if px_size else "px"
    px_size = px_size if px_size else 1.0

    # --- (a) Size distribution with Gaussian fit ---
    ax_b = fig.add_subplot(gs[0, 0])
    mu, std = scipy_norm.fit(values)
    n_bins = min(15, max(10, int(np.sqrt(len(values)) / 1.5)))
    counts, bin_edges, patches = ax_b.hist(
        values, bins=n_bins, color="#8fd9c4", edgecolor="white", alpha=0.85
    )
    # Colour each bar by its size using the selected theme
    for patch, left_edge in zip(patches, bin_edges[:-1]):
        patch.set_facecolor(cmap(norm_metric(left_edge)))
    x_lo = max(0.0, values.min() - std)
    x_hi = values.max() + std
    x_fit = np.linspace(x_lo, x_hi, 300)
    ax_b.set_xlim(x_lo, x_hi)
    bin_width = bin_edges[1] - bin_edges[0]
    y_fit = scipy_norm.pdf(x_fit, mu, std) * len(values) * bin_width
    ax_b.plot(x_fit, y_fit, color="#d62728", linewidth=2.2,
              label=f"Gaussian Curve\nμ={mu:.1f} {unit}, σ={std:.1f} {unit}")
    ax_b.set_xlabel(f"{metric_label} ({unit})")
    ax_b.set_ylabel("Frequency")
    ax_b.set_title("(a) Size Distribution", loc="left", fontweight="bold", color=TITLE_COLOR)
    ax_b.legend(frameon=False, fontsize=9, loc="upper right")
    ax_b.spines[["top", "right", "bottom", "left"]].set_visible(True)   # full bounding box

    # --- (b) Radial distribution function g(r) ---
    ax_a = fig.add_subplot(gs[0, 1])
    if "X" in df.columns and "Y" in df.columns and len(df) > 10:
        from scipy.spatial import cKDTree
        xy_all = np.c_[df["X"].values, df["Y"].values] * px_size
        # Use the FFT's central square window, so g(r) and the FFT spacing
        # describe the same region of the micrograph
        fft_dim = df.attrs.get("fft_dimension")
        if img_shape is not None and fft_dim:
            p = int(fft_dim)
            wy0 = (int(img_shape[0]) - p) // 2
            wx0 = (int(img_shape[1]) - p) // 2
            x0, y0 = wx0 * px_size, wy0 * px_size
            W = H = p * px_size
            in_win = ((xy_all[:, 0] >= x0) & (xy_all[:, 0] < x0 + W) &
                      (xy_all[:, 1] >= y0) & (xy_all[:, 1] < y0 + H))
            xy = xy_all[in_win]
        elif img_shape is not None:
            H, W = img_shape[0] * px_size, img_shape[1] * px_size
            x0 = y0 = 0.0
            xy = xy_all
        else:
            xy = xy_all
            H = xy[:, 1].max() - xy[:, 1].min()
            W = xy[:, 0].max() - xy[:, 0].min()
            x0, y0 = xy[:, 0].min(), xy[:, 1].min()
        n_pts = len(xy)
        density = n_pts / (W * H)
        r_max = min(100.0, 0.25 * min(W, H))     # g(r) is shown from 0 to 100
        dr = r_max / 60.0
        edges_r = np.arange(0, r_max + dr, dr)
        # Edge guard: only particles farther than r_max from the border are used as
        # references, so the counting rings are not cut by the image edge
        inside = ((xy[:, 0] > x0 + r_max) & (xy[:, 0] < x0 + W - r_max) &
                  (xy[:, 1] > y0 + r_max) & (xy[:, 1] < y0 + H - r_max))
        ref = xy[inside]
        if len(ref) >= 10:
            # Pair-distance histogram, normalised by the ring area and the mean density
            tree_all = cKDTree(xy)
            tree_ref = cKDTree(ref)
            pairs = tree_ref.sparse_distance_matrix(tree_all, r_max, output_type="coo_matrix")
            d_pairs = pairs.data[pairs.data > 0]
            cnt, _ = np.histogram(d_pairs, bins=edges_r)
            r_mid = 0.5 * (edges_r[:-1] + edges_r[1:])
            ring = 2.0 * np.pi * r_mid * dr
            g_r = cnt / (len(ref) * density * ring)
            line_col = cmap(0.75)               # follows the selected colour theme
            ax_a.plot(r_mid, g_r, color=line_col, linewidth=2.0)
            ax_a.fill_between(r_mid, g_r, 0, color=line_col, alpha=0.30)
            ax_a.axhline(1.0, color="#555555", linestyle="--", linewidth=1.0)   # g = 1: random distribution
            # g(r) peak position: weighted centre of the first hump above 1,
            # ignoring distances below about one particle diameter
            g_s = np.convolve(g_r, np.ones(3) / 3.0, mode="same")
            min_r = 0.8 * float(np.median(values))
            above = np.where((g_s > 1.0) & (r_mid >= min_r))[0]
            if len(above):
                i0 = above[0]
                i1 = i0
                while i1 + 1 < len(g_s) and g_s[i1 + 1] > 1.0:
                    i1 += 1
                w = g_s[i0:i1 + 1] - 1.0
                g_peak_r = float(np.sum(r_mid[i0:i1 + 1] * w) / np.sum(w))
                ax_a.axvline(g_peak_r, color=line_col, linestyle=":", linewidth=1.8,
                             label=f"g(r) peak = {g_peak_r:.1f} {sp_unit}")
            # Global FFT spacing as a vertical reference line
            fft_val = fft_spacing if fft_spacing is not None else df.attrs.get("fft_spacing")
            if fft_val and 0 < float(fft_val) <= r_max:
                ax_a.axvline(float(fft_val), color="#333333", linestyle="--", linewidth=1.6,
                             label=f"FFT spacing = {float(fft_val):.1f} {sp_unit}")
            if ax_a.get_legend_handles_labels()[0]:
                ax_a.legend(frameon=False, fontsize=10, loc="upper right")
            ax_a.set_xlim(0, r_max)
            ax_a.set_ylim(bottom=0)
    ax_a.set_xlabel(f"Distance r ({sp_unit})")
    ax_a.set_ylabel("g(r)")
    ax_a.set_title("(b) Radial Distribution Function", loc="left", fontweight="bold", color=TITLE_COLOR)
    ax_a.spines[["top", "right", "bottom", "left"]].set_visible(True)

    # --- (c) Nearest-neighbour distance vs. size, coloured by size ---
    ax_c = fig.add_subplot(gs[1, 0])
    if "Nearest_Neighbor_Dist" in df.columns:
        sc_c = ax_c.scatter(df[metric_col], df["Nearest_Neighbor_Dist"], c=values,
                             cmap=theme_cmap, s=22, alpha=0.75, edgecolors="none")
        # Colour bar in its own axes just outside the plot, so the plot area keeps its size
        cax_c = ax_c.inset_axes([1.03, 0.0, 0.04, 1.0])
        cb_c = fig.colorbar(sc_c, cax=cax_c)
        cb_c.set_label(f"{metric_label} ({unit})", fontsize=9)
    ax_c.set_xlabel(f"{metric_label} ({unit})")
    ax_c.set_ylabel(f"Nearest-Neighbor Distance ({unit})")
    ax_c.set_title("(c) Local Spacing vs. Particle Size", loc="left", fontweight="bold", color=TITLE_COLOR)
    ax_c.margins(x=0.05, y=0.05)
    ax_c.spines[["top", "right", "bottom", "left"]].set_visible(True)

    # --- (d) Aspect ratio vs. size, coloured by size ---
    ax_d = fig.add_subplot(gs[1, 1])
    if "Aspect_Ratio" in df.columns:
        ar = df["Aspect_Ratio"].values
        sc_d = ax_d.scatter(df[metric_col], ar, c=df[metric_col].values,
                             cmap=theme_cmap, s=22, alpha=0.75, edgecolors="none")
        cax_d = ax_d.inset_axes([1.03, 0.0, 0.04, 1.0])
        cb_d = fig.colorbar(sc_d, cax=cax_d)
        cb_d.set_label(f"{metric_label} ({unit})", fontsize=9)
        ax_d.set_ylim(0, 2.5)      # fixed range keeps images comparable
        ax_d.margins(x=0.05)
    ax_d.set_xlabel(f"{metric_label} ({unit})")
    ax_d.set_ylabel("Aspect Ratio")
    ax_d.set_title("(d) Aspect Ratio vs. Particle Size", loc="left", fontweight="bold", color=TITLE_COLOR)
    ax_d.spines[["top", "right", "bottom", "left"]].set_visible(True)

    fig.suptitle("Particle-Level Morphological and Spatial Analysis",
                  fontsize=13, fontweight="bold", y=0.98)

    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="white")

    if save:
        plt.close(fig)
        return save_path
    else:
        # Left open so the caller can show it with st.pyplot(fig)
        return fig
