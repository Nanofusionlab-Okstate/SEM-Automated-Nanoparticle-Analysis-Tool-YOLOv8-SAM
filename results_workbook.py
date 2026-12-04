# -*- coding: utf-8 -*-
"""
Batch results table for the SEM/TEM analysis tool.

Maintains a single summary table with one row per analysed image, so results from
many images can be compared at a glance. The format is chosen by the file extension
(.csv or .xlsx). Re-analysing an image replaces its row, so the table has no duplicates.

Columns: image name, unit, calibration, particle count, mean particle size,
mean ± standard deviation of the equivalent diameter, mean nearest-neighbour spacing,
global FFT spacing and surface coverage.

Updated: November 2026
@author: Karishma Begum
"""

from pathlib import Path

import pandas as pd

# Column order of the output table
COLUMNS = [
    "Image",
    "Unit",
    "Calibration (unit/px)",
    "Total Particles",
    "Avg Particle Size",
    "Avg Eq_diameter",
    "Avg Spacing (NND)",
    "Global FFT Spacing",
    "Surface Coverage (%)",
]


def build_workbook_row(image_name, df, ratio, unit, count, diameter_col):
    """
    Build the summary row of one image.
    """
    has_data = df is not None and not df.empty
    attrs = df.attrs if df is not None else {}  # image-level metrics stored by particle_analysis()

    avg_size = float(df[diameter_col].mean()) if has_data else 0.0
    std_size = float(df[diameter_col].std(ddof=0)) if has_data else 0.0
    nnd = float(df["Nearest_Neighbor_Dist"].mean()) if (has_data and "Nearest_Neighbor_Dist" in df.columns) else 0.0

    return {
        "Image": image_name,
        "Unit": unit,
        "Calibration (unit/px)": round(float(ratio), 4),
        "Total Particles": int(count),
        "Avg Particle Size": round(avg_size, 1),
        "Avg Eq_diameter": f"{avg_size:.0f}±{std_size:.0f}",
        "Avg Spacing (NND)": round(nnd, 2),
        "Global FFT Spacing": round(float(attrs.get("fft_spacing", 0.0)), 2),
        "Surface Coverage (%)": round(float(attrs.get("surface_coverage", 0.0)), 2),
    }


def update_results_workbook(xlsx_path, image_name, df, ratio, unit, count, diameter_col):
    """
    Add or replace the row of one image in the summary table and save it.
    """
    xlsx_path = Path(xlsx_path)
    xlsx_path.parent.mkdir(parents=True, exist_ok=True)

    new_row = build_workbook_row(image_name, df, ratio, unit, count, diameter_col)

    is_csv = xlsx_path.suffix.lower() == ".csv"

    # Load the existing table and drop this image's old row, if any
    if xlsx_path.exists():
        try:
            table = pd.read_csv(xlsx_path) if is_csv else pd.read_excel(xlsx_path)
        except Exception:
            table = pd.DataFrame(columns=COLUMNS)  # unreadable file: start a new table
        table = table[table["Image"] != image_name]
    else:
        table = pd.DataFrame(columns=COLUMNS)

    # Append the new row; reindex also fixes the column order of older files
    table = pd.concat([table, pd.DataFrame([new_row])], ignore_index=True).reindex(columns=COLUMNS)

    if is_csv:
        table.to_csv(xlsx_path, index=False)
        return str(xlsx_path)

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        table.to_excel(writer, index=False, sheet_name="Results")
        # Widen each column to fit its longest entry
        sheet = writer.sheets["Results"]
        for idx, col in enumerate(COLUMNS, start=1):
            width = max(len(col), int(table[col].astype(str).str.len().max())) + 3
            sheet.column_dimensions[sheet.cell(row=1, column=idx).column_letter].width = width
    return str(xlsx_path)
