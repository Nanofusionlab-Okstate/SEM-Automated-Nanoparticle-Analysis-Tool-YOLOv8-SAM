# SEM - Automated Nanoparticle Analysis Tool

Machine-learning framework for quantitative SEM nanoparticle metrology using object detection (YOLOv8) and instance segmentation (Segment Anything / SAM). Companion code for the paper:

> **Machine Learning Integrated Object Detection and Instance Segmentation for Automated Qualitative Nanoparticle Metrology in Electron Microscopy**
> 
> Karishma Begum, Vikas Reddy Paduri, Nagarajan Anna Ramesh Babu, Ritesh Sachan*
> Oklahoma State University, School of Mechanical and Aerospace Engineering
> *Corresponding author: rsachan@okstate.edu
> *(citation details to be updated with journal/DOI upon publication)*

Given a raw SEM micrograph, the tool detects individual nanoparticles, separates physically touching particles, filters out noise and artifacts, calibrates pixel measurements to physical units from the embedded scale bar, and reports particle-level and population-level morphology, spatial organization, and batch-level comparisons — through an interactive web interface.

---

## Table of contents

- [Pipeline overview](#pipeline-overview)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Model weights](#model-weights)
- [Usage](#usage)
- [Output files](#Outputfiles)
- [Module overview](#module-overview)
- [Validation](#validation)
- [Citation](#citation)
- [License](#license)
- [Contact](#contact)

---

## Pipeline overview

1. **Scale calibration** (`scripts/metrology.py`) - locates the embedded scale bar in the SEM micrograph footer and converts it to a pixel-to-physical-unit (nm/px) calibration ratio, via template matching against known scale-bar labels with an OCR fallback (Tesseract) for unseen labels.
2. **Detection** (`scripts/detector.py`) - a custom-trained YOLOv8 model proposes candidate nanoparticle bounding boxes, which are passed to Meta's Segment Anything Model (SAM, ViT-H) to produce pixel-accurate instance segmentation masks.
3. **De-clustering and filtering** (`scripts/detector.py`) - watershed-based splitting separates masks that correspond to multiple physically touching particles; an adaptive-threshold rescue stage recovers particles missed by the primary detector; shape-based filters (minimum area, minimum circularity, maximum aspect ratio) remove noise and non-particle artifacts.
4. **Quantitative metrology** (`scripts/analysis.py`) - computes per-particle morphology (equivalent diameter, perimeter, circularity, aspect ratio) and spatial descriptors (nearest-neighbor distance, FFT-derived characteristic spacing, surface coverage).
5. **Batch-level categorization** (`scripts/clustering.py`) - K-means clustering of analyzed micrographs by mean particle size, for organizing large multi-condition datasets.
6. **Visualization & reporting** (`scripts/sam_visualize.py`, `scripts/analysis.py`, `app.py`) - diameter-coded heatmaps, interactive Plotly dashboards, publication-ready static figures, and exportable PDF reports, all served through a Streamlit interface.
7. **Perspective Mode** (`scripts/perspective.py`) - a parallel pipeline for tilted/oblique SEM micrographs. It detects particles with a dual-confidence YOLO pass (a primary pass plus a low-confidence recall pass for faint particles, with adaptive-threshold rescue boxes), filters by shape (solidity, circularity, aspect ratio) and SAM mask confidence, resolves occluded/stacked particles by area-ranked front-particle-wins logic, and computes per-particle contact angle, height, and base diameter from spherical-cap geometry.

See the paper's Methodology section for the full technical description, matching criteria, and formulas (including the independent validation against ImageJ described below).

New Updates since (not included in the paper yet)

The paper describes the SEM pipeline and Perspective Mode. The following were added to the code afterwards and are not described in the paper:

TEM support (new, in development). A SEM / TEM switch in the sidebar selects the microscope type. For TEM:
scripts/tem_calibration.py reads the pixel size from the TIFF header, measures the scale bar in the information strip below the image, reads its label with OCR and cross-checks the two values. The source used (header, scale bar or fallback) is shown on an audit image, and the information strip is cropped off before analysis.

scripts/tem_segmentation.py segments dark particles on a light background with classical image processing (background correction, thresholding and a watershed split of touching particles). The YOLO model is trained on SEM images, so it is not used for TEM by default.

The analysis, visualization and export steps are shared with SEM.

TEM results have not been compared with ImageJ or another reference method, so treat them as preliminary. Perspective Mode is for SEM micrographs.

Minimum diameter in nm. The size filter is entered as a minimum equivalent diameter in nm and converted to a pixel area for each image from its own calibration, so the same value works at any magnification. Earlier versions used a fixed pixel area of 20 (updated this). A floor of 7 pixels of area (about 3 pixels across) is always applied, because circularity and aspect ratio cannot be measured on smaller objects.

Metrics saved with the image. The values shown in the interface (calibration, particle count, average size, spacing, FFT spacing, surface coverage) are also saved as a picture next to the segmented image (scripts/summarized_image.py).

Batch results table. One table per session with one row per analysed image (scripts/results_workbook.py).

Interface and file handling. The colour theme can be changed after a run without repeating the analysis; Clear All clears the screen but keeps the saved files; results are saved in a folder per user and date; uploaded file names are cleaned before they are used in file paths

## Repository structure (new updates included)

```
.
├── app.py                        # Streamlit application (entry point)
├── scripts/
│   ├── sem_templates/            # Scale-bar label templates used for calibration (add your own as needed)
│   ├── detector.py               # YOLOv8 + SAM detection, de-clustering, filtering
│   ├── data_reader.py            # Image I/O: TIFF / PNG / JPEG / standard formats
│   ├── metrology.py              # SEM scale-bar calibration (template matching + OCR)
│   ├── tem_calibration.py        # (new) TEM calibration: TIFF header + scale-bar cross-check, info-strip crop
│   ├── tem_segmentation.py       # (new) TEM segmentation of dark particles (classical image processing)
│   ├── analysis.py               # Particle-level & population-level metrology
│   ├── sam_visualize.py          # Mask overlays, heatmaps, annotated figures
│   ├── summarized_image.py       # (new) Saves the UI metrics next to the segmented image
│   ├── results_workbook.py       # (new) Batch results table (one row per image)
│   ├── clustering.py             # Batch-level K-means categorization
│   ├── validator.py              # Pre-screening of micrographs for analysis viability
│   └── perspective.py            # Perspective-mode pipeline: contact angle, height, base diameter for tilted micrographs
├── outputs/                      # Analysis outputs are written here at runtime (git-ignored)
├── examples/                     # Example input micrographs (optional, add your own)
├── requirements.txt
└── README.md

```

Model weight files (`best12x.pt`, `sam_vit_h_4b8939.pth`) are **not** committed to this repository (see [Model weights](#model-weights)) - they belong at the repository root, alongside `app.py`.

## Installation

```bash
git clone https://github.com/<your-username>/SEM-Automated-Nanoparticle-Analysis-Tool-YOLOv8-SAM.git
cd sem-nanoparticle-analysis-tool

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

**System dependency:** the scale-bar calibration's OCR fallback uses [Tesseract OCR](https://github.com/tesseract-ocr/tesseract), which must be installed separately and available on your `PATH`:

```bash
# Ubuntu/Debian
sudo apt-get install tesseract-ocr

# macOS
brew install tesseract
```

A CUDA-capable GPU is strongly recommended for the YOLO + SAM detection stage (it will fall back to CPU automatically, but will be considerably slower).

**License note:** this repository's own code is released under the MIT License (see [LICENSE](LICENSE)). It depends on [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), which is licensed under AGPL-3.0. AGPL-3.0 is a copyleft license — if you build on or redistribute this pipeline (including as a hosted service), Ultralytics' AGPL terms apply to that dependency, and you may need either to comply with AGPL for your own distribution or obtain a commercial license from Ultralytics for closed-source use. This does not affect academic/research use of this repository as-is.

## Model weights

Two model checkpoints are required and must be placed in the **repository root** (same folder as `app.py`):

| File | Model | Source |
|---|---|---|
| `best12x.pt` | Custom-trained YOLOv8 nanoparticle detector by Genc etl | https://drive.google.com/drive/folders/1-ooqb_eBRD0WLau7fTwLcZzDW7jWfmDM|
| `sam_vit_h_4b8939.pth` | Segment Anything (ViT-H) |https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth|

> `mobile_sam.pt` is referenced as an optional lighter-weight SAM variant for future use and is not required to run the current pipeline.

Download both files and place them directly in the repository root:

```
sem-Automated-Nanoparticle-Analysis-Tool-YOLOv8-SAM/
├── app.py
├── best12x.pt              <-- place here
├── sam_vit_h_4b8939.pth    <-- place here
└── scripts/...
```

## Usage

Launch the interactive application:

```bash
streamlit run app.py
```
This opens a browser-based interface. A typical session:

Enter your name in the sidebar. Results are saved in outputs/<date>_<name>/, so different users do not mix their files.
Upload one or more micrographs (.tif, .png, .jpg).
Choose the microscope type: SEM, or TEM (new, see Updates since the paper). For TEM, tick "Dark particles on light background" if the particles are darker than the background.
Choose the analysis mode: Standard Mode, or Perspective Mode for tilted SEM micrographs.
Calibration: Automatic reads the scale bar (SEM) or the file header and scale bar (TEM, new). Manual uses the pixel count and real size you enter, for every image.
Particle filters (Standard Mode): minimum diameter in nm, minimum circularity and maximum aspect ratio. The minimum diameter is converted to pixels for each image from its own calibration, with a floor of 7 pixels of area (about 3 pixels across), below which size and shape cannot be measured reliably. The circularity and aspect-ratio filters apply to SEM images.
Optional region of interest: draw a rectangle or circle with the ROI tools to analyse only part of an image. For dense images with very small particles, a smaller region lets the detector work on a larger view of the particles.
Click Run Analysis. For each image the app shows the calibration audit, the segmented image, the metrics, the raw data table (click a row to highlight that particle) and the analysis dashboards. The colour theme can be changed afterwards without running the analysis again.
Export: download the segmented image, the CSV, a ZIP of all outputs, or a PDF report of selected samples. Clear All clears the screen only; saved files in outputs/ are not deleted.

## Output files

For each image, files are saved in outputs/<date>_<name>/<image name>/:

## File	Content
<image>_results.csv	One row per particle: position, area, equivalent diameter, aspect ratio, circularity, nearest-neighbor distance
<image>_segmented.png	Segmented image with the colour bar
<image>_segmented_image.png	Segmented image without the colour bar, for figures
<image>_Analyzed.png	Segmented image with the reported metrics (calibration, particle count, average size, spacing, FFT spacing, surface coverage) printed beside it
<image>_yolo_boxes.png	Candidate boxes found by the detector (SEM)
<image>_fft.png, <image>_fft_profile.png	FFT crop and radial profile used for the global FFT spacing

## Module overview
File	Purpose
detector.py	YOLOv8 candidate detection, SAM segmentation, watershed de-clustering, adaptive-threshold rescue, size and shape filtering
data_reader.py	Loads SEM and TEM images (TIFF, DM3/DM4, and standard formats) and normalizes them to 8-bit RGB
metrology.py	SEMCalibrator class: scale-bar detection via template matching with OCR fallback
tem_calibration.py (new)	TEMCalibrator class: pixel size from the TIFF header, cross-checked against the measured scale bar and its OCR label; locates and crops the information strip; inverts the image for dark particles
tem_segmentation.py (new)	segment_dark_particles: background-corrected thresholding and watershed splitting for dark particles on a light background
analysis.py	Per-particle morphology and spatial metrology (particle_analysis), nearest-neighbor distance, result formatting/export, and the 4-panel publication figure (generate_publication_figure)
sam_visualize.py	Mask overlays, diameter-coded heatmaps, annotated figure rendering
summarized_image.py (new)	Builds the metric rows shown in the UI and saves them next to the segmented image
results_workbook.py (new)	Adds or replaces one row per image in the batch results table (.xlsx or .csv)
clustering.py	DatasetSorter: K-means batch categorization by mean particle size
validator.py	Pre-screens micrographs for analysis viability (circularity/solidity checks) before detection; currently disabled in app.py
perspective.py	Perspective-mode pipeline: dual-confidence detection, occlusion resolution, and contact-angle/height/base-diameter metrology for tilted micrographs
app.py	Streamlit application tying the full pipeline together

## Validation

The framework's particle detections were independently validated against [ImageJ](https://imagej.net/)'s threshold-based particle analysis on four representative SEM micrographs, using a one-to-one nearest-centroid matching procedure. Pooled across the four micrographs, the framework achieved a precision of 0.97, recall of 0.94, F1 score of 0.95, and a particle-size correlation of 0.94 against ImageJ. Full methodology, matching criteria, and per-image results are reported in the paper's Validation section.

## Citation (Submitted for review, not yet published)

If you use this code, please cite:

```bibtex
@article{begum_sem_ml_framework,
  title   = {Machine Learning Integrated Object Detection and Instance Segmentation for Automated Qualitative Nanoparticle Metrology in Electron Microscopy},
  author  = {Begum, Karishma and Paduri, Vikas Reddy and Ramesh Babu, Nagarajan Anna and Sachan, Ritesh},
  journal = {TBD},
  year    = {2026},
  note    = {Manuscript under review}
}
```
*(Update with the final journal, volume, page, and DOI once published.)*

## License

This project is licensed under the MIT License - see [LICENSE](LICENSE) for details.

## Contact

Questions about this code or the underlying research can be directed to the corresponding author, Ritesh Sachan (rsachan@okstate.edu), Karishma Begum (kbegum@okstate.edu), Vikas Reddy Paduri (vpaduri@okstate.edu) or by opening an issue on this repository.
