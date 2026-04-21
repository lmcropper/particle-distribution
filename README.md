# particle-distribution

Analyze microscope images to detect particles, measure diameters, export results to CSV, and optionally generate a diameter histogram.

This project centers on `particle_distribution.py`, which supports two detection/measurement pipelines:

- `contour` mode (recommended): threshold image -> find particle contours -> measure contour-based diameter
- `blob` mode: OpenCV `SimpleBlobDetector` keypoints -> use keypoint diameter

## Features

- Detect dark or light particles
- Optional preprocessing for uneven illumination (`clahe`, `equalize`, `normalize`)
- Area-based filtering to remove noise and very large artifacts
- Multiple contour diameter definitions (`max`, `min`, `equivalent`)
- Pixel and micrometer output in CSV
- Optional debug visualization and per-image inspection pause
- Optional histogram image with summary statistics

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

Dependencies from `requirements.txt`:

- `opencv-python>=4.8.0`
- `numpy>=1.24.0`
- `matplotlib>=3.7.0`

## How to Run

### Option 1: Pass image folder on command line

```bash
python particle_distribution.py path/to/image_folder
```

### Option 2: Use folder picker GUI

```bash
python particle_distribution.py
```

When no folder argument is provided, a Tkinter folder dialog opens.

### Optional output filename

```bash
python particle_distribution.py path/to/image_folder -o my_results.csv
```

The script always writes output to an `outputs` subfolder inside the selected image folder.

## Input/Output Behavior

### Supported input image extensions

- `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`

### Generated outputs

- CSV: `<selected_folder>/outputs/<output_filename>`
- Histogram (if enabled): `<selected_folder>/outputs/<HISTOGRAM_FILENAME>`

CSV columns:

- `Filename`
- `Particle_ID`
- `Diameter_pixels`
- `Diameter_microns`

Micrometer conversion is:

$$
	ext{diameter}_{\mu m} = \text{diameter}_{px} \times \frac{10^6}{\text{PIXELS\_PER\_METER}}
$$

## Configuration: All Tunable Settings

All settings are module-level constants near the top of `particle_distribution.py`.

### 1) Blob detector thresholds

- `MIN_THRESHOLD`: Lower threshold for blob detector scanning
- `MAX_THRESHOLD`: Upper threshold for blob detector scanning
- `THRESHOLD_STEP`: Step size between thresholds

Use these only when `SIZE_METHOD = 'blob'`.

### 2) Particle area filters (pixels)

- `MIN_PARTICLE_AREA`: Rejects tiny detections/noise
- `MAX_PARTICLE_AREA`: Rejects oversized regions/artifacts

Used by both contour and blob workflows.

### 3) Blob shape filters (optional)

- `FILTER_BY_CIRCULARITY`: Enable/disable circularity filtering
- `MIN_CIRCULARITY`: Minimum circularity when enabled
- `FILTER_BY_CONVEXITY`: Enable/disable convexity filtering
- `MIN_CONVEXITY`: Minimum convexity when enabled
- `FILTER_BY_INERTIA`: Enable/disable inertia filtering
- `MIN_INERTIA_RATIO`: Minimum inertia ratio when enabled

Use these only for `blob` mode.

### 4) Particle polarity

- `DETECT_DARK_BLOBS`: 
	- `True`: dark particles on lighter background
	- `False`: light particles on darker background

Affects blob color filtering and contour threshold inversion behavior.

### 5) Preprocessing for contrast/background

- `PREPROCESS_METHOD`: `None`, `'equalize'`, `'clahe'`, `'normalize'`
	- `None`: no preprocessing
	- `'equalize'`: global histogram equalization
	- `'clahe'`: local contrast enhancement (recommended default)
	- `'normalize'`: min-max normalization

CLAHE-specific:

- `CLAHE_CLIP_LIMIT`: contrast limiting strength
- `CLAHE_TILE_GRID_SIZE`: tile grid dimensions for local equalization

### 6) Size measurement pipeline

- `SIZE_METHOD`: `'blob'` or `'contour'`
	- `'blob'`: faster, relies on detector keypoint diameter
	- `'contour'`: generally more physically representative

### 7) Contour thresholding parameters

Used only when `SIZE_METHOD = 'contour'`:

- `USE_ADAPTIVE_THRESHOLD`: adaptive vs global thresholding
- `ADAPTIVE_BLOCK_SIZE`: odd integer neighborhood size
- `ADAPTIVE_C`: constant subtracted from local adaptive threshold
- `BINARY_THRESHOLD`: global threshold value when adaptive is off

### 8) Contour diameter definition

- `DIAMETER_TYPE`: `'max'`, `'min'`, `'equivalent'`
	- `'max'`: major axis of fitted ellipse
	- `'min'`: minor axis of fitted ellipse
	- `'equivalent'`: diameter of equal-area circle

Notes:

- For `'max'`/`'min'`, at least 5 contour points are needed to fit ellipse.
- If ellipse fit fails, code falls back to equivalent diameter.

### 9) Debug and visualization controls

- `DEBUG`: convenience master toggle used by defaults below
- `SHOW_DEBUG_WINDOW`: show per-image detection view
- `SHOW_PREPROCESSED`: side-by-side preprocessed + detections
- `DEBUG_WINDOW_WIDTH`: max width before display resize
- `WAIT_TIME_MS`: frame delay when not pausing
- `PAUSE_FOR_INSPECTION`: pause each image until keypress

In the debug window:

- Press `Esc` to stop visualization of remaining images early.

### 10) Output naming

- `OUTPUT_FILENAME`: default CSV filename used by CLI default
- `HISTOGRAM_FILENAME`: histogram image filename

### 11) Scaling and histogram options

- `PIXELS_PER_METER`: calibration factor for px -> micrometers
- `GENERATE_HISTOGRAM`: enable/disable histogram generation
- `HISTOGRAM_BINS`: bin count in histogram

## Function Reference

### `setup_blob_detector()`

Creates and returns configured OpenCV `SimpleBlobDetector` using all blob-related constants.

### `calculate_blob_diameter(keypoint)`

Returns `keypoint.size` (OpenCV blob diameter estimate in pixels).

### `calculate_contour_diameter(contour, method='equivalent')`

Computes diameter from contour via:

- equivalent-area circle
- ellipse major axis (`max`)
- ellipse minor axis (`min`)

Includes fallback to equivalent diameter when ellipse fit is unavailable/fails.

### `detect_particles_contour(processed, area_min, area_max)`

Thresholds preprocessed grayscale image, finds external contours, filters by area, and returns filtered contour list.

### `preprocess_image(gray)`

Applies optional preprocessing method selected by `PREPROCESS_METHOD`.

### `process_image(image_path, detector)`

Single-image pipeline:

- read image
- grayscale + preprocessing
- detect particles via selected `SIZE_METHOD`
- compute diameters
- optionally create debug visualization

Returns:

- clean results list: `(filename, particle_id, diameter_pixels)`
- debug image (or `None`)

### `resize_for_display(img, max_width=DEBUG_WINDOW_WIDTH)`

Resizes debug image for viewing while preserving aspect ratio.

### `process_folder(folder_path, output_csv_path)`

Processes all supported images in folder, collects results, converts to micrometers, writes CSV, and optionally generates histogram.

### `generate_histogram(diameters_microns, output_path)`

Creates histogram with descriptive stats (count, mean, median, std, min, max) and saves as image.

### `select_folder_gui()`

Opens Tkinter folder picker when folder path is not passed via CLI.

### `main()`

CLI entrypoint:

- argument parsing (`folder`, optional `-o/--output`)
- folder validation
- output folder setup
- starts folder processing

## Tuning Guidance

### First-pass settings for typical microscope images

- Keep `SIZE_METHOD = 'contour'`
- Keep `PREPROCESS_METHOD = 'clahe'`
- Start with broad area bounds, then tighten:
	- lower `MIN_PARTICLE_AREA` until noise appears
	- raise it slightly to remove noise again
- Ensure `DETECT_DARK_BLOBS` matches image polarity

### If too many false positives

- Increase `MIN_PARTICLE_AREA`
- Reduce contrast amplification (`CLAHE_CLIP_LIMIT`)
- In contour mode:
	- increase `BINARY_THRESHOLD` (global mode)
	- adjust `ADAPTIVE_C` and/or `ADAPTIVE_BLOCK_SIZE` (adaptive mode)

### If particles are being missed

- Decrease `MIN_PARTICLE_AREA`
- Increase `MAX_PARTICLE_AREA` if large particles are clipped
- In contour mode:
	- decrease `BINARY_THRESHOLD` (global mode, dark-particle case)
	- tune adaptive settings for local contrast

### Choosing diameter type in contour mode

- Use `equivalent` for area-based single-number size summary
- Use `max` for longest particle extent
- Use `min` for shortest particle extent

## Example Workflow

1. Place microscope images in a folder.
2. Run script once with debug enabled to visually inspect detections.
3. Tune area and threshold/preprocessing settings.
4. Re-run until contours match expected particles.
5. Disable debug window for batch processing speed.
6. Use CSV and histogram for downstream analysis.

## Current Project Layout

```text
particle-distribution/
	particle_distribution.py
	README.md
	requirements.txt
	Inputs/
		outputs/
			particle_diameters.csv
```

## Notes

- The script processes only files in the selected folder root (no recursive subfolder scan).
- Histogram is generated only when at least one particle is detected.