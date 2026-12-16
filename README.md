# plane-spotter

Upload a high-resolution satellite image of an airfield and get a **box around each aircraft, with its likely role to check**: small, medium or large civil aircraft, military transport, or military combat and training aircraft.

**Try it in your browser:** [huggingface.co/spaces/Ghongha007/plane-spotter](https://huggingface.co/spaces/Ghongha007/plane-spotter). The model runs in your browser tab; your image is not uploaded. It downloads the model once from [Ghongha007/plane-spotter-rtdetr](https://huggingface.co/Ghongha007/plane-spotter-rtdetr).

**It is a lead, not an identification.** It misses aircraft (especially small ones), sometimes boxes things that aren't aircraft, and mixes up roles. It names a broad role, not the aircraft model, and the military combat class is the weakest. Confirm every aircraft from its shape and size, and from other sources such as dated imagery, flight-tracking data and official records.

**Also:** enter the image's resolution (metres per pixel) and the page cuts the image into pieces that cover the same ground as the training tiles, so aircraft reach the model at the size it learned. It also gives each aircraft a rough size and flags sizes that don't fit the suggested civil role. Download the results as a PNG with the boxes drawn on, a CSV or a JSON file. "Copy positions for osint-visuals" gives each aircraft's position as percentages across and down the image, ready for the [osint-visuals](https://github.com/Ghongha007/osint-visuals) graphics scripts (`--mark "X%,Y%,text"`).

## On the command line

The same model and the same tiling as the page, with what a browser tab can't do:

- **No size limit**, and every processor core: several times faster than the page (the Davis-Monthan example: 9 s, against about 2 minutes in the page).
- **Many images at once:** list them, or `--batch folder/`, with one `summary.csv` counting each type per image.
- **Changes between dates (`--compare`):** give images of the same place in date order, and it matches aircraft across them and lists which stayed, arrived or left (`changes.csv`, and `changes.geojson` for GeoTIFFs). A aircraft that moved counts as one leaving and one arriving, and a missed detection looks like a departure: check each one.
- **Extra passes (`--views 2` or `4`, `--scales`):** scans mirrored and upside-down copies, or other tile sizes, and says for each aircraft how many passes found it (`found_by`). Steady finds are found by every pass; doubtful ones by one. `--min-found 3` keeps only the steady ones.
- **GeoTIFFs**, as files or `https://` links such as Maxar's open data: reads only the area you ask for (`--bbox`), reads the resolution itself (which plane-spotter needs, to size its tiles), and gives every aircraft map coordinates (GeoJSON boxes, for QGIS or Google Earth).

```
pip install "plane-spotter[geo] @ git+https://github.com/Ghongha007/plane-spotter"
plane-spotter image.jpg --mpp 0.3
plane-spotter --batch folder/ --mpp 0.3
plane-spotter day1.tif day2.tif --compare
plane-spotter image.jpg --views 4 --min-found 3
plane-spotter https://.../visual.tif --bbox=-118.489,34.204,-118.481,34.215
```

Results go to `plane-spotter-out/`: for each image a `.png` with numbered boxes, `.csv` and `.json` (and `.geojson` for GeoTIFFs), plus `summary.csv`. `plane-spotter --help` lists every option. The model (149 MB) is downloaded once from Hugging Face and checked against its SHA-256; your images stay on your computer. `[geo]` adds rasterio for GeoTIFFs; without it, ordinary images work. Python 3.10 or later.

Tested on Maxar's open-data GeoTIFFs of Van Nuys airport, Los Angeles, on 9 and 14 January 2025, read straight from the web: 54 and 45 aircraft found; matched aircraft sat about 2 m apart between the dates, and the jets that left and arrived were visible in the images. It also boxed some rooftop units and one road marking, as the page can: check each. On the Davis-Monthan example, one pass finds the page's aircraft; one C-130 scores anywhere from 0.6 to 0.9 depending only on how tiles are resized, and with `--views 4` all four C-130s are found in every pass.

## How well it works

RT-DETR (Apache-2.0) fine-tuned on the real images of [RarePlanes](https://arxiv.org/abs/2006.02963) (253 WorldView-3 scenes of 112 airfields, about 0.3 m per pixel). On the dataset's 2,710 held-back test tiles (full-precision model; the browser's 8-bit model is re-scored in the [model card](model/README.md)):

| | COCO mAP (strict) | Test aircraft |
|---|---|---|
| Finding aircraft, any role | 0.82 (0.98 with a loose box match) | 6,812 |
| Small civil (wingspan under 15 m) | 0.77 | 2,616 |
| Medium civil (15 to 36 m) | 0.83 | 2,874 |
| Large civil (36 m or more) | 0.76 | 967 |
| Military transport, utility or AWACS | 0.71 | 230 |
| Military combat or training aircraft | 0.54 | 125 |

For comparison, the RarePlanes paper's Faster R-CNN baseline scored 0.73 for finding aircraft and 0.68 for the three civil roles. Read these numbers with care: 27 of the test airfields also appear in training (on other dates), so expect worse on new airfields. There were no images without aircraft in training, so expect some false boxes on vehicles and buildings.

Tested on two public-domain NAIP images of Davis-Monthan Air Force Base, Arizona (October 2023, 0.3 m per pixel), which is not in the training data:

- **Active flight line:** all four C-130s were labelled military transport (scores 0.69 to 0.94). One false box on a building roof (medium civil, 0.67), and a C-130 cut off at the image edge was labelled small civil.
- **Aircraft boneyard** (retired aircraft packed wing to wing, many fighters in white protective coating): it boxed almost every aircraft, but called the coated fighters "small civil" and most of the large four-engine transports "large civil", and drew some boxes across two neighbouring aircraft. Roles are least reliable wherever aircraft look unlike a working airfield.

In the browser, one 640-px pass takes about 9 seconds on a laptop (single-threaded WebAssembly), so a 1,600 × 1,300 px image (9 tiles) takes about 80 seconds.

## Files

- `index.html`, `app.js`, `detect.js` (tiles, decoding, merging, sizes), `labels.js`, `style.css`: the in-browser tool (classic scripts, ONNX Runtime Web 1.31.1).
- `model/`: model card, class names, input settings and test results. The ONNX file itself is on Hugging Face.
- `training/`: the Kaggle scripts (train with checkpoint and resume; export to ONNX and re-score).
- `examples/davis-monthan-flightline-2023-naip.jpg`: Davis-Monthan Air Force Base flight line, USDA NAIP, October 2023, 0.3 m per pixel, public domain, via Microsoft Planetary Computer. Davis-Monthan is not one of RarePlanes' 112 airfields.
- `plane_spotter/`: the command line (`config.py` this tool's model, labels and tiling; the rest is shared with the other spotter: `detect.py`, `images.py`, `model.py`, `align.py`, `cli.py`).
- `tests/`: `node tests/detect.test.js`; `python3 -m unittest tests/test_cli.py`; `tests/run.html` with `tests/serve.py` runs the real page on a local image.

## Licence and credit

Code: MIT. Model weights: **CC BY-SA 4.0**, because RarePlanes is CC BY-SA 4.0 (share-alike). No training images are included.

Training data credit: J. Shermeyer, T. Hossler, A. Van Etten, D. Hogan, R. Lewis, and D. Kim. In-Q-Tel - CosmiQ Works and AI.Reverie. RarePlanes Dataset, June 2020. Paper: Shermeyer et al., "RarePlanes: Synthetic Data Takes Flight," WACV 2021, [arXiv:2006.02963](https://arxiv.org/abs/2006.02963).

Made by [OSINT JOURNO](https://www.osintjourno.com). Follow [@osint_journo on Instagram](https://www.instagram.com/osint_journo/) and [OSINT JOURNO on Substack](https://osintjourno.substack.com).
