---
license: cc-by-sa-4.0
library_name: onnx
pipeline_tag: object-detection
base_model: PekingU/rtdetr_r50vd
tags:
- object-detection
- remote-sensing
- satellite-imagery
- aircraft
- osint
- rt-detr
- onnx
---

# plane-spotter-rtdetr

An object detector that finds aircraft in high-resolution optical satellite images and suggests a broad role for each: small, medium or large civil aircraft, military transport/utility/AWACS, or military combat and training aircraft. It is RT-DETR (`PekingU/rtdetr_r50vd`, Apache-2.0) fine-tuned by [OSINT JOURNO](https://huggingface.co/OSINT-JOURNO) on the real images of [RarePlanes](https://arxiv.org/abs/2006.02963), exported to ONNX with the matrix-multiply layers quantised to 8 bits.

**Try it in your browser:** [huggingface.co/spaces/Ghongha007/plane-spotter](https://huggingface.co/spaces/Ghongha007/plane-spotter) (the model runs in the visitor's browser; images are not uploaded). Code and training scripts: [github.com/Ghongha007/plane-spotter](https://github.com/Ghongha007/plane-spotter).

## Results

COCO-style evaluation on the official RarePlanes real test tiles (2,710 tiles of 512 px, 6,812 aircraft):

| Version | mAP@[.5:.95] | mAP@.5 | mAP small | CPU s/tile | Size |
|---|---|---|---|---|---|
| ONNX fp32 (not published here) | 0.723 | 0.898 | 0.414 | 0.91 | 172 MB |
| **ONNX int8 (`aircraft_detector_int8.onnx`)** | **0.720** | **0.894** | **0.413** | 0.85 | 149 MB |

Per role, int8 model (mAP@[.5:.95]; test aircraft in brackets): small civil 0.765 (2,616), medium civil 0.827 (2,874), large civil 0.759 (967), military transport/utility/AWACS 0.711 (230), military fighter/attack/trainer/bomber 0.538 (125).

Finding aircraft regardless of role (full-precision model, at the end of training): mAP@[.5:.95] 0.820, mAP@.5 0.985. For comparison, the RarePlanes paper's Faster R-CNN (ResNet-50) baseline reports 0.733 for aircraft and 0.682 for the three civil roles; evaluation details may differ.

**Read these numbers with care.** RarePlanes splits by scene, not by airfield: 27 of the 47 test airfields also appear in training (on other dates), so scores on new airfields will be lower. The training data has no tiles without aircraft, so expect false detections on vehicles, buildings and markings.

A note on the export check: re-running the PyTorch model on CPU in the export notebook gave lower scores (mAP 0.683) than both the ONNX versions and the GPU evaluation at the end of training (0.723), which agree with each other to three decimals. The published ONNX model reproduces the training evaluation; the CPU PyTorch run is the odd one out, and its cause is not yet known.

## Tests on new images

On two public-domain NAIP images of Davis-Monthan Air Force Base, Arizona (October 2023, 0.3 m per pixel; not one of RarePlanes' airfields), run in the browser tool: on the active flight line, all four C-130s were labelled military transport (0.69 to 0.94), with one false box on a roof. In the aircraft boneyard, where retired aircraft are packed wing to wing and many fighters are in white protective coating, it boxed almost every aircraft but called the coated fighters "small civil" and most large four-engine transports "large civil". Role predictions are least reliable for aircraft that look unlike those on working airfields.

## Input and output

- Input `pixel_values`: float32 `[1, 3, 640, 640]`, RGB, the image (or a tile of a larger image) stretched to 640 × 640 without padding, values divided by 255, no mean/std normalisation. See `demo_config.json`.
- Outputs `logits` `[1, 300, 5]` (apply a sigmoid per class) and `pred_boxes` `[1, 300, 4]` (centre x, centre y, width, height as fractions of the input). Class names in output order: `labels.json`.
- Training tiles were 512 px at 0.31 to 0.39 m per pixel (about 180 m across). For other resolutions, cut tiles that cover about the same ground (512 × 0.35 / resolution pixels), with overlap, and merge duplicate boxes. The browser tool does this when the user enters the resolution.

## Classes

Built from each aircraft's `role` attribute in RarePlanes. Civil roles follow the dataset's wingspan groups (FAA wingspan classes): small under 15 m, medium 15 to 36 m, large 36 m or more. The rarest military roles (fighter/interceptor/attack, trainer, bomber) were merged into one class, because RarePlanes has only a few hundred of them in all.

## Training

Real RarePlanes tiles only (no synthetic data). 40 epochs on Kaggle (2 × T4, about 9.7 minutes per epoch), 640 px input, batch 8, AdamW, horizontal and vertical flips and 90° rotations, mixed precision. Validation: 8 whole airfields held out of the official training split (715 tiles), chosen to include one with fighter aircraft; the checkpoint with the best validation mAP was kept (epoch 12 of 40: role accuracy peaked early, while finding aircraft kept improving slightly). Tiles containing military aircraft were shown four times per epoch, because military aircraft are about 3% of the data. Boxes under 2 px were dropped. The scripts are in the GitHub repository.

## Intended use and limits

A lead for open-source researchers and journalists: where the aircraft are in an image and which broad role to check. It is not an identification: it does not name aircraft models, misses aircraft (especially small ones), produces false boxes and confuses roles, most of all among military aircraft. Confirm every aircraft from its shape, dimensions and other sources (dated imagery, flight-tracking data, official records). Aircraft in hangars or shelters are invisible; radar (SAR), oblique views, clouds and lower resolutions will work worse. Do not use it as the basis for any decision that could harm people.

## Licence and credit

The weights are released under **CC BY-SA 4.0**, the licence of the training data. No training images are redistributed here. The base model, RT-DETR, is Apache-2.0.

Training data credit (required by the dataset): J. Shermeyer, T. Hossler, A. Van Etten, D. Hogan, R. Lewis, and D. Kim. In-Q-Tel - CosmiQ Works and AI.Reverie. RarePlanes Dataset, June 2020. Paper: J. Shermeyer et al., "RarePlanes: Synthetic Data Takes Flight," WACV 2021, arXiv:2006.02963. Data accessed from https://registry.opendata.aws/rareplanes in December 2026.
