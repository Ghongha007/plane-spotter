# Step 2: convert the trained aircraft detector to ONNX (for the free in-browser tool) and check it is still accurate.
# Kaggle settings (right panel): Accelerator = NONE (CPU is enough, uses no GPU quota), Internet = ON.
# Input (Add Input): "Your Work" -> the training notebook's finished version. It must contain best_model/
# (config.json, model.safetensors, preprocessor_config.json). The RarePlanes test tiles are downloaded again here.
# Click "Save Version" -> "Save & Run All (Commit)". About 1 to 2 hours on CPU (2,710 test tiles, three versions).
#
# Output (/kaggle/working/onnx/):
#   aircraft_detector_fp32.onnx  full-precision model (~170 MB)
#   aircraft_detector_int8.onnx  smaller model for the browser (MatMul layers quantised to 8-bit)
#   labels.json, demo_config.json, export_report.json (scores of all three versions on the same test tiles)

QUICK = False            # True = check the conversion on 20 test tiles only (~10 min with the download); False = full test split
INT8_OPS = ["MatMul", "Gemm"]   # quantise the transformer layers only; convolution layers stay full precision

import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.44", "timm", "torchmetrics",
                "pycocotools", "onnx", "onnxruntime"], check=True)

import os, json, glob, time, tarfile, urllib.request
import numpy as np, torch, onnx, onnxruntime as ort
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection
from torchmetrics.detection import MeanAveragePrecision
from onnxruntime.quantization import quantize_dynamic, QuantType

T0 = time.time()
OUT = "/kaggle/working/onnx"; os.makedirs(OUT, exist_ok=True)
FP32, INT8 = os.path.join(OUT, "aircraft_detector_fp32.onnx"), os.path.join(OUT, "aircraft_detector_int8.onnx")

# ---------- 1. find the model and the test split ----------
cfgs = glob.glob("/kaggle/input/**/best_model/config.json", recursive=True)
assert cfgs, "best_model/config.json not found: attach the training notebook's output as an input."
MODEL_DIR = os.path.dirname(cfgs[0]); print("Model:", MODEL_DIR)
TMP = "/tmp/rareplanes"; os.makedirs(TMP, exist_ok=True)
BUCKET = "https://rareplanes-public.s3.us-west-2.amazonaws.com/real/tarballs/"
def fetch(key, part):
    dest = os.path.join(TMP, key)
    if os.path.exists(os.path.join(dest, ".done")): return dest
    os.makedirs(dest, exist_ok=True); tgz = dest + ".tar.gz"
    print("Downloading", part, flush=True); urllib.request.urlretrieve(BUCKET + part, tgz)
    with tarfile.open(tgz) as tf: tf.extractall(dest)
    os.remove(tgz); open(os.path.join(dest, ".done"), "w").close(); return dest
META = glob.glob(os.path.join(fetch("meta", "metadata_annotations.tar.gz"), "**", "RarePlanes_Test_Coco_Annotations_tiled.json"), recursive=True)[0]
IMG_INDEX = {os.path.basename(p): p for p in glob.glob(os.path.join(fetch("test", "test/RarePlanes_test_PS-RGB_tiled.tar.gz"), "**", "*.png"), recursive=True)}

processor = AutoImageProcessor.from_pretrained(MODEL_DIR)
model = AutoModelForObjectDetection.from_pretrained(MODEL_DIR).eval()
id2label = {int(k): v for k, v in model.config.id2label.items()}
H_IN, W_IN = processor.size["height"], processor.size["width"]
print(f"{len(id2label)} classes, input {W_IN}x{H_IN}, {sum(p.numel() for p in model.parameters())/1e6:.1f}M parameters")

# the same labels as in training: each plane's role, rarest military roles merged
CLASSES = ["Small civil transport/utility", "Medium civil transport/utility", "Large civil transport/utility",
           "Military transport/utility/AWACS", "Military fighter, attack, trainer or bomber"]
assert [id2label[i] for i in range(len(CLASSES))] == CLASSES, "class order differs from training"
ROLE2LBL = {"Small Civil Transport/Utility": 0, "Medium Civil Transport/Utility": 1, "Large Civil Transport/Utility": 2,
            "Military Transport/Utility/AWAC": 3, "Military Fighter/Interceptor/Attack": 4, "Military Trainer": 4,
            "Military Bomber": 4}
test_js = json.load(open(META))
gt_by_img = {}
for a in test_js["annotations"]:
    x, y, w, h = a["bbox"][:4]
    if w < 2 or h < 2: continue
    gt_by_img.setdefault(a["image_id"], []).append(([x, y, x + w, y + h], ROLE2LBL[a["role"]]))
images = test_js["images"][:20] if QUICK else test_js["images"]
print(f"test tiles: {len(images)}")

# ---------- 2. export to ONNX ----------
class Wrap(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, pixel_values):
        o = self.m(pixel_values=pixel_values)
        return o.logits, o.pred_boxes

dummy = torch.zeros(1, 3, H_IN, W_IN)
kw = dict(input_names=["pixel_values"], output_names=["logits", "pred_boxes"], opset_version=17, do_constant_folding=True)
with torch.no_grad():
    try: torch.onnx.export(Wrap(model), (dummy,), FP32, dynamo=False, **kw)
    except TypeError: torch.onnx.export(Wrap(model), (dummy,), FP32, **kw)   # older torch has no dynamo argument
onnx.checker.check_model(FP32)
quantize_dynamic(FP32, INT8, weight_type=QuantType.QInt8, op_types_to_quantize=INT8_OPS)
size_mb = {k: os.path.getsize(p) / 1e6 for k, p in (("fp32", FP32), ("int8", INT8))}
print("ONNX sizes (MB):", {k: round(v, 1) for k, v in size_mb.items()}, f"| {time.time()-T0:.0f}s")

# ---------- 3. the same post-processing the browser demo will use ----------
def postprocess(logits, boxes, W, H, top=300):
    """logits [Q,C], boxes [Q,4] (cx,cy,w,h, 0-1) -> top detections in original pixels (x1,y1,x2,y2)."""
    scores = 1 / (1 + np.exp(-logits))                     # RT-DETR uses sigmoid scores, not softmax
    flat = scores.reshape(-1); idx = np.argsort(-flat)[:top]
    q, lbl = idx // scores.shape[1], idx % scores.shape[1]
    cx, cy, w, h = boxes[q].T
    xyxy = np.stack([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H], 1)
    return xyxy, flat[idx], lbl

sess = {k: ort.InferenceSession(p, providers=["CPUExecutionProvider"]) for k, p in (("onnx_fp32", FP32), ("onnx_int8", INT8))}
metrics = {k: MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=True) for k in ("torch_fp32", "onnx_fp32", "onnx_int8")}
secs = {k: 0.0 for k in metrics}; max_diff = {"onnx_fp32": 0.0, "onnx_int8": 0.0}

# ---------- 4. score all three versions on the same test images ----------
for n, info in enumerate(images):
    img = Image.open(IMG_INDEX[info["file_name"]]).convert("RGB"); W, H = img.size
    px = processor(images=img, return_tensors="pt")["pixel_values"]
    g = gt_by_img.get(info["id"], [])
    target = [{"boxes": torch.tensor([b for b, _ in g], dtype=torch.float32).reshape(-1, 4),
               "labels": torch.tensor([l for _, l in g], dtype=torch.long)}]
    t = time.time()
    with torch.no_grad(): o = model(pixel_values=px)
    secs["torch_fp32"] += time.time() - t
    ref = (o.logits[0].numpy(), o.pred_boxes[0].numpy())
    outs = {"torch_fp32": ref}
    for k, s in sess.items():
        t = time.time(); lg, bx = s.run(None, {"pixel_values": px.numpy()}); secs[k] += time.time() - t
        outs[k] = (lg[0], bx[0])
        max_diff[k] = max(max_diff[k], float(np.abs(1 / (1 + np.exp(-lg[0])) - 1 / (1 + np.exp(-ref[0]))).max()))
    for k, (lg, bx) in outs.items():
        b, sc, lb = postprocess(lg, bx, W, H)
        metrics[k].update([{"boxes": torch.tensor(b, dtype=torch.float32), "scores": torch.tensor(sc, dtype=torch.float32),
                            "labels": torch.tensor(lb, dtype=torch.long)}], target)
    if n % 50 == 0: print(f"{n}/{len(images)} images | {time.time()-T0:.0f}s", flush=True)

# ---------- 5. report ----------
report = {"test_images": len(images), "quick_check": QUICK, "input_size": [H_IN, W_IN], "opset": 17,
          "int8_ops": INT8_OPS, "size_mb": size_mb, "max_score_diff_vs_torch": max_diff, "versions": {}}
for k, m in metrics.items():
    r = m.compute()
    cls = r["classes"].tolist() if r["classes"].dim() else [int(r["classes"])]
    pcs = r["map_per_class"].tolist() if r["map_per_class"].dim() else [float(r["map_per_class"])]
    report["versions"][k] = {"mAP": float(r["map"]), "mAP50": float(r["map_50"]), "mAP_small": float(r["map_small"]),
                             "mAP_per_class": {CLASSES[int(c)]: float(v) for c, v in zip(cls, pcs)},
                             "cpu_sec_per_image": secs[k] / len(images)}
report["note"] = ("COCO-style mAP@[.5:.95] on the official RarePlanes real test tiles (5 classes). "
                  "torch_fp32 runs in full precision on CPU, so it can differ slightly from the GPU mixed-precision "
                  "score in results.json.")
json.dump(report, open(os.path.join(OUT, "export_report.json"), "w"), indent=1)
json.dump({str(k): v for k, v in id2label.items()}, open(os.path.join(OUT, "labels.json"), "w"), indent=1)
pp = processor.to_dict()
json.dump({"input_name": "pixel_values", "outputs": ["logits", "pred_boxes"], "input_size": [H_IN, W_IN],
           "resize": "stretch to input_size (no padding)", "rescale_factor": pp.get("rescale_factor", 1 / 255),
           "do_normalize": bool(pp.get("do_normalize", False)), "image_mean": pp.get("image_mean"),
           "image_std": pp.get("image_std"), "channel_order": "RGB, NCHW", "scores": "sigmoid(logits)",
           "boxes": "pred_boxes = (cx, cy, w, h) as fractions of the image"},
          open(os.path.join(OUT, "demo_config.json"), "w"), indent=1)
print("EXPORT REPORT:", json.dumps(report, indent=1))
print(f"Done in {(time.time()-T0)/60:.0f} min.")
