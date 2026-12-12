# Step 1: train an RT-DETR aircraft detector on RarePlanes (real WorldView-3 tiles, 0.31-0.39 m per pixel)
# Kaggle settings (right panel): Accelerator = GPU (T4 x2 or P100), Internet = ON. No dataset to attach: the
# script downloads RarePlanes (about 3 GB) from its public AWS bucket each run, which takes a few minutes.
#
# FIRST do a quick test: leave DRY_RUN = True and click "Run All" (about 10 minutes, most of it the download).
# If it ends with "DRY RUN OK", set DRY_RUN = False and click "Save Version" -> "Save & Run All (Commit)".
# The full run trains in the background (you can close the tab) and stops itself before Kaggle's 12-hour limit.
# To continue a stopped run: "Add Input" -> "Your Work" -> this notebook's previous version, then commit again;
# it resumes from the last checkpoint.
#
# Data: RarePlanes, CC BY-SA 4.0. Credit: J. Shermeyer, T. Hossler, A. Van Etten, D. Hogan, R. Lewis, and D. Kim.
# In-Q-Tel - CosmiQ Works and AI.Reverie. RarePlanes Dataset, June 2020. Because of the share-alike licence, the
# trained model will be published under CC BY-SA 4.0 with that credit.
# Model: RT-DETR (Apache-2.0) via Hugging Face transformers.

DRY_RUN = True           # True = short test on a few tiles; False = full training
CHECKPOINT = "PekingU/rtdetr_r50vd"   # pretrained RT-DETR, Apache-2.0 (same as the ship model)
IMG_SIZE = 640           # tiles are 512 px; upscaling helps the small planes (median box ~29 px short side)
BATCH = 8
EPOCHS = 40
LR, LR_BACKBONE = 1e-4, 1e-5
EVAL_EVERY = 4           # evaluate on the validation split every N epochs
MIL_REPEAT = 4           # show tiles with military aircraft this many times per epoch (they are only ~3% of planes)
VAL_FRACTION = 0.10      # share of training tiles held out for validation, chosen by whole airfields
TIME_LIMIT_H = 11.0      # stop safely before Kaggle's 12 h limit
SEED = 42

import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.44", "timm", "torchmetrics", "pycocotools"], check=True)

import os, json, glob, math, time, random, tarfile, urllib.request
import numpy as np, torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import AutoImageProcessor, AutoModelForObjectDetection
from torchmetrics.detection import MeanAveragePrecision

T0 = time.time()
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "")
assert DEV == "cuda" or DRY_RUN, "Turn on the GPU accelerator in the right panel."
OUT = "/kaggle/working"; CK = os.path.join(OUT, "ckpt"); os.makedirs(CK, exist_ok=True)
TMP = "/tmp/rareplanes"     # local disk; not saved with the notebook output; os.makedirs(TMP, exist_ok=True)

# ---------- 1. download and unpack RarePlanes (real tiles + annotations) ----------
BUCKET = "https://rareplanes-public.s3.us-west-2.amazonaws.com/real/tarballs/"
PARTS = {"meta": "metadata_annotations.tar.gz", "train": "train/RarePlanes_train_PS-RGB_tiled.tar.gz",
         "test": "test/RarePlanes_test_PS-RGB_tiled.tar.gz"}
def fetch(key):
    dest = os.path.join(TMP, key)
    if os.path.exists(os.path.join(dest, ".done")): return dest
    os.makedirs(dest, exist_ok=True); tgz = os.path.join(TMP, key + ".tar.gz")
    print(f"Downloading {PARTS[key]} ...", flush=True); t = time.time()
    urllib.request.urlretrieve(BUCKET + PARTS[key], tgz)
    print(f"  {os.path.getsize(tgz)/1e9:.2f} GB in {time.time()-t:.0f}s; unpacking", flush=True)
    with tarfile.open(tgz) as tf: tf.extractall(dest)
    os.remove(tgz); open(os.path.join(dest, ".done"), "w").close()
    return dest
META = glob.glob(os.path.join(fetch("meta"), "**", "RarePlanes_Train_Coco_Annotations_tiled.json"), recursive=True)[0]
META_DIR = os.path.dirname(META)
IMG_INDEX = {}
for split in ("train", "test"):
    for p in glob.glob(os.path.join(fetch(split), "**", "*.png"), recursive=True):
        IMG_INDEX[os.path.basename(p)] = p
print("Tiles indexed:", len(IMG_INDEX), f"| {time.time()-T0:.0f}s")

# ---------- 2. classes ----------
# Built from each plane's own "role" field, so military planes keep their labels (the official 3-class role
# files leave them unlabelled). The three rarest military roles are merged: there are only 17 trainers and
# 6 bombers in the training tiles, too few to learn on their own.
CLASSES = ["Small civil transport/utility", "Medium civil transport/utility", "Large civil transport/utility",
           "Military transport/utility/AWACS", "Military fighter, attack, trainer or bomber"]
ROLE2LBL = {"Small Civil Transport/Utility": 0, "Medium Civil Transport/Utility": 1, "Large Civil Transport/Utility": 2,
            "Military Transport/Utility/AWAC": 3, "Military Fighter/Interceptor/Attack": 4, "Military Trainer": 4,
            "Military Bomber": 4}
id2label = dict(enumerate(CLASSES)); label2id = {v: k for k, v in id2label.items()}

def load(js_name):
    js = json.load(open(os.path.join(META_DIR, js_name)))
    by_img = {}
    for a in js["annotations"]:
        x, y, w, h = a["bbox"][:4]
        if w < 2 or h < 2: continue                  # slivers cut off at a tile edge
        by_img.setdefault(a["image_id"], []).append((x, y, w, h, ROLE2LBL[a["role"]], a.get("loc_id")))
    imgs = js["images"]
    missing = [i["file_name"] for i in imgs if i["file_name"] not in IMG_INDEX]
    assert not missing, f"{len(missing)} tiles missing, e.g. {missing[:3]}"
    return imgs, by_img
tr_imgs, tr_by = load("RarePlanes_Train_Coco_Annotations_tiled.json")
te_imgs, te_by = load("RarePlanes_Test_Coco_Annotations_tiled.json")

# validation: hold out whole airfields from the training tiles, so validation planes are never in training tiles
loc_of = {i["id"]: next((b[5] for b in tr_by.get(i["id"], []) if b[5] is not None), None) for i in tr_imgs}
locs = sorted({l for l in loc_of.values() if l is not None}); random.Random(SEED).shuffle(locs)
# start with one airfield that has fighter-type planes (the rarest class), so validation can score it
cnt = lambda l, c: sum(1 for i in tr_imgs if loc_of[i["id"]] == l for b in tr_by.get(i["id"], []) if b[4] == c)
fighter_locs = sorted([l for l in locs if cnt(l, 4) > 0], key=lambda l: abs(cnt(l, 4) - 0.15 * 207))
val_locs, n = set(), 0
if fighter_locs:
    val_locs.add(fighter_locs[0]); n += sum(1 for v in loc_of.values() if v == fighter_locs[0])
for l in locs:
    if l in val_locs: continue
    if n >= VAL_FRACTION * len(tr_imgs): break
    val_locs.add(l); n += sum(1 for v in loc_of.values() if v == l)
va_imgs = [i for i in tr_imgs if loc_of[i["id"]] in val_locs]
tr_imgs = [i for i in tr_imgs if loc_of[i["id"]] not in val_locs]
has_mil = lambda i: any(b[4] >= 3 for b in tr_by.get(i["id"], []))
tr_list = [i for i in tr_imgs for _ in range(MIL_REPEAT if has_mil(i) else 1)]
def count(imgs, by):
    c = [0] * len(CLASSES)
    for i in imgs:
        for b in by.get(i["id"], []): c[b[4]] += 1
    return dict(zip(CLASSES, c))
print(f"train {len(tr_imgs)} tiles ({len(tr_list)} with military repeats) | val {len(va_imgs)} tiles from {len(val_locs)} airfields | test {len(te_imgs)} tiles")
print("train planes per class:", count(tr_imgs, tr_by)); print("val planes per class:", count(va_imgs, tr_by)); print("test planes per class:", count(te_imgs, te_by))

# ---------- 3. dataset ----------
class PlaneDS(Dataset):
    def __init__(self, imgs, by_img, processor, train=False, limit=None):
        self.p, self.train, self.by = processor, train, by_img
        self.imgs = imgs[:limit] if limit else imgs
    def __len__(self): return len(self.imgs)
    def __getitem__(self, k):
        info = self.imgs[k]
        img = Image.open(IMG_INDEX[info["file_name"]]).convert("RGB")
        W, H = img.size
        boxes = [list(b[:5]) for b in self.by.get(info["id"], [])]
        if self.train:                      # overhead views have no "up": flip both ways and rotate by 90 degrees
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                for b in boxes: b[0] = W - b[0] - b[2]
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_TOP_BOTTOM)
                for b in boxes: b[1] = H - b[1] - b[3]
            if random.random() < 0.5 and W == H:   # rotate 90 degrees clockwise: (x, y) -> (H - y - h, x)
                img = img.transpose(Image.ROTATE_270)
                boxes = [[H - b[1] - b[3], b[0], b[3], b[2], b[4]] for b in boxes]
        anns = [{"bbox": b[:4], "category_id": b[4], "area": b[2] * b[3], "iscrowd": 0} for b in boxes]
        enc = self.p(images=img, annotations={"image_id": info["id"], "annotations": anns}, return_tensors="pt")
        gt = torch.tensor([[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in boxes], dtype=torch.float32).reshape(-1, 4)
        gl = torch.tensor([b[4] for b in boxes], dtype=torch.long)
        return enc["pixel_values"][0], enc["labels"][0], {"boxes": gt, "labels": gl, "size": (H, W)}

def collate(batch):
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch], [b[2] for b in batch]

processor = AutoImageProcessor.from_pretrained(CHECKPOINT, size={"height": IMG_SIZE, "width": IMG_SIZE})
lim = 24 if DRY_RUN else None
ds_tr = PlaneDS(tr_list, tr_by, processor, train=True, limit=lim)
ds_va = PlaneDS(va_imgs, tr_by, processor, limit=lim)
ds_te = PlaneDS(te_imgs, te_by, processor, limit=lim)
dl_tr = DataLoader(ds_tr, batch_size=BATCH, shuffle=True, num_workers=2, collate_fn=collate, drop_last=True)
dl_va = DataLoader(ds_va, batch_size=BATCH, shuffle=False, num_workers=2, collate_fn=collate)
dl_te = DataLoader(ds_te, batch_size=BATCH, shuffle=False, num_workers=2, collate_fn=collate)

# ---------- 4. model, optimiser, resume ----------
model = AutoModelForObjectDetection.from_pretrained(CHECKPOINT, id2label=id2label, label2id=label2id,
                                                    ignore_mismatched_sizes=True).to(DEV)
bb = [p for n_, p in model.named_parameters() if "backbone" in n_]
rest = [p for n_, p in model.named_parameters() if "backbone" not in n_]
opt = torch.optim.AdamW([{"params": rest, "lr": LR}, {"params": bb, "lr": LR_BACKBONE}], weight_decay=1e-4)
epochs = 1 if DRY_RUN else EPOCHS
steps_total = epochs * max(1, len(dl_tr))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps_total))))
scaler = torch.cuda.amp.GradScaler(enabled=(DEV == "cuda"))
start_epoch, best_map, history = 0, -1.0, []
prev = sorted(glob.glob("/kaggle/input/**/ckpt/last.pt", recursive=True)) + ([os.path.join(CK, "last.pt")] if os.path.exists(os.path.join(CK, "last.pt")) else [])
if prev and not DRY_RUN:
    st = torch.load(prev[-1], map_location=DEV, weights_only=False)
    model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
    start_epoch, best_map, history = st["epoch"] + 1, st["best_map"], st["history"]
    print(f"Resumed from {prev[-1]} at epoch {start_epoch} (best val mAP {best_map:.3f})")
    src = os.path.join(os.path.dirname(prev[-1]), "best.pt")
    if os.path.exists(src) and src != os.path.join(CK, "best.pt"): os.system(f"cp '{src}' '{CK}/best.pt'")
    bm = glob.glob("/kaggle/input/**/best_model/config.json", recursive=True)
    if bm and not os.path.exists(os.path.join(OUT, "best_model")): os.system(f"cp -r '{os.path.dirname(bm[0])}' '{OUT}/best_model'")

# ---------- 5. evaluation: per class, and "is it an aircraft at all" ----------
@torch.no_grad()
def evaluate(dl, per_class=False):
    model.eval()
    m = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=per_class)
    m1 = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")      # class-agnostic: found the plane?
    for px, _, gts in dl:
        with torch.autocast(device_type="cuda", enabled=(DEV == "cuda")):
            out = model(pixel_values=px.to(DEV))
        res = processor.post_process_object_detection(out, threshold=0.0, target_sizes=[g["size"] for g in gts])
        preds = [{"boxes": r["boxes"].float().cpu(), "scores": r["scores"].float().cpu(), "labels": r["labels"].cpu()} for r in res]
        m.update(preds, [{"boxes": g["boxes"], "labels": g["labels"]} for g in gts])
        m1.update([{**p, "labels": torch.zeros_like(p["labels"])} for p in preds],
                  [{"boxes": g["boxes"], "labels": torch.zeros_like(g["labels"])} for g in gts])
    r, r1 = m.compute(), m1.compute(); model.train()
    out = {"mAP": float(r["map"]), "mAP50": float(r["map_50"]), "mAP_small": float(r["map_small"]),
           "aircraft_mAP": float(r1["map"]), "aircraft_mAP50": float(r1["map_50"])}
    if per_class:
        cls = r["classes"].tolist() if r["classes"].dim() else [int(r["classes"])]
        vals = r["map_per_class"].tolist() if r["map_per_class"].dim() else [float(r["map_per_class"])]
        out["mAP_per_class"] = {CLASSES[int(c)]: float(v) for c, v in zip(cls, vals)}
    return out

def save(name, epoch):
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "epoch": epoch, "best_map": best_map, "history": history}, os.path.join(CK, name))

# ---------- 6. train ----------
model.train(); stopped_early = False
for ep in range(start_epoch, epochs):
    t_ep, tot = time.time(), 0.0
    for i, (px, labels, _) in enumerate(dl_tr):
        labels = [{k: v.to(DEV) for k, v in l.items()} for l in labels]
        with torch.autocast(device_type="cuda", enabled=(DEV == "cuda")):
            loss = model(pixel_values=px.to(DEV), labels=labels).loss
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        scaler.step(opt); scaler.update(); sched.step(); tot += loss.item()
        if DRY_RUN and i >= 2: break
    rec = {"epoch": ep, "loss": tot / max(1, i + 1), "min": (time.time() - t_ep) / 60}
    if DRY_RUN or (ep + 1) % EVAL_EVERY == 0 or ep == epochs - 1:
        rec.update(evaluate(dl_va))
        if rec["mAP"] > best_map:
            best_map = rec["mAP"]; save("best.pt", ep); model.save_pretrained(os.path.join(OUT, "best_model")); processor.save_pretrained(os.path.join(OUT, "best_model"))
    history.append(rec); save("last.pt", ep); print(rec, flush=True)
    json.dump(history, open(os.path.join(OUT, "history.json"), "w"), indent=1)
    hours = (time.time() - T0) / 3600
    if hours + 1.3 * rec["min"] / 60 > TIME_LIMIT_H:
        print(f"Stopping at epoch {ep} to stay inside the time limit ({hours:.1f} h). Attach this output and commit again to resume.")
        stopped_early = True; break

# ---------- 7. final test (official test tiles, run once at the very end) ----------
if not stopped_early:
    if os.path.exists(os.path.join(CK, "best.pt")):
        model.load_state_dict(torch.load(os.path.join(CK, "best.pt"), map_location=DEV, weights_only=False)["model"])
    test = evaluate(dl_te, per_class=True)
    summary = {"classes": CLASSES, "checkpoint": CHECKPOINT, "img_size": IMG_SIZE, "epochs_trained": len(history),
               "best_val_mAP": best_map, "val_airfields": len(val_locs), "test": test,
               "test_planes_per_class": count(te_imgs, te_by),
               "note": ("COCO-style mAP@[.5:.95] on the official RarePlanes real test tiles (2,710 tiles, 512 px). "
                        "aircraft_mAP ignores the class: did it find the plane at all. The test split is by scene, "
                        "and 27 airfields also appear in training, so real-world results will be lower. "
                        "Paper baseline (Faster R-CNN, R50): aircraft mAP 73.3, three civil roles mAP 68.2.")}
    json.dump(summary, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    print("TEST RESULTS:", json.dumps(summary, indent=1))
print("DRY RUN OK: set DRY_RUN = False and commit." if DRY_RUN else "Training finished.")
