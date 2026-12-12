// The model's 5 classes (RarePlanes roles), in output order. Civil sizes follow RarePlanes' own wingspan groups
// (FAA wingspan classes): small under 15 m, medium 15 to 36 m, large 36 m or more. The rarest military roles
// (fighter/attack, trainer, bomber) were merged into one class for training.
window.SS_LABELS = [
  { n: "Small civil aircraft", help: "wingspan under 15 m: light aircraft, small turboprops, small business jets", span: [0, 15] },
  { n: "Medium civil aircraft", help: "wingspan 15 to 36 m: business and regional jets, narrow-body airliners", span: [15, 36] },
  { n: "Large civil aircraft", help: "wingspan 36 m or more: wide-body airliners and large freighters", span: [36, 90] },
  { n: "Military transport, utility or AWACS", mil: true, help: "cargo, tanker, utility and early-warning aircraft" },
  { n: "Military combat or training aircraft", mil: true, help: "fighters, attack aircraft, trainers and bombers, merged in training (the weakest class)" },
];
window.SS_MODEL = {
  url: "https://huggingface.co/Ghongha007/plane-spotter-rtdetr/resolve/main/aircraft_detector_int8.onnx",
  bytes: 148976332, revision: "v1",
  // 8-bit model as used here, on the 2,710 test tiles (export_report.json). aircraft_* (any role) were measured on the
  // full-precision model in training; the 8-bit model is within 0.01 of it on every other score.
  test: { tiles: 2710, mAP: 0.720, mAP50: 0.894, mAP_small: 0.413, aircraft_mAP: 0.820, aircraft_mAP50: 0.985,
    per_class: [0.765, 0.827, 0.759, 0.711, 0.538] },
};
