"""Fine-tune an ImageNet ResNet-50 on FER2013 (7 expressions) as the project's face encoder.

Splits follow the official protocol: Training (28,709) to learn, PublicTest (3,589) to
pick the best epoch, PrivateTest (3,589) reported once at the end. Because 288 PrivateTest
images also appear in Training, PrivateTest accuracy is reported both on the official split
and on a de-duplicated subset.

Outputs in results/face_encoder/:
  run_log.txt, config.json, training_history.csv (per epoch), test_metrics.json
  checkpoints/fer_resnet50_best.pt   (git-ignored; ~95 MB)

Usage:
  python scripts/train_face_encoder.py               # full run
  python scripts/train_face_encoder.py --max-steps 30 --epochs 1 --out-name face_encoder_smoke
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.fer2013 import FER2013_CLASSES, parse_fer2013_csv  # noqa: E402
from src.evaluation.metrics import classification_metrics  # noqa: E402
from src.features.face import fer_input  # noqa: E402
from src.models.face import build_fer_resnet50  # noqa: E402
from src.utils.config import load_paths  # noqa: E402
from src.utils.run_log import RunLog  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


def to_uint8(images: np.ndarray) -> np.ndarray:
    return np.round(images * 255).astype(np.uint8)


@torch.no_grad()
def evaluate(model, x_u8: torch.Tensor, y: np.ndarray, size: int, bs: int = 256) -> tuple[dict, np.ndarray]:
    model.eval()
    probs = []
    for i in range(0, len(x_u8), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(fer_input(x_u8[i:i + bs], size).contiguous(memory_format=torch.channels_last))
        probs.append(torch.softmax(logits.float(), -1).cpu().numpy())
    probs = np.concatenate(probs)
    return classification_metrics(y, probs.argmax(1), len(FER2013_CLASSES)), probs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=None, help="stop each epoch early (smoke test)")
    ap.add_argument("--out-name", default="face_encoder")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for FER2013 fine-tuning")
    device = "cuda"
    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True  # fixed input size; speed over bit-exact repeatability

    paths = load_paths()
    out_dir = paths["results_dir"] / args.out_name
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(out_dir, "FER2013 face encoder: ImageNet ResNet-50 fine-tuning (7 classes)")

    splits = parse_fer2013_csv(paths["fer2013_dir"] / "fer2013.csv")
    data = {k: (to_uint8(v["images"]), v["labels"]) for k, v in splits.items()}
    train_hashes = {hashlib.md5(im.tobytes()).hexdigest() for im in data["Training"][0]}
    dedup_mask = np.array([hashlib.md5(im.tobytes()).hexdigest() not in train_hashes
                           for im in data["PrivateTest"][0]])
    log(f"splits: " + ", ".join(f"{k} {len(v[1])}" for k, v in data.items())
        + f" | PrivateTest images not in Training: {dedup_mask.sum()}")

    x_tr = torch.from_numpy(data["Training"][0][:, None]).to(device)
    y_tr = torch.from_numpy(data["Training"][1]).to(device)
    x_val = torch.from_numpy(data["PublicTest"][0][:, None]).to(device)
    x_te = torch.from_numpy(data["PrivateTest"][0][:, None]).to(device)
    y_val, y_te = data["PublicTest"][1], data["PrivateTest"][1]

    model = build_fer_resnet50(len(FER2013_CLASSES)).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, nesterov=True,
                          weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(y_tr) / args.batch_size)
    if args.max_steps:
        steps_per_epoch = min(steps_per_epoch, args.max_steps)
    total, warm = args.epochs * steps_per_epoch, int(args.warmup_epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    gen = torch.Generator().manual_seed(args.seed)
    settings = {**vars(args), "optimizer": "SGD nesterov momentum 0.9", "schedule": "linear warmup + cosine",
                "augmentation": "GPU affine: rotation +/-10 deg, scale 0.9-1.1, shift +/-8%, hflip",
                "precision": "bf16 autocast", "init": "torchvision ResNet50 IMAGENET1K_V1",
                "selection": "best PublicTest accuracy", "steps_per_epoch": steps_per_epoch}
    log.save_config(settings)
    log(f"training {args.epochs} epochs x {steps_per_epoch} steps, batch {args.batch_size}, "
        f"image {args.image_size}px")

    history, best_acc = [], -1.0
    best_path = ckpt_dir / "fer_resnet50_best.pt"
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(y_tr), generator=gen).to(device)
        loss_sum, correct, seen = 0.0, 0, 0
        for step in range(steps_per_epoch):
            idx = perm[step * args.batch_size:(step + 1) * args.batch_size]
            xb = fer_input(x_tr[idx], args.image_size, augment=True, generator=gen)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb.contiguous(memory_format=torch.channels_last))
                loss = loss_fn(logits.float(), y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += float(loss.detach()) * len(idx)
            correct += int((logits.argmax(1) == y_tr[idx]).sum())
            seen += len(idx)
        val_m, _ = evaluate(model, x_val, y_val, args.image_size)
        row = {"epoch": epoch + 1, "lr_end": sched.get_last_lr()[0], "train_loss": loss_sum / seen,
               "train_acc": correct / seen, "val_acc": val_m["wa"], "val_macro_f1": val_m["macro_f1"],
               "seconds": round(time.time() - t0, 1)}
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)
        improved = val_m["wa"] > best_acc
        if improved:
            best_acc = val_m["wa"]
            torch.save({"state_dict": model.state_dict(), "num_classes": len(FER2013_CLASSES),
                        "classes": list(FER2013_CLASSES), "epoch": epoch + 1,
                        "val_acc": best_acc, "image_size": args.image_size}, best_path)
        log(f"epoch {epoch + 1:2d}/{args.epochs} | train loss {row['train_loss']:.3f} acc {row['train_acc']:.3f} "
            f"| PublicTest acc {val_m['wa']:.4f} F1 {val_m['macro_f1']:.4f}"
            f"{'  * best, saved' if improved else ''} | {row['seconds']:.0f}s")

    ckpt = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    te_m, te_p = evaluate(model, x_te, y_te, args.image_size)
    dd_m = classification_metrics(y_te[dedup_mask], te_p[dedup_mask].argmax(1), len(FER2013_CLASSES))
    val_m, _ = evaluate(model, x_val, y_val, args.image_size)
    result = {
        "best_epoch": ckpt["epoch"],
        "classes": list(FER2013_CLASSES),
        "public_test": {k: val_m[k] for k in ("wa", "macro_f1", "n")},
        "private_test_official": {**{k: te_m[k] for k in ("wa", "ua", "macro_f1", "n")},
                                  "per_class_recall": dict(zip(FER2013_CLASSES, np.round(te_m["per_class_recall"], 4).tolist())),
                                  "confusion (rows=true, cols=pred)": te_m["confusion"]},
        "private_test_dedup": {k: dd_m[k] for k in ("wa", "ua", "macro_f1", "n")},
        "note": "wa = accuracy; private_test_dedup excludes PrivateTest images whose pixels also occur in Training",
    }
    (out_dir / "test_metrics.json").write_text(json.dumps(result, indent=2))
    log(f"RESULT best epoch {ckpt['epoch']} | PrivateTest acc {te_m['wa']:.4f} macro-F1 {te_m['macro_f1']:.4f} "
        f"| de-duplicated ({dd_m['n']} imgs) acc {dd_m['wa']:.4f} | checkpoint {best_path}")
    log.close()


if __name__ == "__main__":
    main()
