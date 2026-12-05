"""Encode IEMOCAP face crops with the FER2013-fine-tuned ResNet-50.

Each crop is converted to the FER2013 format (grayscale 48x48, then resized like in
training) and passed through the encoder, giving a 2048-d embedding and 7 FER expression
probabilities per frame.

Outputs (git-ignored, derived from licensed data):
  data/processed/features/iemocap_face_resnet50_frames.h5   per-frame embeddings (fp16),
      fer_probs, quality cues, utt_offsets, utterance_ids  -> used later by fusion models
  data/processed/features/iemocap_face_resnet50_pooled.npz  features (N, 1, 4096):
      mean + std of embeddings over frames where a face was found (zeros if none)
  data/processed/features/iemocap_face_ferprobs_pooled.npz  features (N, 1, 14):
      mean + std of the 7 FER expression probabilities (low identity content)
Run records: results/face_embedding/ (run_log.txt, config.json, embedding_summary.json)

Usage:
  python scripts/embed_faces.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.fer2013 import FER2013_CLASSES  # noqa: E402
from src.data.iemocap import CLASSES_4  # noqa: E402
from src.features.face import fer_input, to_fer_gray48  # noqa: E402
from src.models.face import EMBED_DIM, forward_with_embedding, load_fer_checkpoint  # noqa: E402
from src.utils.config import load_paths  # noqa: E402
from src.utils.run_log import RunLog  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=None, help="default: results/face_encoder/checkpoints/fer_resnet50_best.pt")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    paths = load_paths()
    feat_dir = paths["processed_dir"] / "features"
    ckpt_path = Path(args.checkpoint) if args.checkpoint else \
        paths["results_dir"] / "face_encoder" / "checkpoints" / "fer_resnet50_best.pt"
    crops_path = feat_dir / "iemocap_face_crops.h5"
    out_dir = paths["results_dir"] / "face_embedding"
    log = RunLog(out_dir, "IEMOCAP face embeddings from the FER2013-fine-tuned ResNet-50")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_meta = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    size = int(ckpt_meta.get("image_size", 224))
    model = load_fer_checkpoint(ckpt_path, device)
    log.save_config({"checkpoint": str(ckpt_path), "checkpoint_epoch": ckpt_meta["epoch"],
                     "checkpoint_public_test_acc": ckpt_meta["val_acc"], "image_size": size,
                     "input_format": "RGB crop -> grayscale 48x48 (FER2013 format) -> resize -> 3ch ImageNet norm",
                     "pooling": "mean + std over frames with a detected face; zeros if none"})

    with h5py.File(crops_path, "r") as f:
        crops, quality = f["crops"], f["quality"][()]
        offsets = f["utt_offsets"][()]
        utt_ids = np.array([u.decode() for u in f["utterance_ids"][()]])
        n_frames = crops.shape[0]
        emb = np.zeros((n_frames, EMBED_DIM), dtype=np.float16)
        probs = np.zeros((n_frames, len(FER2013_CLASSES)), dtype=np.float16)
        log(f"{len(utt_ids)} utterances, {n_frames} frames, checkpoint epoch {ckpt_meta['epoch']}")
        with torch.no_grad():
            for i in range(0, n_frames, args.batch_size):
                x = torch.from_numpy(to_fer_gray48(crops[i:i + args.batch_size])).to(device)
                with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                    e, logits = forward_with_embedding(model, fer_input(x, size))
                emb[i:i + len(x)] = e.float().cpu().numpy()
                probs[i:i + len(x)] = torch.softmax(logits.float(), -1).cpu().numpy()
                if (i // args.batch_size) % 40 == 0:
                    log(f"  frames {i + len(x)}/{n_frames}")

    found = quality[:, 0] > 0
    emb[~found] = 0
    probs[~found] = 0
    with h5py.File(feat_dir / "iemocap_face_resnet50_frames.h5", "w") as f:
        f.create_dataset("embeddings", data=emb, chunks=(256, EMBED_DIM))
        f.create_dataset("fer_probs", data=probs)
        f.create_dataset("quality", data=quality)
        f.create_dataset("utt_offsets", data=offsets)
        f.create_dataset("utterance_ids", data=utt_ids.astype("S"))
        f.attrs["fer_classes"] = list(FER2013_CLASSES)

    pooled = np.zeros((len(utt_ids), 1, 2 * EMBED_DIM), dtype=np.float32)
    mean_probs = np.zeros((len(utt_ids), len(FER2013_CLASSES)), dtype=np.float32)
    n_face = np.zeros(len(utt_ids), dtype=np.int32)
    for u in range(len(utt_ids)):
        a, b = offsets[u], offsets[u + 1]
        e = emb[a:b][found[a:b]].astype(np.float32)
        n_face[u] = len(e)
        if len(e):
            pooled[u, 0] = np.concatenate([e.mean(0), e.std(0)])
            mean_probs[u] = probs[a:b][found[a:b]].astype(np.float32).mean(0)
    np.savez(feat_dir / "iemocap_face_resnet50_pooled.npz", features=pooled.astype(np.float16),
             utterance_ids=utt_ids, n_face_frames=n_face)
    # Low-dimensional alternative: mean + std of the 7 FER expression probabilities (14 values),
    # which carry much less identity information than the 2048-d embedding
    prob_feats = np.zeros((len(utt_ids), 1, 2 * len(FER2013_CLASSES)), dtype=np.float32)
    for u in range(len(utt_ids)):
        a_, b_ = offsets[u], offsets[u + 1]
        pr = probs[a_:b_][found[a_:b_]].astype(np.float32)
        if len(pr):
            prob_feats[u, 0] = np.concatenate([pr.mean(0), pr.std(0)])
    np.savez(feat_dir / "iemocap_face_ferprobs_pooled.npz", features=prob_feats,
             utterance_ids=utt_ids, n_face_frames=n_face)

    # Sanity check: average FER expression probabilities per IEMOCAP class (aggregate only)
    meta = pd.read_csv(paths["processed_dir"] / "iemocap_metadata_4class.csv").set_index("utterance_id")
    labels = meta.loc[utt_ids, "label_4class"].to_numpy()
    table = {c: dict(zip(FER2013_CLASSES, np.round(mean_probs[(labels == c) & (n_face > 0)].mean(0), 3).tolist()))
             for c in CLASSES_4}
    summary = {"utterances": int(len(utt_ids)), "frames": int(n_frames), "frames_with_face": int(found.sum()),
               "utterances_without_face": int((n_face == 0).sum()),
               "mean_fer_probs_by_iemocap_class": table}
    (out_dir / "embedding_summary.json").write_text(json.dumps(summary, indent=2))
    log("mean FER2013 expression probabilities per IEMOCAP class (rows) - sanity check:")
    log("          " + " ".join(f"{c[:7]:>8s}" for c in FER2013_CLASSES))
    for c in CLASSES_4:
        log(f"  {c:8s}" + " ".join(f"{table[c][k]:8.3f}" for k in FER2013_CLASSES))
    log(f"RESULT saved per-frame embeddings and pooled features ({pooled.shape}) to {feat_dir}")
    log.close()


if __name__ == "__main__":
    main()
