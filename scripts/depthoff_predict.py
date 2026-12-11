"""DFormer-Base with depth channel OFF (flat depth input), full-resolution RGB, official NYU test (654 frames).
Stores argmax NYU-40 predictions (0..39) per frame: used as the baseline-off reference and as the
semantic cue for sensor placement. Also reports 10-class and 40-class scores."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import dformer_eval as D  # noqa: E402

OUT_DIR = ROOT / "data/results/depthoff"


def main():
    torch.set_num_threads(6)
    model = D.load_model(torch.device("cpu"))
    ids = D.read_list("test.txt")
    preds = np.zeros((len(ids), 480, 640), np.uint8)
    t0 = time.time()
    with torch.no_grad():
        for n, k in enumerate(ids):
            bgr = D.cv2.imread(str(D.DATA / f"RGB/{k}.jpg"), D.cv2.IMREAD_COLOR)
            flat = np.full((480, 640), 128, np.uint8)
            x_rgb, x_d = D.prep(bgr, flat)
            preds[n] = model(x_rgb, x_d).argmax(1)[0].numpy().astype(np.uint8)
            if (n + 1) % 50 == 0:
                print(f"  {n + 1}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
    np.save(OUT_DIR / "pred40_test.npy", preds)
    np.save(OUT_DIR / "ids_test.npy", np.array(ids, np.int32))
    print("written", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
