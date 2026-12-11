"""Train the NYU masking model.

--in-ch 3 : RGB-only baseline (low-resolution image).
--in-ch 5 : RGB + sparse-depth channel from glimpses. Each training frame samples
            K in {1,2,4} glimpses, N in {1,3,10} shots per glimpse, and a selection
            method in {qr, random}. Validation uses K=4, N=10, qr.
"""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import masking as M  # noqa: E402

RUN = ROOT / "data/models"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-ch", type=int, required=True, choices=[3, 5])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-iters", type=int, default=0, help="debug: stop after this many iters")
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()

    RUN.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    # MPS hangs in this torch build for Mask R-CNN (first forward ~170 s, second never returns);
    # CPU runs at about 2.5 s per batch of 4.
    dev = torch.device("cpu")
    print("device", dev, "threads", args.threads)

    model = M.build_model(args.in_ch).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    train, val, basis = M.Cache("train"), M.Cache("val"), M.Basis()
    steps_per_epoch = math.ceil(train.n / args.bs)
    total = steps_per_epoch * args.epochs
    warm = 100

    def lr_at(step):
        if step < warm:
            return args.lr * (step + 1) / warm
        return 0.5 * args.lr * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    best = -1.0
    step = 0
    tag = "rgb" if args.in_ch == 3 else "depth"
    ckpt = RUN / f"maskrcnn_{tag}.pt"
    log = open(RUN / f"train_{tag}.log", "w")
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        order = rng.permutation(train.n)
        for b in range(0, train.n, args.bs):
            imgs, tgts = [], []
            for i in order[b:b + args.bs]:
                K = int(rng.choice(M.K_LIST))
                N = int(rng.choice(M.N_LIST))
                method = str(rng.choice(M.METHODS))
                flip = bool(rng.random() < 0.5)
                x = M.frame_tensor(train, i, args.in_ch, basis, K, N, method, rng)
                t = M.targets(train, i, flip)
                if flip:
                    x = x.flip(-1)
                imgs.append(x.to(dev))
                tgts.append({k: v.to(dev) for k, v in t.items()})
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            losses = model(imgs, tgts)
            loss = sum(losses.values())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step()
            step += 1
            if step % 50 == 0:
                msg = f"ep {ep} step {step}/{total} loss {loss.item():.3f} lr {lr_at(step):.4f} t {time.time() - t0:.0f}s"
                print(msg, flush=True)
                log.write(msg + "\n")
                log.flush()
            if args.max_iters and step >= args.max_iters:
                print("debug stop")
                return

        cfg = dict(K=4, N=10, method="qr") if args.in_ch == 5 else dict(K=None, N=None, method=None)
        preds = M.predict(model, val, args.in_ch, basis, dev, seed=123, **cfg)
        matches, n_gt = [], np.zeros(M.NUM_CLASSES, int)
        for i, p in zip(range(val.n), preds):
            gm, gl = M.gt_for(val, i)
            for c in gl:
                n_gt[c] += 1
            matches.append(M.match_frame(p, gm, gl))
        mAP, _ = M.ap50(matches, n_gt)
        msg = f"epoch {ep} val mask AP50 {mAP:.4f} t {time.time() - t0:.0f}s"
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()
        if mAP > best:
            best = mAP
            torch.save(model.state_dict(), ckpt)
            print("  saved best", ckpt, flush=True)
    log.write(f"best val AP50 {best:.4f}\n")
    log.close()
    print("done best val AP50", round(best, 4))


if __name__ == "__main__":
    main()
