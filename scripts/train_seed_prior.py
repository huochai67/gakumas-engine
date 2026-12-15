"""Fit an action prior from the non-core self-play samples written by gkbench gen-data.

The output contains one 32-coefficient conditional logit per skill or drink.
Only public features are used. There are no problem, episode or trajectory keys.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

SCALE = 24
# Ordered coefficient meanings and their source fields. Rust pins this fingerprint;
# changing the vocabulary or refitting the weights does not change the contract.
FEATURES = (
    "bias",
    "turn<=30%", "turn<=60%", "turn>60%", "left=1..2", "left=0",
    "plan1", "plan2", "plan3",
    "stance0", "stance1", "stance2", "stance3+",
    "hand0..1", "hand2..3", "hand4", "hand5+",
    "plays0..1", "plays2", "plays3+",
    "unplayed", "played", "single", "repeat", "stamina>=8", "stamina<8",
    "normalCost", "reducedCost", "unbuffed", "parameterBuff",
    "base", "upgradedOrCustomized",
)
DIM = len(FEATURES)
ACTION_BASE = DIM - 2
GKDS_MAGIC = b"GKDS0001"
SOURCE = (f"{GKDS_MAGIC.decode()}:i8/{SCALE};left=g1*12,limit=g4*16,turn=g7*12,g4>=2:phase=g0:f32;"
          "plan=g8:11;stance=g47:52;"
          "hand=nh;plays=g24*4;played=g23;repeat=g58;stamina=g19*40;reducedCost=g59;"
          "parameterBuff=g38;upgradedOrCustomized=hand[20:22]")
MODEL_HEADER = "#seed-prior-v1 sha256:" + hashlib.sha256("\n".join((SOURCE, *FEATURES)).encode()).hexdigest()
PHASE_30, PHASE_60 = struct.unpack("<2f", struct.pack("<2f", .3, .6))


def read_vocab(path):
    try:
        from compression import zstd
        decompress = zstd.decompress
    except ImportError:
        import zstandard
        decompress = zstandard.ZstdDecompressor().decompress
    src = path.read_bytes()
    if src[:4] != b"GKMP":
        raise ValueError("expected a compressed .gkmp")
    raw = decompress(src[48:])
    if hashlib.sha256(raw).digest() != src[16:48]:
        raise ValueError("invalid master checksum")
    tables = json.loads(raw)["tables"]
    keys = ["ProduceCard", "ProduceDrink", "ProduceExamStatusEnchant"]
    vocab = [sorted({r["id"] for r in tables[k] if r.get("id")}) for k in keys]
    stamp = 0xcbf29ce484222325
    for names in vocab:
        for b in b"".join(name.encode() + b"\xff" for name in names) + b"\xaa":
            stamp = ((stamp ^ b) * 0x100000001b3) & ((1 << 64) - 1)
    return vocab, stamp


def context(g, hand):
    # Recover integer counts before testing phase boundaries (notably 3/10 and 6/10).
    left = round(g[1] * 12)
    if left <= 2:
        phase = 5 if left == 0 else 4
    elif g[4] >= 2:
        # GKDS caps limit at 32 and turn at 24. Compare the unclipped fraction
        # to thresholds rounded to the same f32 precision as the stored ratio.
        phase = 3 if g[0] > PHASE_60 else 2 if g[0] > PHASE_30 else 1
    else:
        turn, limit = round(g[7] * 12), round(g[4] * 16)
        phase = 3 if 10 * turn > 6 * limit else 2 if 10 * turn > 3 * limit else 1
    plan = 6 + max(range(3), key=lambda i: g[8 + i])
    stance = 9 + min(3, max(range(5), key=lambda i: g[47 + i]))
    size = 13 + (0 if hand <= 1 else 1 if hand <= 3 else 2 if hand == 4 else 3)
    plays = 17 + min(2, max(0, round(g[24] * 4) - 1))
    return [
        0, phase, plan, stance, size, plays, 20 + int(g[23] != 0),
        22 + int(g[58] > 0), 24 + int(round(g[19] * 40) < 8),
        26 + int(g[59] > 0), 28 + int(g[38] > 0),
    ]


def samples(path, vocab, stamp):
    data = path.read_bytes()
    magic, nc, nd, ne, check, n = struct.unpack_from("<8sIIIQQ", data)
    if magic != GKDS_MAGIC or check != stamp or [nc, nd, ne] != [len(v) + 1 for v in vocab]:
        raise ValueError(f"{path}: incompatible data or vocabulary")
    pos = 36
    for _ in range(n):
        g = struct.unpack_from("<64f", data, pos)
        nh, deck, grave, hold, drinks, ench, size, chosen, _, _, weight = struct.unpack_from(
            "<8B3f", data, pos + 256)
        if chosen >= size:
            raise ValueError("invalid choice")
        pos += 276
        feats = pos + 2 * nh
        pos += 114 * (nh + deck + grave + hold) + 2 * (drinks + ench)
        ids = struct.unpack_from(f"<{size}H", data, pos + size)
        if weight > 0 and size >= 2 and any(g[8:11]):
            acts = []
            for j, token in enumerate(ids):
                kind = data[pos + j]
                hand_index = data[pos + size * 3 + j]
                if kind in (0, 1) and token == 0:
                    # UNK would alias END or the last card. Don't train on a partial menu.
                    break
                if kind == 0:
                    up, custom = struct.unpack_from("<2f", data, feats + hand_index * 112 + 80)
                    acts.append((token, ACTION_BASE + int(up > 0 or custom > 0)))
                elif kind == 1:
                    acts.append((nc - 1 + token, ACTION_BASE))
                elif kind == 2:
                    acts.append((0, ACTION_BASE))
                else:
                    raise ValueError("invalid action kind")
            else:
                yield context(g, nh), acts, chosen
        pos += size * 4
    if pos != len(data):
        raise ValueError("bad sample size")


def fit(rows, n, device):
    import numpy as np
    import torch

    width = max(len(menu) for _, menu, _ in rows)
    tokens = np.zeros((len(rows), width), dtype=np.int64)
    features = np.zeros((len(rows), ACTION_BASE), dtype=np.float32)
    columns = np.zeros_like(tokens)
    target = np.zeros(len(rows), dtype=np.int64)
    legal = np.zeros((len(rows), width), dtype=bool)
    for i, (ctx, menu, chosen) in enumerate(rows):
        target[i] = chosen
        legal[i, :len(menu)] = True
        features[i, ctx] = 1.
        for j, (token, column) in enumerate(menu):
            tokens[i, j] = token
            columns[i, j] = column
    counts = np.bincount(tokens[legal], minlength=n)
    x = torch.from_numpy(features).to(device)
    token = torch.from_numpy(tokens).to(device)
    column = torch.from_numpy(columns).to(device)
    y = torch.from_numpy(target).to(device)
    mask = torch.from_numpy(legal).to(device)
    # The base rate is shared across conditions. Shrink rare interactions more
    # aggressively, as one line per opening gives noisy action labels.
    w = torch.zeros((n, DIM), device=device, requires_grad=True)
    penalty = torch.tensor([.7] + [3.] * 5 + [8.] * 26, device=device)
    optim = torch.optim.Adam([w], lr=.08)

    def logits(params):
        scores = x @ params[:, :ACTION_BASE].T
        return (scores.gather(1, token) + params[token, column]).masked_fill(~mask, -1e5)

    for it in range(180):
        optim.zero_grad()
        loss = torch.nn.functional.cross_entropy(logits(w), y, reduction="sum")
        (loss + (w.square() * penalty).sum()).backward()
        optim.step()
        if it in (95, 145):
            optim.param_groups[0]["lr"] *= .25

    with torch.no_grad():
        q = (w * SCALE).round().clamp(-127, 127)
        pred = logits(q / SCALE)
        scores = torch.nn.functional.cross_entropy(pred, y)
        accuracy = (pred.argmax(-1) == y).float().mean()
        print(f"n={len(rows)}, training CE={scores.item():.4f}, argmax={accuracy.item():.4f}")
        return counts, q.cpu().numpy().astype(np.int8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="+")
    parser.add_argument("-m", "--master", type=Path, required=True)
    parser.add_argument("-o", "--out", type=Path, required=True)
    parser.add_argument("--device")
    args = parser.parse_args()
    if args.device is None:
        import torch
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    vocab, stamp = read_vocab(args.master)
    labels = ["__END__"] + vocab[0] + vocab[1]
    rows = [row for path in args.data for row in samples(path, vocab, stamp)]
    counts, q = fit(rows, len(labels), args.device)
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        f.write(MODEL_HEADER + "\n")
        for label, count, weights in zip(labels, counts, q):
            if count >= 12:
                f.write(label + "\t" + " ".join(map(str, weights)) + "\n")


if __name__ == "__main__":
    main()
