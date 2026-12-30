#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""fine-tune / ISP 用にトークン長を制限しつつデータセットを作る。

背景:
  60,000 細胞・平均 1,540 トークン（最大 4,096）で V2-104M を fine-tune すると
  MPS で 11.5 s/step（2,167 step で約 6.9 時間）。
  1 細胞あたりのトークンを上位 N 個に切詰めて計算量を落とす。CLS/EOS は必ず保持する。

出力: geneformer_input/tokenized/GSE243013_gf_ft<CELLS>_t<MAXLEN>.dataset

"""
from __future__ import annotations

import json
import os
from pathlib import Path
import datasets
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "geneformer_input" / "tokenized" / "GSE243013_gf.dataset"
MAXLEN = int(os.environ.get("GF_MAXLEN", "1024"))
CELLS = int(os.environ.get("GF_NCELLS", "12000"))
SEED = 20260912
OUT = ROOT / "geneformer_input" / "tokenized" / f"GSE243013_gf_ft{CELLS}_t{MAXLEN}.dataset"


def truncate(ids: list[int]) -> list[int]:
    if len(ids) <= MAXLEN:
        return list(ids)
    return list(ids[: MAXLEN - 1]) + [ids[-1]]     # 先頭は CLS、末尾 EOS を維持


def main() -> int:
    if OUT.exists():
        print(f"[skip] 既に存在: {OUT}")
        return 0
    d = datasets.load_from_disk(str(SRC))
    print(f"[1] 入力: {d}  ({len(d):,} 細胞)")
    L = np.array(d["length"])
    print(f"    長さ: 中央値 {np.median(L):.0f} → 切詰め後 平均 {np.minimum(L, MAXLEN).mean():.0f}")

    states = np.array(d["state"])
    rng = np.random.default_rng(SEED)
    per_state = max(1, CELLS // len(set(states)))
    keep = []
    for st in sorted(set(states)):
        idx = np.flatnonzero(states == st)
        keep.extend(rng.choice(idx, size=min(per_state, len(idx)), replace=False).tolist())
    keep = sorted(keep)
    sub = d.select(keep)
    print(f"[2] 層化サブサンプル: {len(sub):,} 細胞（{per_state:,}/状態 × {len(set(states))} 状態）")

    sub = sub.map(lambda ex: {"input_ids": truncate(ex["input_ids"]),
                              "length": min(ex["length"], MAXLEN)},
                  num_proc=1, desc=f"truncate to {MAXLEN}")
    nl = np.array(sub["length"])
    print(f"[3] 切詰め後: 平均 {nl.mean():.0f} / 最大 {nl.max()}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    sub.save_to_disk(str(OUT))
    (OUT.parent / f"{OUT.name}.summary.json").write_text(json.dumps({
        "source": SRC.name, "n_cells": len(sub), "max_len": MAXLEN,
        "per_state": per_state, "mean_len_after": float(nl.mean()),
        "states": sorted(set(sub["state"])),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[4] 保存: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())