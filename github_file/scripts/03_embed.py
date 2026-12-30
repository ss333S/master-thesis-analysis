#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""凍結した Geneformer V2-104M で細胞埋め込み（768-d）を抽出する。

入力: geneformer_input/tokenized/GSE243013_gf.dataset
出力: geneformer_input/embeddings/pretrained_cell_embeddings.csv
"""
from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GF_ROOT = os.environ.get("GENEFORMER_DIR",
                         str(Path.home() / "workspace/research/Geneformer/geneformer_hf"))
MODEL_DIR = Path(GF_ROOT) / os.environ.get("GENEFORMER_MODEL", "Geneformer-V2-104M")

TOKENIZED = ROOT / "geneformer_input" / "tokenized" / "GSE243013_gf.dataset"
EMB_DIR = ROOT / "geneformer_input" / "embeddings"
CARRY = ["sampleID", "major_cell_type", "sub_cell_type", "state",
         "pathological_response", "cancer_type"]

os.environ["WANDB_DISABLED"] = "true"


def main() -> int:
    if not TOKENIZED.exists():
        raise SystemExit(f"tokenized dataset がありません: {TOKENIZED}（先に 02）")
    EMB_DIR.mkdir(parents=True, exist_ok=True)

    from geneformer import EmbExtractor
    from geneformer.device import get_device

    print(f"[1] device: {get_device()}", flush=True)
    print(f"[2] model : {MODEL_DIR}", flush=True)
    ex = EmbExtractor(
        model_type="Pretrained",
        num_classes=0,
        emb_mode="cell",
        max_ncells=None,
        emb_layer=-1,
        emb_label=CARRY,
        labels_to_plot=None,
        forward_batch_size=int(os.environ.get("GF_FWD_BS", "32")),
        nproc=int(os.environ.get("GF_NPROC", "4")),
        model_version="V2",
    )
    emb = ex.extract_embs(
        model_directory=str(MODEL_DIR),
        input_data_file=str(TOKENIZED),
        output_directory=str(EMB_DIR),
        output_prefix="pretrained_cell_embeddings",
    )
    print(f"[3] 埋め込み: {emb.shape}", flush=True)
    out = EMB_DIR / "pretrained_cell_embeddings.csv"
    print(f"[4] 出力: {out}  {out.stat().st_size/2**20:.1f} MiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())