#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Geneformer V2-104M を `state`（免疫細胞状態, 約16クラス）で fine-tune する。

入力: geneformer_input/tokenized/GSE243013_gf.dataset
出力: geneformer_input/runs/GSE243013_gf_state/…

患者（sampleID）単位で train/eval/test に分割する（同一患者の細胞が
train と test に跨らないようにするため）。
"""
from __future__ import annotations

import json
import os
import pickle
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GF_ROOT = os.environ.get("GENEFORMER_DIR",
                         str(Path.home() / "workspace/research/Geneformer/geneformer_hf"))
MODEL_DIR = Path(GF_ROOT) / os.environ.get("GENEFORMER_MODEL", "Geneformer-V2-104M")

TOKENIZED = Path(os.environ.get(
    "GF_TOKENIZED", str(ROOT / "geneformer_input" / "tokenized" / "GSE243013_gf.dataset")))
RUN_DIR = ROOT / "geneformer_input" / "runs" / "GSE243013_gf_state"
RUN_PREFIX = "GSE243013_gf_state"
EPOCHS = float(os.environ.get("GF_EPOCHS", "3"))
SEED = 20260912

os.environ["WANDB_DISABLED"] = "true"


def main() -> int:
    if not TOKENIZED.exists():
        raise SystemExit(f"tokenized dataset がありません: {TOKENIZED}（先に 02）")
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    import datasets
    from geneformer import Classifier

    tok = datasets.load_from_disk(str(TOKENIZED))

    # --- fine-tune 用のサブサンプリング ---
    # embedding抽出は 60k 細胞でも現実的だが、fine-tune は forward+backward で
    # 数倍かかるため、GF_NCELLS を指定すると縮小できる。
    n_cells = int(os.environ.get("GF_NCELLS", "0"))
    if n_cells and not os.environ.get("GF_TOKENIZED") and n_cells < len(tok):
        import numpy as np
        states_all = np.array(tok["state"])
        rng = np.random.default_rng(SEED)
        keep_idx = []
        uniq = sorted(set(states_all))
        per_state = max(1, n_cells // len(uniq))
        for st in uniq:
            idx = np.flatnonzero(states_all == st)
            take = min(per_state, len(idx))
            keep_idx.extend(rng.choice(idx, size=take, replace=False).tolist())
        keep_idx = sorted(keep_idx)
        sub_path = TOKENIZED.parent / f"{TOKENIZED.name}_ft{n_cells}"
        tok = tok.select(keep_idx)
        tok.save_to_disk(str(sub_path))
        print(f"[0] fine-tune 用に {len(keep_idx):,} 細胞へ縮小（{per_state:,}/状態）→ {sub_path}")
        tokenized_path = sub_path
    else:
        tokenized_path = TOKENIZED

    states = sorted({s for s in tok["state"] if s})
    print(f"[1] クラス数: {len(states)}")
    print(f"    {states}")

    # 患者単位で分割
    samples = sorted({s for s in tok["sampleID"] if s})
    random.Random(SEED).shuffle(samples)
    n = len(samples)
    n_test, n_eval = max(1, int(n * 0.15)), max(1, int(n * 0.15))
    TEST = samples[:n_test]
    EVAL = samples[n_test:n_test + n_eval]
    TRAIN = samples[n_test + n_eval:]
    print(f"[2] 患者分割: train {len(TRAIN)} / eval {len(EVAL)} / test {len(TEST)}")

    classifier = Classifier(
        classifier="cell",
        cell_state_dict={"state_key": "state", "states": states},
        filter_data=None,
        training_args={
            "num_train_epochs": EPOCHS,
            "learning_rate": 5e-5,
            "per_device_train_batch_size": int(os.environ.get("GF_TRAIN_BS", "8")),
            "per_device_eval_batch_size": int(os.environ.get("GF_EVAL_BS", "16")),
            "gradient_checkpointing": True,
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "seed": SEED,
            "save_strategy": "epoch",        # eval_strategy と揃える必要がある
            "logging_steps": 100,
            "report_to": "none",
        },
        max_ncells=None,
        freeze_layers=int(os.environ.get("GF_FREEZE", "6")),
        num_crossval_splits=1,
        forward_batch_size=int(os.environ.get("GF_FWD_BS", "32")),
        nproc=int(os.environ.get("GF_NPROC", "4")),
        model_version="V2",
    )

    prepared_train = RUN_DIR / f"{RUN_PREFIX}_labeled_train.dataset"
    prepared_test = RUN_DIR / f"{RUN_PREFIX}_labeled_test.dataset"
    id_class_file = RUN_DIR / f"{RUN_PREFIX}_id_class_dict.pkl"

    if not (prepared_train.exists() and prepared_test.exists() and id_class_file.exists()):
        print("[3] prepare_data...", flush=True)
        classifier.prepare_data(
            input_data_file=str(tokenized_path),
            output_directory=str(RUN_DIR),
            output_prefix=RUN_PREFIX,
            split_id_dict={"attr_key": "sampleID", "train": TRAIN + EVAL, "test": TEST},
        )
    else:
        print("[3] 準備済みデータセットを再利用")

    ckpts = sorted(RUN_DIR.glob(f"*geneformer_cellClassifier_{RUN_PREFIX}/ksplit1"))
    ok = [c for c in ckpts if any((c / f).exists() for f in
                                  ("pytorch_model.bin", "model.safetensors", "adapter_model.bin"))]
    if ok:
        print(f"[4] 既存チェックポイントを再利用: {ok[-1]}")
        trained = str(ok[-1])
    else:
        print(f"[4] fine-tune 開始（{EPOCHS} epochs）...", flush=True)
        classifier.validate(
            model_directory=str(MODEL_DIR),
            prepared_input_data_file=str(prepared_train),
            id_class_dict_file=str(id_class_file),
            output_directory=str(RUN_DIR),
            output_prefix=RUN_PREFIX,
            split_id_dict={"attr_key": "sampleID", "train": TRAIN, "eval": EVAL},
            n_hyperopt_trials=0,
        )
        ckpts = sorted(RUN_DIR.glob(f"*geneformer_cellClassifier_{RUN_PREFIX}/ksplit1"))
        ok = [c for c in ckpts if any((c / f).exists() for f in
                                      ("pytorch_model.bin", "model.safetensors", "adapter_model.bin"))]
        trained = str(ok[-1]) if ok else ""

    print(f"[5] 学習済みモデル: {trained}", flush=True)
    (RUN_DIR / "TRAINED_MODEL_PATH.txt").write_text(trained)
    (RUN_DIR / "split_samples.json").write_text(json.dumps(
        {"train": TRAIN, "eval": EVAL, "test": TEST, "states": states,
         "epochs": EPOCHS, "seed": SEED}, ensure_ascii=False, indent=2), encoding="utf-8")

    metrics = {}
    try:
        import numpy as np
        res = classifier.evaluate_saved_model(
            model_directory=trained,
            id_class_dict_file=str(id_class_file),
            test_data_file=str(prepared_test),
            output_directory=str(RUN_DIR),
            output_prefix=f"{RUN_PREFIX}_heldout",
        )
        print(f"[6] evaluate_saved_model -> {type(res)}")
        metrics = {"raw_result": str(res)[:2000]}
    except Exception as e:      
        print(f"[WARN] 評価に失敗: {type(e).__name__}: {e}", flush=True)
        for p in RUN_DIR.glob("*metrics*.pkl"):
            try:
                metrics = pickle.load(open(p, "rb"))
                metrics = {k: (v if not hasattr(v, "tolist") else v.tolist())
                           for k, v in metrics.items() if k != "conf_matrix"}
            except Exception:
                pass

    (RUN_DIR / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[7] 完了: {RUN_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())