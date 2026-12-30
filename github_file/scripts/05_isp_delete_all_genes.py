#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run deletion ISP for every detected gene, then calculate Geneformer's
official goal_state_shift comparison against the all-gene perturbation pool.

"""
from __future__ import annotations

import json
import os
import pickle
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TOKENIZED = Path(os.environ.get(
    "GF_TOKENIZED",
    str(ROOT / "geneformer_input" / "tokenized" / "GSE243013_gf_ft12000_t1024.dataset"),
))
RUN_DIR = ROOT / "geneformer_input" / "runs" / "GSE243013_gf_state"
OUTPUT_ROOT = ROOT / "outputs" / "isp_all_genes_goal_state"
STATE_EMB_ROOT = ROOT / "outputs" / "isp_state_embs"
RUN_TAG = os.environ.get("ISP_RUN_TAG", "goal_state_allgenes_v1")

PAIRS = {
    "treg_to_teff": ("Treg_CCR8", "Teff_GZMK"),
    "texterm_to_tem": ("Tex_terminal", "Tem_IL7R"),
}
MAX_NCELLS = int(os.environ.get("ISP_MAX_CELLS", "0"))  # 0 = all eligible cells
NPROC = int(os.environ.get("GF_NPROC", "1"))
FWD_BS = int(os.environ.get("GF_FWD_BS", "64"))
os.environ["WANDB_DISABLED"] = "true"


def resolve_model() -> tuple[str, int]:
    """Return the fine-tuned model path and its number of classes."""
    marker = RUN_DIR / "TRAINED_MODEL_PATH.txt"
    if not marker.is_file():
        raise FileNotFoundError(
            f"Fine-tuned model path file not found: {marker}. "
            "This analysis requires the same CellClassifier used to define the states."
        )
    model_path = marker.read_text().strip()
    if not Path(model_path).is_dir():
        raise FileNotFoundError(f"Fine-tuned model directory not found: {model_path}")
    split_file = RUN_DIR / "split_samples.json"
    if not split_file.is_file():
        raise FileNotFoundError(f"Class/state metadata not found: {split_file}")
    n_classes = len(json.loads(split_file.read_text()).get("states", []))
    if n_classes == 0:
        raise ValueError(f"No states found in {split_file}")
    print(f"[model] fine-tuned: {model_path}; classes={n_classes}", flush=True)
    return model_path, n_classes


def get_state_embs(pair: str, start: str, goal: str, model_dir: str,
                   n_classes: int) -> dict:
    """Load or calculate the state centroids used as the ISP goal reference."""
    from geneformer import EmbExtractor

    model_tag = Path(model_dir.rstrip("/")).name
    cache_dir = STATE_EMB_ROOT / f"{pair}__{model_tag}"
    cache_path = cache_dir / "state_embs.pkl"
    if cache_path.exists():
        print(f"[state_embs] cache: {cache_path}", flush=True)
        with cache_path.open("rb") as f:
            return pickle.load(f)

    cache_dir.mkdir(parents=True, exist_ok=True)
    csm = {"state_key": "state", "start_state": start,
           "goal_state": goal, "alt_states": []}
    extractor = EmbExtractor(
        model_type="CellClassifier",
        num_classes=n_classes,
        filter_data=None,
        max_ncells=None,
        emb_layer=0,
        summary_stat="exact_mean",
        forward_batch_size=FWD_BS,
        model_version="V2",
        nproc=NPROC,
    )
    print(f"[state_embs] calculating {pair}: {start} -> {goal}", flush=True)
    embeddings = extractor.get_state_embs(
        csm, model_dir, str(TOKENIZED), str(cache_dir), f"state_embs_{pair}"
    )
    with cache_path.open("wb") as f:
        pickle.dump(embeddings, f)
    print(f"[state_embs] keys={list(embeddings)}", flush=True)
    return embeddings


def run_pair(pair: str, start: str, goal: str, model_dir: str,
             n_classes: int) -> Path:
    """Perturb all detected genes for one pair and run official stats."""
    from geneformer import InSilicoPerturber, InSilicoPerturberStats

    out_dir = OUTPUT_ROOT / pair / RUN_TAG
    if out_dir.exists():
        raise FileExistsError(
            f"Output already exists; preserving it: {out_dir}\n"
            "Choose a new ISP_RUN_TAG to start a fresh run."
        )
    out_dir.mkdir(parents=True)

    csm = {"state_key": "state", "start_state": start,
           "goal_state": goal, "alt_states": []}
    state_embs = get_state_embs(pair, start, goal, model_dir, n_classes)

    isp = InSilicoPerturber(
        perturb_type="delete",
        perturb_rank_shift=None,
        genes_to_perturb="all",
        combos=0,
        anchor_gene=None,
        model_type="CellClassifier",
        num_classes=n_classes,
        emb_mode="cls",
        cell_emb_style="mean_pool",
        filter_data=None,
        cell_states_to_model=csm,
        state_embs_dict=state_embs,
        max_ncells=MAX_NCELLS or None,
        emb_layer=0,
        forward_batch_size=FWD_BS,
        model_version="V2",
        nproc=NPROC,
    )
    isp.perturb_data(model_dir, str(TOKENIZED), str(out_dir) + "/", "isp_all_genes")

    stats = InSilicoPerturberStats(
        mode="goal_state_shift",
        genes_perturbed="all",
        combos=0,
        anchor_gene=None,
        cell_states_to_model=csm,
        model_version="V2",
    )
    stats.get_stats(
        str(out_dir), None, str(out_dir), f"goal_state_shift_{pair}_{RUN_TAG}"
    )
    print(f"[done] pair={pair}; stats written under {out_dir}", flush=True)
    return out_dir


def main() -> int:
    if not TOKENIZED.exists():
        raise SystemExit(f"Tokenized dataset not found: {TOKENIZED}")
    model_dir, n_classes = resolve_model()
    for pair, (start, goal) in PAIRS.items():
        print(f"\n[pair] {pair}: {start} -> {goal}", flush=True)
        run_pair(pair, start, goal, model_dir, n_classes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
