"""Gradio Space: predict ddG for a mutation, with a calibrated interval.

Deploy:
    huggingface-cli repo create skempi-ddg --type space --space_sdk gradio
    cp hf_space/app.py hf_space/requirements.txt <space-clone>/
    # also copy the trained checkpoints + conformal quantile json
"""
from __future__ import annotations

import json
from pathlib import Path

import gradio as gr
import numpy as np

CKPT_DIR = Path("checkpoints")
CONFORMAL = Path("checkpoints/conformal.json")

DESCRIPTION = """
# Calibrated ddG prediction for protein–protein interfaces

Predicts the change in binding free energy (ΔΔG, kcal/mol) when a residue at an
interface is mutated. **Positive ΔΔG means the mutation weakens binding.**

Every prediction comes with a 90% interval from split conformal prediction
calibrated on out-of-fold residuals — so the interval width reflects how
confident the ensemble actually is, not a fixed error bar.

Trained on SKEMPI v2 with **PDB-grouped splits**: no structure in the test set
appears in training. See the model card for what that costs in headline metrics
and why it matters.
"""


def load_ensemble():
    """Load ensemble members + conformal quantile. Returns (predict_fn, q)."""
    # TODO: load your trained members here, e.g.
    #   models = [DeltaMLP(dim); m.load_state_dict(torch.load(p)) for p in CKPT_DIR.glob("*.pt")]
    q = json.loads(CONFORMAL.read_text())["normalized_q"] if CONFORMAL.exists() else 1.0
    return None, q


MODELS, Q = load_ensemble()


def predict(pdb_id: str, chains_a: str, chains_b: str, mutation: str):
    if MODELS is None:
        return (
            "Model checkpoints not bundled in this Space yet. "
            "Copy your trained ensemble into checkpoints/ and redeploy."
        )
    # TODO: build features exactly as in src/data/dataset.py, run the ensemble,
    # take mean/std, widen by Q * (std + eps).
    mu, sigma = 0.0, 0.0
    half = Q * (sigma + 1e-2)
    return (
        f"ΔΔG = {mu:+.2f} kcal/mol\n"
        f"90% interval: [{mu - half:+.2f}, {mu + half:+.2f}]\n"
        f"ensemble σ: {sigma:.2f}"
    )


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Textbox(label="PDB ID", value="1CSE", max_lines=1),
        gr.Textbox(label="Chains, side A", value="E", max_lines=1),
        gr.Textbox(label="Chains, side B", value="I", max_lines=1),
        gr.Textbox(label="Mutation(s)", value="LI38G",
                   info="SKEMPI format: wtChainPosMut, comma-separated"),
    ],
    outputs=gr.Textbox(label="Prediction", lines=4),
    title="SKEMPI ΔΔG predictor",
    description=DESCRIPTION,
    examples=[
        ["1CSE", "E", "I", "LI38G"],
        ["1ACB", "E", "I", "LI18A"],
    ],
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
