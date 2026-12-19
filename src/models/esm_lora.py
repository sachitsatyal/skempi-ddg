"""LoRA fine-tune of ESM-2 with a ddG regression head.

Siamese: the same backbone encodes the wild-type and mutant sequences, and the
head reads the pooled difference. Only LoRA adapters and the head train, so
ESM-2 650M fits in ~18GB at batch size 4 with bf16. If your card has less,
switch `esm_checkpoint` to esm2_t30_150M_UR50D in config/base.yaml.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ESMLoRARegressor(nn.Module):
    def __init__(
        self,
        checkpoint: str = "facebook/esm2_t33_650M_UR50D",
        *,
        r: int = 16,
        alpha: int = 32,
        lora_dropout: float = 0.05,
        target_modules: tuple[str, ...] = ("query", "key", "value"),
        head_hidden: int = 512,
        dropout: float = 0.2,
    ):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModel

        backbone = AutoModel.from_pretrained(checkpoint)
        cfg = LoraConfig(
            r=r,
            lora_alpha=alpha,
            lora_dropout=lora_dropout,
            target_modules=list(target_modules),
            bias="none",
            task_type="FEATURE_EXTRACTION",
        )
        self.backbone = get_peft_model(backbone, cfg)
        dim = backbone.config.hidden_size
        self.head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, 1),
        )

    def _pool(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state
        m = attention_mask.unsqueeze(-1).float()
        return (h * m).sum(1) / m.sum(1).clamp(min=1)

    def forward(self, batch) -> torch.Tensor:
        wt = self._pool(batch["wt_input_ids"], batch["wt_attention_mask"])
        mut = self._pool(batch["mut_input_ids"], batch["mut_attention_mask"])
        return self.head(mut - wt).squeeze(-1)

    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
