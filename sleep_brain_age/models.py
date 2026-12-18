"""
PyTorch neural network architectures for SleepBrainAgeTransformer:
  - PrimarySleepBrainAgeTransformer (498,050 trainable params; leading 1,200-epoch protocol)
  - ConfigurableSleepBrainAgeTransformer (supports V1 Spectra-Only [496,770 params],
    V2 Bi-Modal [497,538 params], and V3..V7 controlled ablations with boundary Conv1D masking)
"""

import math
from dataclasses import dataclass
from typing import Dict, Tuple, Union

import torch
import torch.nn as nn

MAX_EPOCHS_NIGHT = 1200  # Up to 10.0 hours of consecutive 30-second epochs


@dataclass(frozen=True)
class ModelVariant:
    key: str
    display_name: str
    protocol: str = "ablation_midpoint"  # "primary_leading" or "ablation_midpoint"
    use_stage: bool = False
    use_events: bool = False
    use_conv: bool = True
    use_pos_enc: bool = True
    num_layers: int = 3
    pooling: str = "salience"  # "salience" or "mean"


class PrimarySleepBrainAgeTransformer(nn.Module):
    """Primary locked tri-modal SleepBrainAgeTransformer (498,050 trainable parameters)."""

    def __init__(
        self,
        base_age: float = 61.433435,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.register_buffer("base_age", torch.tensor(float(base_age), dtype=torch.float32))
        self.spec_proj = nn.Sequential(
            nn.Linear(64, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.stage_emb = nn.Embedding(6, d_model)
        self.ev_proj = nn.Linear(3, d_model)
        self.conv_stem = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        pe = torch.zeros(MAX_EPOCHS_NIGHT, d_model)
        pos = torch.arange(0, MAX_EPOCHS_NIGHT, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pos_enc", pe.unsqueeze(0))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.attn_gate = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward_with_weights(
        self,
        spec: torch.Tensor,
        stage: torch.Tensor,
        events: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.spec_proj(spec) + self.stage_emb(stage) + self.ev_proj(events)
        h = h + self.conv_stem(h.transpose(1, 2)).transpose(1, 2) + self.pos_enc[:, : h.size(1), :]
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        scores = self.attn_gate(h).squeeze(-1).float().masked_fill(pad_mask, -1e9)
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.sum(h.float() * weights.unsqueeze(-1), dim=1).to(h.dtype)
        return self.base_age + self.head(pooled).squeeze(-1), weights

    def forward(
        self,
        spec: torch.Tensor,
        stage: torch.Tensor,
        events: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        pred_age, _ = self.forward_with_weights(spec, stage, events, pad_mask)
        return pred_age


class ConfigurableSleepBrainAgeTransformer(nn.Module):
    """Unified configurable SleepBrainAgeTransformer supporting V1..V7 with boundary Conv1D zero-masking."""

    def __init__(
        self,
        variant: ModelVariant,
        base_age: float = 61.433435,
        d_model: int = 128,
        nhead: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.variant = variant
        self.register_buffer("base_age", torch.tensor(float(base_age), dtype=torch.float32))
        self.spec_proj = nn.Sequential(
            nn.Linear(64, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.stage_emb = nn.Embedding(6, d_model) if variant.use_stage else None
        self.ev_proj = nn.Linear(3, d_model) if variant.use_events else None

        if variant.use_conv:
            self.conv_stem = nn.Sequential(
                nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        else:
            self.conv_stem = None

        if variant.use_pos_enc:
            pe = torch.zeros(MAX_EPOCHS_NIGHT, d_model)
            pos = torch.arange(0, MAX_EPOCHS_NIGHT, dtype=torch.float32).unsqueeze(1)
            div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)
            self.register_buffer("pos_enc", pe.unsqueeze(0))
        else:
            self.pos_enc = None

        if variant.num_layers > 0:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=variant.num_layers, enable_nested_tensor=False)
        else:
            self.encoder = None

        self.attn_gate = nn.Linear(d_model, 1) if variant.pooling == "salience" else None
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward_with_weights(
        self,
        spec: torch.Tensor,
        stage: torch.Tensor,
        events: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.spec_proj(spec)
        if self.stage_emb is not None:
            h = h + self.stage_emb(stage)
        if self.ev_proj is not None:
            h = h + self.ev_proj(events)

        if self.conv_stem is not None:
            valid_f = (~pad_mask).unsqueeze(-1).to(h.dtype)
            h_masked = h * valid_f
            h = h + self.conv_stem(h_masked.transpose(1, 2)).transpose(1, 2) * valid_f

        if self.pos_enc is not None:
            h = h + self.pos_enc[:, : h.size(1), :]

        if self.encoder is not None:
            h = self.encoder(h, src_key_padding_mask=pad_mask)

        if self.attn_gate is not None:
            scores = self.attn_gate(h).squeeze(-1).float().masked_fill(pad_mask, -1e9)
            weights = torch.softmax(scores, dim=-1)
        else:
            valid_f32 = (~pad_mask).float()
            denom = torch.clamp(valid_f32.sum(dim=-1, keepdim=True), min=1.0)
            weights = valid_f32 / denom

        pooled = torch.sum(h.float() * weights.unsqueeze(-1), dim=1).to(h.dtype)
        pred_age = self.base_age + self.head(pooled).squeeze(-1)
        return pred_age, weights

    def forward(
        self,
        spec: torch.Tensor,
        stage: torch.Tensor,
        events: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        pred_age, _ = self.forward_with_weights(spec, stage, events, pad_mask)
        return pred_age


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model_from_spec(
    spec_dict: Dict[str, object], base_age: float = 61.433435
) -> Tuple[Union[PrimarySleepBrainAgeTransformer, ConfigurableSleepBrainAgeTransformer], ModelVariant]:
    """Instantiate the exact PyTorch module corresponding to a saved checkpoint variant_spec."""
    key = str(spec_dict.get("key", "primary_locked_trimodal"))
    protocol = str(spec_dict.get("protocol", "primary_leading" if key == "primary_locked_trimodal" else "ablation_midpoint"))
    variant = ModelVariant(
        key=key,
        display_name=str(spec_dict.get("display_name", key)),
        protocol=protocol,
        use_stage=bool(spec_dict.get("use_stage", True)),
        use_events=bool(spec_dict.get("use_events", True)),
        use_conv=bool(spec_dict.get("use_conv", True)),
        use_pos_enc=bool(spec_dict.get("use_pos_enc", True)),
        num_layers=int(spec_dict.get("num_layers", 3)),
        pooling=str(spec_dict.get("pooling", "salience")),
    )
    if protocol == "primary_leading" and key == "primary_locked_trimodal":
        return PrimarySleepBrainAgeTransformer(base_age=base_age), variant
    return ConfigurableSleepBrainAgeTransformer(variant=variant, base_age=base_age), variant
