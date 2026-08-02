import torch
import torch.nn as nn
from pathlib import Path
from transformers import AutoModel
from peft import LoraConfig, get_peft_model, PeftModel, PeftConfig


def _resolve_esmc_weights(model_path: str) -> Path:
    """Resolve the two ESM-C weight layouts used by this repository."""
    candidates = [
        Path(model_path) / "data" / "weights" / "esmc_600m_2024_12_v0.pth",
        Path("data/weights/esmc_600m_2024_12_v0.pth"),
    ]
    for path in candidates:
        if path.is_file():
            return path
    searched = "\n  - ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"ESM-C weights not found. Searched:\n  - {searched}")


class ESM2Encoder(nn.Module):
    """Using esm2 model as encoder (Feature Extractor)"""
    def __init__(self, pretrained_model):
        super().__init__()
        self.esm2 = AutoModel.from_pretrained(pretrained_model)
        for param in self.esm2.parameters():  # Freeze the model parameters
            param.requires_grad = False

    def forward(self, input_ids, padding_mask=None):
        esm_embedding = self.esm2(input_ids=input_ids, attention_mask=padding_mask).last_hidden_state
        # cls_embedding = esm_embedding[:, 0, :]  # 全局语义信息
        return esm_embedding


class ESM2LoRATrain(nn.Module):
    """
    Using esm2 model with LoRA as encoder.
    
    Args:
        pretrained_model: Path to pretrained ESM2 model
        safetensors_dir: Path to saved LoRA adapter (for resume)
        r: LoRA rank (default: 8)
        lora_alpha: LoRA scaling factor (default: 16)
        lora_dropout: LoRA dropout rate (default: 0.1)
        target_modules: Which modules to apply LoRA to
            Options for ESM2:
            - 'query', 'key', 'value': Attention QKV projections (default)
            - 'dense': Output projection in attention
            - 'intermediate.dense': FFN first layer
            - 'output.dense': FFN second layer
            Default: ['query', 'key', 'value'] (only attention, most efficient)
    """
    def __init__(self, pretrained_model, safetensors_dir=None, r=8, lora_alpha=16, lora_dropout=0.1,
                 target_modules=None):
        super().__init__()
        # Default target modules: only attention QKV
        if target_modules is None:
            target_modules = ['query', 'key', 'value']
        
        if safetensors_dir is None:  # Train from start
            self.esm2 = AutoModel.from_pretrained(pretrained_model)
            self.lora_config = LoraConfig(
                r=r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=target_modules,
                bias="lora_only",
                use_rslora=True,
            )
            self.esm2 = get_peft_model(self.esm2, self.lora_config)
        else:  # Load from safetensors
            self.peft_config = PeftConfig.from_pretrained(safetensors_dir)
            self.base_encoder = AutoModel.from_pretrained(self.peft_config.base_model_name_or_path)
            self.esm2 = PeftModel.from_pretrained(self.base_encoder, safetensors_dir)

    def forward(self, input_ids, padding_mask):
        esm_embedding = self.esm2(input_ids=input_ids, attention_mask=padding_mask).last_hidden_state
        return esm_embedding

    def save_lora(self, save_path: str):
        """Save LoRA adapter weights."""
        self.esm2.save_pretrained(save_path)


class ESM2LoRAInfer(nn.Module):
    """Pending load safetensors model with LoRA"""
    def __init__(self, safetensors_dir: str):
        super().__init__()
        self.peft_config = PeftConfig.from_pretrained(safetensors_dir)
        self.base_encoder = AutoModel.from_pretrained(self.peft_config.base_model_name_or_path)
        self.loraed_encoder = PeftModel.from_pretrained(self.base_encoder, safetensors_dir)

        # For inference, we set the model to eval mode and freeze parameters
        self.loraed_encoder.eval()
        for param in self.loraed_encoder.parameters():
            param.requires_grad = False

    def forward(self, input_ids, padding_mask):
        esm_embedding = self.loraed_encoder(input_ids=input_ids, attention_mask=padding_mask).last_hidden_state
        return esm_embedding


class ESMCEncoder(nn.Module):
    """Using ESM-C 600M model as frozen encoder (Feature Extractor).
    
    Architecture: d_model=1152, n_heads=18, n_layers=36
    Output: [Batch, SeqLen, 1152]
    
    Interface is identical to ESM2Encoder:
        forward(input_ids, padding_mask) -> [B, L, 1152]
    """
    HIDDEN_SIZE = 1152

    def __init__(self, model_path: str):
        super().__init__()
        self.esmc = self._load_model(model_path)
        for param in self.esmc.parameters():
            param.requires_grad = False

    def _load_model(self, model_path: str):
        from esm.models.esmc import ESMC
        from esm.tokenization import get_esmc_model_tokenizers

        model = ESMC(
            d_model=1152, n_heads=18, n_layers=36,
            tokenizer=get_esmc_model_tokenizers(),
            use_flash_attn=False,
        ).eval()

        weights_path = _resolve_esmc_weights(model_path)
        state_dict = torch.load(weights_path, map_location="cpu")
        model.load_state_dict(state_dict)
        return model

    def forward(self, input_ids, padding_mask=None):
        # ESM-C expects sequence_id as boolean mask (True = valid token)
        sequence_id = padding_mask.bool() if padding_mask is not None else None
        output = self.esmc(sequence_tokens=input_ids, sequence_id=sequence_id)
        return output.embeddings  # [B, L, 1152]


class ESMCLoRATrain(nn.Module):
    """ESM-C 600M model with LoRA fine-tuning.
    
    Architecture: d_model=1152, n_heads=18, n_layers=36
    Output: [Batch, SeqLen, 1152]
    
    LoRA target modules for ESM-C (fused QKV, SwiGLU FFN):
        - 'layernorm_qkv.1': Fused QKV projection (1152 -> 3456) [default]
        - 'out_proj':         Attention output projection (1152 -> 1152) [default]
        - 'ffn.1':            FFN up-projection / SwiGLU gate (1152 -> 6144)
        - 'ffn.3':            FFN down-projection (3072 -> 1152)
    """
    HIDDEN_SIZE = 1152

    def __init__(self, model_path: str, safetensors_dir=None,
                 r=8, lora_alpha=16, lora_dropout=0.1, target_modules=None):
        super().__init__()
        # Default target modules for ESM-C: fused QKV + attention output projection
        if target_modules is None:
            target_modules = ['layernorm_qkv.1', 'out_proj']

        # Load base ESM-C model with pre-trained weights
        base_model = self._load_base_model(model_path)

        if safetensors_dir is None:  # Fresh LoRA training
            lora_config = LoraConfig(
                r=r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=target_modules,
                bias="lora_only",
                use_rslora=True,
            )
            self.esmc = get_peft_model(base_model, lora_config)
        else:  # Resume from saved LoRA adapter
            self.esmc = PeftModel.from_pretrained(base_model, safetensors_dir)

    def _load_base_model(self, model_path: str):
        from esm.models.esmc import ESMC
        from esm.tokenization import get_esmc_model_tokenizers

        model = ESMC(
            d_model=1152, n_heads=18, n_layers=36,
            tokenizer=get_esmc_model_tokenizers(),
            use_flash_attn=False,
        )

        weights_path = _resolve_esmc_weights(model_path)
        state_dict = torch.load(weights_path, map_location="cpu")
        model.load_state_dict(state_dict)
        return model

    def forward(self, input_ids, padding_mask=None):
        sequence_id = padding_mask.bool() if padding_mask is not None else None
        output = self.esmc(sequence_tokens=input_ids, sequence_id=sequence_id)
        return output.embeddings  # [B, L, 1152]

    def save_lora(self, save_path: str):
        """Save LoRA adapter weights."""
        self.esmc.save_pretrained(save_path)
