import argparse
import csv
import json
import logging
import os
import random
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
from tqdm.auto import tqdm

from src.dataset import ProteinMultiLabelDataset
from src.networks.encoders import ESM2Encoder, ESM2LoRATrain, ESMCEncoder, ESMCLoRATrain
from src.networks.label_query import LabelQueryDecoder
from src.networks.linear_baseline import LinearBaselineDecoder
from src.predictors.loss_funcs.asymmetric_loss import AsymmetricLoss
from src.predictors.loss_funcs.combined_bce_jaccard import CombinedBCESoftJaccardLoss
from src.predictors.mixup import (
    generate_hard_union_mixup,
    generate_rare_targeted_soft_pairwise_mixup,
    generate_soft_pairwise_mixup,
)
from src.utils import learner as u_learner

# Setup Logger
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d_%H-%M-%S'
)
logger = logging.getLogger("LabelQueryTrainer")


def set_global_seed(seed: int, deterministic: bool = True) -> None:
    """Set seeds for python/numpy/torch (cpu+cuda) so a training run is reproducible.

    deterministic=True enables cudnn deterministic mode at the cost of throughput;
    set False if you need maximum speed and only care about coarse reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("PYTHONHASHSEED", str(seed))
    logger.info(
        f"Global seed set: {seed} (cudnn.deterministic={deterministic})"
    )


def _seed_worker(worker_id: int) -> None:
    """DataLoader worker init: derive a deterministic worker seed from torch initial_seed."""
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


TOXICITY_LABELS = [
    "KW-0528", "KW-1199", "KW-1213", "KW-0872", "KW-0123",
    "KW-1217", "KW-1216", "KW-1061", "KW-0260", "KW-0959", "KW-1255"
]


def _resolve_label_columns(df: pd.DataFrame, num_labels: int = 11) -> list:
    """Resolve toxicity label columns from either KW-* names or C1-C11 names."""
    if all(label in df.columns for label in TOXICITY_LABELS[:num_labels]):
        return TOXICITY_LABELS[:num_labels]
    c_labels = [f"C{i}" for i in range(1, num_labels + 1)]
    if all(label in df.columns for label in c_labels):
        return c_labels
    raise ValueError("Could not resolve label columns: expected KW-* labels or C1-C11.")


def _normalize_label_graph_prior(matrix: np.ndarray, mode: str = "max_abs") -> np.ndarray:
    """Normalize an off-diagonal label graph matrix for attention-logit bias."""
    matrix = np.nan_to_num(matrix.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(matrix, 0.0)

    if mode == "none":
        return matrix
    off_diag = ~np.eye(matrix.shape[0], dtype=bool)
    values = matrix[off_diag]
    if mode == "max_abs":
        scale = float(np.max(np.abs(values))) if values.size else 0.0
        return matrix / scale if scale > 0 else matrix
    if mode == "zscore":
        mean = float(np.mean(values)) if values.size else 0.0
        std = float(np.std(values)) if values.size else 0.0
        return (matrix - mean) / std if std > 0 else matrix
    raise ValueError(f"Unsupported label_graph_prior_norm: {mode}")


def build_label_graph_prior(
    train_data: str,
    source: str = "train_phi",
    path: str = None,
    key: str = "phi",
    norm: str = "max_abs",
    num_labels: int = 11,
) -> torch.Tensor:
    """Build or load a label graph prior matrix.

    train_phi is computed only from training labels, avoiding test leakage.
    """
    if source == "train_phi":
        df = pd.read_csv(train_data)
        label_cols = _resolve_label_columns(df, num_labels=num_labels)
        labels = df[label_cols].to_numpy(dtype=np.float32)
        matrix = np.corrcoef(labels, rowvar=False)
    elif source == "npy":
        if not path:
            raise ValueError("--label_graph_prior_path is required when source=npy")
        matrix = np.load(path)
    elif source == "npz":
        if not path:
            raise ValueError("--label_graph_prior_path is required when source=npz")
        payload = np.load(path, allow_pickle=True)
        if key not in payload:
            raise KeyError(f"Key '{key}' not found in label graph prior npz: {path}")
        matrix = payload[key]
    else:
        raise ValueError(f"Unsupported label_graph_prior_source: {source}")

    if matrix.shape != (num_labels, num_labels):
        raise ValueError(f"Label graph prior must be [{num_labels}, {num_labels}], got {matrix.shape}")

    matrix = _normalize_label_graph_prior(matrix, mode=norm)
    return torch.tensor(matrix, dtype=torch.float32)


class LabelQueryPredictor:
    def __init__(
        self,
        batch_size: int,
        accumu_steps: int,
        max_protein_len: int,
        hgf_encoder_dir: str,
        encoder_type: str = 'esm2',
        num_labels: int = 11,
        device_encoder: str = None,
        device_decoder: str = None
    ):
        """
        Initialize the Label Query Predictor.
        
        Args:
            batch_size: Batch size for training
            accumu_steps: Gradient accumulation steps
            max_protein_len: Maximum protein sequence length
            hgf_encoder_dir: Path to encoder model (ESM2 HuggingFace dir or ESM-C weights dir)
            encoder_type: 'esm2' or 'esmc'
            num_labels: Number of output labels
            device_encoder: Device for encoder (e.g., 'cuda:0', 'cuda:3')
            device_decoder: Device for decoder (e.g., 'cuda:0', 'cuda:4')
            
        Model Parallelism:
            If device_encoder != device_decoder, the model will use Model Parallelism.
            Encoder output will be automatically transferred to decoder device.
            This saves per-GPU memory but adds ~10-20% communication overhead.
        """
        self.batch_size = batch_size
        self.accumu_steps = accumu_steps
        self.max_protein_len = max_protein_len
        self.hgf_encoder_dir = hgf_encoder_dir
        self.encoder_type = encoder_type
        self.num_labels = num_labels
        
        # Device configuration
        default_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device_encoder = device_encoder if device_encoder else default_device
        self.device_decoder = device_decoder if device_decoder else default_device
        self.device = self.device_decoder  # Primary device for loss, labels, etc.
        
        # Check if using Model Parallelism
        self.use_model_parallel = (self.device_encoder != self.device_decoder)
        
        # Encoder hidden size
        if encoder_type == 'esmc':
            self.encoder_hidden_size = ESMCEncoder.HIDDEN_SIZE  # 1152
        else:
            with open(os.path.join(hgf_encoder_dir, 'config.json'), 'r') as f:
                self.encoder_hidden_size = json.load(f)['hidden_size']
        
        if self.use_model_parallel:
            logger.info(f"Model Parallelism ENABLED: Encoder on {self.device_encoder}, Decoder on {self.device_decoder}")
        else:
            logger.info(f"Initialized Predictor on {self.device}. Encoder: {encoder_type}, Hidden size: {self.encoder_hidden_size}")

    def init_model(self, use_lora=False, safetensors_dir=None, 
                   n_heads=4, d_ff=1280, num_layers=3, dropout=0.1,
                   lora_r=8, lora_alpha=16, lora_dropout=0.1,
                   lora_target_modules=None,
                   use_linear_baseline=False,
                   disable_lqa_decoder=False,
                   label_graph_prior=None,
                   label_graph_prior_init_gate=0.0):
        """
        Initialize Encoder and Decoder.
        
        Args:
            use_lora: Whether to use LoRA for encoder fine-tuning
            safetensors_dir: Path to pre-trained LoRA adapter (for resume)
            n_heads: Number of attention heads in decoder
            d_ff: FFN intermediate dimension in decoder
            num_layers: Number of decoder layers
            dropout: Dropout rate for decoder
            lora_r: LoRA rank (lower = fewer params, higher = more capacity)
            lora_alpha: LoRA scaling factor (typically 2*r or 16)
            lora_dropout: Dropout rate for LoRA layers
            lora_target_modules: Which modules to apply LoRA to
                ESM2 options: 'query', 'key', 'value', 'dense', 'intermediate.dense', 'output.dense'
                ESM-C options: 'layernorm_qkv.1', 'out_proj', 'ffn.1', 'ffn.3'
                Default (ESM2): query,key,value
                Default (ESM-C): layernorm_qkv.1
            use_linear_baseline: If True, replace Label Query Decoder with a single 
                linear layer (ablation experiment: w/o Label Query)
            disable_lqa_decoder: If True, keep label queries/self-attention but
                skip label-to-sequence cross-attention (w/o LQA Decoder)
            label_graph_prior: Optional [num_labels, num_labels] prior matrix
                injected into label self-attention as an additive bias
            label_graph_prior_init_gate: Initial value of learnable prior gate
        """
        # Store LoRA flag for later use in training loop
        self.use_lora = use_lora
        
        # 1. Encoder
        if self.encoder_type == 'esmc':
            if use_lora:
                self.encoder = ESMCLoRATrain(
                    model_path=self.hgf_encoder_dir,
                    safetensors_dir=safetensors_dir,
                    r=lora_r,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                    target_modules=lora_target_modules
                )
                target_str = ','.join(lora_target_modules) if lora_target_modules else 'layernorm_qkv.1'
                logger.info(f"ESM-C LoRA config: r={lora_r}, alpha={lora_alpha}, dropout={lora_dropout}, targets={target_str}")
            else:
                self.encoder = ESMCEncoder(self.hgf_encoder_dir)
                logger.info("Using ESM-C 600M as frozen encoder (d_model=1152)")
        elif use_lora:
            self.encoder = ESM2LoRATrain(
                pretrained_model=self.hgf_encoder_dir,
                safetensors_dir=safetensors_dir,
                r=lora_r, 
                lora_alpha=lora_alpha, 
                lora_dropout=lora_dropout,
                target_modules=lora_target_modules
            )
            target_str = ','.join(lora_target_modules) if lora_target_modules else 'query,key,value'
            logger.info(f"ESM2 LoRA config: r={lora_r}, alpha={lora_alpha}, dropout={lora_dropout}, targets={target_str}")
        else:
            self.encoder = ESM2Encoder(self.hgf_encoder_dir)
        
        # 2. Decoder
        if use_linear_baseline:
            # Ablation: replace Label Query Transformer with single linear layer
            self.decoder = LinearBaselineDecoder(
                d_model=self.encoder_hidden_size,
                num_labels=self.num_labels,
                dropout=dropout
            )
            logger.info("[Ablation] Using LinearBaselineDecoder (w/o Label Query)")
        else:
            # Default: Label Query Transformer Decoder
            self.decoder = LabelQueryDecoder(
                d_model=self.encoder_hidden_size,
                n_heads=n_heads,
                d_ff=d_ff,
                num_layers=num_layers,
                num_labels=self.num_labels,
                dropout=dropout,
                label_graph_prior=label_graph_prior,
                label_graph_prior_init_gate=label_graph_prior_init_gate,
                disable_lqa_decoder=disable_lqa_decoder,
            )
            if label_graph_prior is not None:
                logger.info(
                    f"Using LabelQueryDecoder with label graph prior "
                    f"(init_gate={label_graph_prior_init_gate})"
                )
            else:
                logger.info("Using LabelQueryDecoder")
            if disable_lqa_decoder:
                logger.info("[Ablation] LQA Decoder disabled: skipping label-to-sequence cross-attention")
        
        # Move to device(s)
        self.encoder.to(self.device_encoder)
        self.decoder.to(self.device_decoder)
        
        if self.use_model_parallel:
            logger.info(f"Model Parallelism: Encoder -> {self.device_encoder}, Decoder -> {self.device_decoder}")
        else:
            # DataParallel only when:
            # 1. Multiple GPUs available
            # 2. Using default "cuda" device (not specific GPU like "cuda:3")
            # 3. Not using Model Parallelism
            is_default_device = (self.device_encoder == "cuda" or self.device_encoder.startswith("cuda:0"))
            if torch.cuda.device_count() > 1 and is_default_device:
                logger.info(f"Using DataParallel with {torch.cuda.device_count()} GPUs")
                self.encoder = nn.DataParallel(self.encoder)
                self.decoder = nn.DataParallel(self.decoder)
            else:
                logger.info(f"Single GPU mode: Encoder and Decoder on {self.device_encoder}")

    def init_optimizer(
        self,
        lr_decoder=1e-4,
        lr_encoder=1e-5,
        weight_decay=0.01,
        use_lora=False,
        bce_lambda=0.5,
        use_pos_weight=True,
        label_smoothing=0.0,
        loss_type="bce_softjaccard",
        asl_gamma_neg=4.0,
        asl_gamma_pos=0.0,
        asl_clip=0.05,
        asl_eps=1e-8,
    ):
        """
        Initialize Optimizer and Loss Function.
        
        Args:
            lr_decoder: Learning rate for decoder (from scratch, recommended: 1e-4 ~ 5e-4)
            lr_encoder: Learning rate for encoder LoRA (fine-tuning, recommended: 1e-5 ~ 5e-5)
            weight_decay: Weight decay for AdamW
            use_lora: Whether LoRA is enabled
            bce_lambda: Weight for BCE in combined loss
            use_pos_weight: Whether to apply class-imbalance pos_weight in BCE term
            label_smoothing: Label smoothing factor (0=disabled). Softens BCE targets from {0,1} to {α/2, 1-α/2}. Reduces overconfidence.
            loss_type: Loss function type: bce_softjaccard or asl
            asl_gamma_neg: ASL focusing parameter for negative labels
            asl_gamma_pos: ASL focusing parameter for positive labels
            asl_clip: ASL probability clip for negative labels
            asl_eps: Numerical epsilon for ASL log terms
        
        Recommended learning rates:
            - Decoder (from scratch): 1e-4 to 5e-4 (higher, needs more updates)
            - Encoder LoRA (fine-tuning): 1e-5 to 5e-5 (lower, pre-trained weights)
            - Typical ratio: decoder_lr / encoder_lr = 10x
        """
        params = []
        
        if use_lora:
            # Encoder params (only LoRA params are trainable)
            encoder_params = [p for p in self.encoder.parameters() if p.requires_grad]
            params.append({'params': encoder_params, 'lr': lr_encoder})
            logger.info(f"Encoder (LoRA) trainable params: {len(encoder_params)}, lr={lr_encoder}")
        
        # Decoder params
        decoder_params = [p for p in self.decoder.parameters() if p.requires_grad]
        params.append({'params': decoder_params, 'lr': lr_decoder})
        logger.info(f"Decoder trainable params: {len(decoder_params)}, lr={lr_decoder}")
        
        self.optimizer = torch.optim.AdamW(params, lr=lr_decoder, weight_decay=weight_decay)
        
        loss_type = loss_type.lower()

        # Loss Function
        # Fixed pos_weight strategy from previous model (optional for ablation).
        # ASL intentionally does not use pos_weight; it handles imbalance by
        # down-weighting easy negatives.
        pos_weight = None
        if use_pos_weight and loss_type != "asl":
            pos_weight = torch.tensor(
                [0.29, 5.72, 6.45, 7.50, 25.11, 12.23, 25.64, 54.54, 56.99, 73.40, 69.41],
                device=self.device
            )
            logger.info("BCE pos_weight enabled.")
        elif loss_type == "asl" and use_pos_weight:
            logger.info("ASL selected: ignoring BCE pos_weight.")
        else:
            logger.info("BCE pos_weight disabled.")

        if loss_type in ("bce_softjaccard", "combined"):
            self.criterion = CombinedBCESoftJaccardLoss(
                bce_lambda=bce_lambda,
                pos_weight=pos_weight,
                label_smoothing=label_smoothing,
            ).to(self.device)
            logger.info(
                f"Loss: CombinedBCESoftJaccardLoss("
                f"bce_lambda={bce_lambda}, label_smoothing={label_smoothing})"
            )
        elif loss_type in ("asl", "asymmetric"):
            self.criterion = AsymmetricLoss(
                gamma_neg=asl_gamma_neg,
                gamma_pos=asl_gamma_pos,
                clip=asl_clip,
                eps=asl_eps,
                label_smoothing=label_smoothing,
            ).to(self.device)
            logger.info(
                f"Loss: AsymmetricLoss(gamma_neg={asl_gamma_neg}, "
                f"gamma_pos={asl_gamma_pos}, clip={asl_clip}, eps={asl_eps}, "
                f"label_smoothing={label_smoothing})"
            )
        else:
            raise ValueError(f"Unsupported loss_type: {loss_type}")

    def prepare_dataloader(self, train_file, val_file, use_weighted_sampler=True, seed: int = None):
        """Prepare DataLoaders with WeightedSampler for class imbalance.

        If seed is provided, sampler/shuffle RNG is bound to a seeded torch.Generator
        so that the order of samples within an epoch is reproducible.
        """
        # Resolve tokenizer based on encoder type
        tokenizer = None
        hgf_model_path = self.hgf_encoder_dir
        if self.encoder_type == 'esmc':
            from esm.tokenization import get_esmc_model_tokenizers
            tokenizer = get_esmc_model_tokenizers()
            hgf_model_path = None  # ESM-C tokenizer is passed directly, not loaded from path
            logger.info("Using ESM-C tokenizer for dataset tokenization")
        
        # Train Dataset
        self.train_dataset = ProteinMultiLabelDataset(
            csv_file=train_file,
            max_protein_len=self.max_protein_len,
            hgf_pretrained_model=hgf_model_path,
            tokenizer=tokenizer
        )
        
        # Validation Dataset
        self.val_dataset = ProteinMultiLabelDataset(
            csv_file=val_file,
            max_protein_len=self.max_protein_len,
            hgf_pretrained_model=hgf_model_path,
            tokenizer=tokenizer
        )

        # Build a deterministic RNG for samplers/shuffle when seed is provided.
        sampler_generator = None
        loader_generator = None
        if seed is not None:
            sampler_generator = torch.Generator()
            sampler_generator.manual_seed(seed)
            loader_generator = torch.Generator()
            loader_generator.manual_seed(seed)

        # Weighted Sampler logic
        sampler = None
        if use_weighted_sampler:
            # Calculate simple sample weights based on label occurrence
            labels = []
            for i in range(len(self.train_dataset)):
                labels.append(self.train_dataset[i]['labels'].numpy())
            labels = np.array(labels) # [N, 11]
            
            # Simple strategy: sum of label rarity
            label_counts = labels.sum(axis=0) + 1e-6
            label_weights = 1.0 / label_counts
            sample_weights = (labels * label_weights).sum(axis=1) # Sum of weights of present labels
            sample_weights = np.maximum(sample_weights, 1e-6) # Avoid zero
            
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(self.train_dataset),
                replacement=True,
                generator=sampler_generator
            )
            logger.info("Weighted Sampler prepared.")
        else:
            logger.info("Weighted Sampler disabled. Using shuffle=True for train loader.")

        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            sampler=sampler,
            shuffle=(sampler is None),
            drop_last=False,
            timeout=0,
            num_workers=0, # Avoid multiprocessing issues
            pin_memory=True,
            generator=loader_generator,
            worker_init_fn=_seed_worker if seed is not None else None,
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True
        )
        logger.info(f"DataLoaders ready. Train: {len(self.train_loader)}, Val: {len(self.val_loader)}")

    def train(self, epochs, result_file, ckpt_dir, use_mixup=True, mixup_k=2, mixup_ratio=0.5,
              mixup_strategy="union", mixup_alpha=0.2, mixup_loss_weight=1.0,
              mixup_warmup_epochs=0,
              mixup_curriculum_start=0, mixup_curriculum_end=999,
              mixup_rare_target=False, mixup_rare_label_indices=None,
              mixup_masked_loss=False, mixup_loss_label_indices=None,
              mixup_bce_only=False,
              resume_from=None, log_steps=10, early_stop_patience=0, early_stop_min_delta=0.0):
        """
        Main Training Loop.

        Args:
            epochs: Total number of epochs to train
            result_file: Path to save training results JSON
            ckpt_dir: Directory to save checkpoints
            use_mixup: Whether to use mixup augmentation
            mixup_k: Number of samples to mix
            mixup_ratio: Ratio of mixed samples per batch
            mixup_strategy: 'union', 'soft_pairwise', or 'soft_pairwise_rare'
            mixup_alpha: Beta distribution alpha for soft_pairwise Mixup
            mixup_loss_weight: Target weight applied to mixed-sample loss
            mixup_warmup_epochs: Gradually ramp mixup_loss_weight from 0 to target
                over this many epochs (0 = full weight from start). Replaces binary
                curriculum gating with a smooth transition.
            mixup_curriculum_start: [Legacy] epoch to enable mixup (0=always on).
                Only used when mixup_warmup_epochs=0.
            mixup_curriculum_end: [Legacy] epoch to disable mixup.
            mixup_rare_target: Only mix rare-label-positive samples
            mixup_rare_label_indices: List of 0-based rare label indices
            mixup_masked_loss: If True, compute mixed-sample loss only on selected labels
            mixup_loss_label_indices: List of 0-based labels used for masked mixed loss
            mixup_bce_only: Use BCE only for mixed soft-label samples while retaining
                the configured loss for original binary-label samples
            resume_from: Path to checkpoint file for resuming training (optional)
            log_steps: Interval for step-level logging (default: 10)
        """
        os.makedirs(os.path.dirname(result_file) if os.path.dirname(result_file) else ".", exist_ok=True)
        os.makedirs(ckpt_dir, exist_ok=True)
        
        # Step-level log file (CSV format)
        step_log_file = os.path.join(ckpt_dir, "step_logs.csv")
        
        # Scheduler
        num_steps = len(self.train_loader) * epochs
        scheduler = get_cosine_schedule_with_warmup(
            self.optimizer, 
            num_warmup_steps=int(0.15 * num_steps), 
            num_training_steps=num_steps
        )
        
        # Resume from checkpoint if provided
        start_epoch = 0
        best_val_score = 0.0
        patience_counter = 0
        results_history = []
        global_step = 0
        
        if resume_from:
            start_epoch, best_val_score = self.load_checkpoint(resume_from, scheduler)
            global_step = start_epoch * len(self.train_loader)
            # Load previous results if exist
            if os.path.exists(result_file):
                with open(result_file, 'r') as f:
                    results_history = json.load(f)
                logger.info(f"Loaded {len(results_history)} previous epochs from results file")
        
        # Initialize step log file (append mode if resuming, write mode if starting fresh)
        step_log_mode = 'a' if resume_from and os.path.exists(step_log_file) else 'w'
        step_log_handle = open(step_log_file, step_log_mode, newline='')
        step_log_writer = csv.writer(step_log_handle)
        if step_log_mode == 'w':
            step_log_writer.writerow(['global_step', 'epoch', 'step', 'train_loss', 'learning_rate'])
        
        logger.info(f">>> Start Training (epochs {start_epoch + 1} to {epochs})")
        logger.info(f">>> Step-level logs will be saved to: {step_log_file}")
        if mixup_rare_target:
            log_rare = (f"rare_target=True, rare_indices={mixup_rare_label_indices}")
        else:
            log_rare = "rare_target=False"
        logger.info(
            f">>> Mixup config: use_mixup={use_mixup}, strategy={mixup_strategy}, "
            f"k={mixup_k}, ratio={mixup_ratio}, alpha={mixup_alpha}, loss_weight={mixup_loss_weight}, "
            f"warmup_epochs={mixup_warmup_epochs}, "
            f"curriculum=[{mixup_curriculum_start},{mixup_curriculum_end}], {log_rare}, "
            f"masked_loss={mixup_masked_loss}, loss_label_indices={mixup_loss_label_indices}, "
            f"bce_only={mixup_bce_only}"
        )
        
        try:
            for epoch in range(start_epoch, epochs):
                start_time = time.time()
                # Only set encoder to train mode if using LoRA (otherwise keep it frozen in eval mode)
                if self.use_lora:
                    self.encoder.train()
                else:
                    self.encoder.eval()
                self.decoder.train()
                
                epoch_loss = 0.0
                steps = 0
                
                progress = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{epochs}")
                
                for i, batch in enumerate(progress):
                    # Input tensors go to encoder device
                    input_ids = batch['protein_input_ids'].to(self.device_encoder)
                    mask = batch['protein_padding_mask'].to(self.device_encoder)
                    labels = batch['labels'].to(self.device_decoder)  # Labels stay on decoder device
                    
                    # 1. Forward Encoder (on device_encoder)
                    enc_out = self.encoder(input_ids, mask)
                    
                    # Transfer to decoder device if using Model Parallelism
                    if self.use_model_parallel:
                        enc_out = enc_out.to(self.device_decoder)
                        mask = mask.to(self.device_decoder)
                    
                    # 2. Mixup Augmentation (on decoder device)
                    original_batch_size = enc_out.size(0)
                    mix_feat, mix_lbl, mix_mask = None, None, None

                    # Gradual warmup: linearly ramp mixup weight from 0 → target.
                    # Binary curriculum (curriculum_start/end) is still available as
                    # a fallback when warmup_epochs=0.
                    if mixup_warmup_epochs > 0:
                        # Smooth ramp: weight grows from 0 to mixup_loss_weight
                        warmup_frac = min(1.0, (epoch + 1) / mixup_warmup_epochs)
                        current_mixup_weight = mixup_loss_weight * warmup_frac
                    elif use_mixup and mixup_curriculum_start > 0:
                        # Binary curriculum fallback
                        current_mixup_weight = mixup_loss_weight if (
                            epoch >= mixup_curriculum_start
                            and epoch < mixup_curriculum_end
                        ) else 0.0
                    else:
                        current_mixup_weight = mixup_loss_weight if use_mixup else 0.0

                    if current_mixup_weight > 0:
                        num_mix = int(enc_out.size(0) * mixup_ratio)
                        if num_mix > 0:
                            if mixup_strategy == "union":
                                mix_feat, mix_lbl, mix_mask = generate_hard_union_mixup(
                                    encoded_outputs=enc_out,
                                    labels=labels,
                                    masks=mask,
                                    samples_per_mix=mixup_k,
                                    num_mixed_samples=num_mix,
                                )
                            elif mixup_strategy == "soft_pairwise":
                                mix_feat, mix_lbl, mix_mask = generate_soft_pairwise_mixup(
                                    encoded_outputs=enc_out,
                                    labels=labels,
                                    masks=mask,
                                    num_mixed_samples=num_mix,
                                    mixup_alpha=mixup_alpha,
                                )
                            elif mixup_strategy == "soft_pairwise_rare":
                                mix_feat, mix_lbl, mix_mask = generate_rare_targeted_soft_pairwise_mixup(
                                    encoded_outputs=enc_out,
                                    labels=labels,
                                    masks=mask,
                                    num_mixed_samples=num_mix,
                                    mixup_alpha=mixup_alpha,
                                    rare_label_indices=mixup_rare_label_indices,
                                )
                            else:
                                raise ValueError(f"Unsupported mixup_strategy: {mixup_strategy}")

                            if mix_feat is not None:
                                enc_out = torch.cat([enc_out, mix_feat], dim=0)
                                labels = torch.cat([labels, mix_lbl], dim=0)
                                mask = torch.cat([mask, mix_mask], dim=0)
                    
                    # 3. Forward Decoder (on device_decoder)
                    logits = self.decoder(enc_out, mask)
                    
                    # 4. Loss & Backward (loss computed on decoder device)
                    # Mixed samples are less biologically grounded than real proteins, so
                    # compute their loss separately and down-weight them when requested.
                    if mix_feat is not None:
                        real_logits = logits[:original_batch_size]
                        real_labels = labels[:original_batch_size]
                        mix_logits = logits[original_batch_size:]
                        mix_labels = labels[original_batch_size:]
                        real_loss = self.criterion(real_logits, real_labels)
                        if mixup_bce_only:
                            label_indices = mixup_loss_label_indices if mixup_masked_loss else None
                            mix_loss = self.criterion.bce_only(
                                mix_logits,
                                mix_labels,
                                label_indices=label_indices,
                            )
                        elif mixup_masked_loss:
                            if not mixup_loss_label_indices:
                                raise ValueError("--mixup_masked_loss requires non-empty --mixup_loss_label_indices")
                            mix_loss = self.criterion(
                                mix_logits,
                                mix_labels,
                                label_indices=mixup_loss_label_indices,
                            )
                        else:
                            mix_loss = self.criterion(mix_logits, mix_labels)
                        loss = real_loss + current_mixup_weight * mix_loss
                    else:
                        loss = self.criterion(logits, labels)
                    (loss / self.accumu_steps).backward()
                    
                    epoch_loss += loss.item()
                    steps += 1
                    global_step += 1
                    
                    if (i + 1) % self.accumu_steps == 0:
                        torch.nn.utils.clip_grad_norm_(self.decoder.parameters(), 1.0)
                        self.optimizer.step()
                        scheduler.step()
                        self.optimizer.zero_grad()
                    
                    # Get current learning rate
                    current_lr = scheduler.get_last_lr()[0]
                    
                    # Step-level logging
                    if global_step % log_steps == 0:
                        step_log_writer.writerow([
                            global_step,
                            epoch + 1,
                            i + 1,
                            round(loss.item(), 6),
                            round(current_lr, 8)
                        ])
                        step_log_handle.flush()  # Ensure data is written
                    
                    # Update progress bar
                    progress.set_postfix({
                        "loss": f"{loss.item():.4f}",
                        "lr": f"{current_lr:.2e}"
                    })
                
                avg_loss = epoch_loss / steps
                duration = (time.time() - start_time) / 60.0
                final_lr = scheduler.get_last_lr()[0]
                
                # --- Validation ---
                val_metrics, val_loss = self.validate()
                
                # Record results (epoch-level)
                epoch_res = {
                    "epoch": epoch + 1,
                    "train_loss": round(avg_loss, 6),
                    "val_loss": round(val_loss, 6),
                    "learning_rate": round(final_lr, 8),
                    "metrics": val_metrics,
                    "time_min": round(duration, 2)
                }
                results_history.append(epoch_res)
                
                with open(result_file, 'w') as f:
                    json.dump(results_history, f, indent=2)
                
                logger.info(
                    f"Epoch {epoch+1} done. "
                    f"loss={avg_loss:.4f}, val_loss={val_loss:.4f}, "
                    f"val_sub_acc={val_metrics['Subset Accuracy']:.4f}, lr={final_lr:.2e}"
                )
                
                # Save latest checkpoint for resume (always)
                self.save_checkpoint(ckpt_dir, epoch + 1, best_val_score, scheduler, tag="latest")
                
                # Save best model and early stopping (check against OLD best)
                subset_acc = val_metrics["Subset Accuracy"]

                # When binary curriculum mixup starts (not warmup), the model faces an
                # abrupt task shift (hard labels → soft labels). Reset the early-stopping
                # baseline so the model has a full patience window to adapt.
                if (use_mixup and mixup_warmup_epochs == 0
                        and mixup_curriculum_start > 0
                        and epoch == mixup_curriculum_start):
                    best_val_score = subset_acc
                    patience_counter = 0
                    logger.info(
                        f"Curriculum mixup ON at epoch {epoch+1}: "
                        f"early-stop baseline reset to {best_val_score:.4f}"
                    )

                prev_best = best_val_score  # snapshot before update

                is_improved = subset_acc > best_val_score
                if is_improved:
                    best_val_score = subset_acc
                    self.save_model(ckpt_dir, "best")
                    self.save_checkpoint(ckpt_dir, epoch + 1, best_val_score, scheduler, tag="best")

                if early_stop_patience > 0:
                    if subset_acc > prev_best + early_stop_min_delta:
                        patience_counter = 0
                    else:
                        patience_counter += 1
                        logger.info(
                            f"EarlyStopping: {patience_counter}/{early_stop_patience} "
                            f"epochs without improvement (best={prev_best:.4f}, current={subset_acc:.4f})"
                        )
                    if patience_counter >= early_stop_patience:
                        logger.info(
                            f"Early stopping triggered at epoch {epoch+1}. "
                            f"Best Subset Accuracy: {best_val_score:.4f}"
                        )
                        break

                if (epoch + 1) % 5 == 0:
                    self.save_model(ckpt_dir, f"epoch_{epoch+1}")
        
        finally:
            # Ensure step log file is properly closed
            step_log_handle.close()
            logger.info(f"Step logs saved to: {step_log_file}")

    def validate(self):
        self.encoder.eval()
        self.decoder.eval()
        
        val_loss_accum = 0.0
        all_preds = []
        all_trues = []
        
        with torch.no_grad():
            progress = tqdm(self.val_loader, desc="Validating", leave=False)
            for batch in progress:
                # Input tensors go to encoder device
                input_ids = batch['protein_input_ids'].to(self.device_encoder)
                mask = batch['protein_padding_mask'].to(self.device_encoder)
                labels = batch['labels'].to(self.device_decoder)
                
                # Forward Encoder (on encoder device)
                enc_out = self.encoder(input_ids, mask)
                
                # Transfer to decoder device if using Model Parallelism
                if self.use_model_parallel:
                    enc_out = enc_out.to(self.device_decoder)
                    mask = mask.to(self.device_decoder)
                
                # Forward Decoder (on decoder device)
                logits = self.decoder(enc_out, mask)
                
                loss = self.criterion(logits, labels)
                val_loss_accum += loss.item()
                
                # Sigmoid & Threshold
                preds = (torch.sigmoid(logits) > 0.5).int()
                all_preds.append(preds.cpu().numpy())
                all_trues.append(labels.cpu().numpy())
                
                # Update progress bar with current validation loss
                progress.set_postfix({"val_loss": f"{loss.item():.4f}"})
        
        all_preds = np.vstack(all_preds)
        all_trues = np.vstack(all_trues)
        
        metrics = u_learner.multilabel_metrics(all_trues, all_preds)
        return metrics, val_loss_accum / len(self.val_loader)



    def save_checkpoint(self, save_dir, epoch, best_val_score, scheduler, tag="latest"):
        """
        保存完整的训练状态，支持断点续训。
        
        保存内容：
        - decoder state_dict
        - optimizer state_dict
        - scheduler state_dict
        - epoch number
        - best validation score
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # Get underlying model if wrapped in DataParallel
        decoder_model = self.decoder.module if isinstance(self.decoder, nn.DataParallel) else self.decoder
        
        checkpoint = {
            'epoch': epoch,
            'decoder_state_dict': decoder_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'best_val_score': best_val_score,
            'use_lora': self.use_lora,
        }
        
        ckpt_path = os.path.join(save_dir, f"checkpoint_{tag}.pt")
        torch.save(checkpoint, ckpt_path)
        logger.info(f"Checkpoint saved to {ckpt_path} (epoch {epoch})")
        
        # Also save LoRA Adapter if used
        if self.use_lora:
            enc = self.encoder.module if isinstance(self.encoder, nn.DataParallel) else self.encoder
            if hasattr(enc, 'save_lora'):
                lora_path = os.path.join(save_dir, f"encoder_lora_{tag}")
                enc.save_lora(lora_path)
                logger.info(f"LoRA adapter saved to {lora_path}")
    
    def load_checkpoint(self, ckpt_path, scheduler=None):
        """
        加载训练状态，用于断点续训。
        
        Args:
            ckpt_path: checkpoint文件路径
            scheduler: 学习率调度器（可选，用于恢复scheduler状态）
        
        Returns:
            (start_epoch, best_val_score): 恢复的起始epoch和最佳验证分数
        """
        if not os.path.exists(ckpt_path):
            logger.warning(f"Checkpoint not found: {ckpt_path}")
            return 0, 0.0
        
        try:
            checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        except TypeError:
            # Fallback for older PyTorch versions where 'weights_only' is not supported
            checkpoint = torch.load(ckpt_path, map_location=self.device)
        
        # Load decoder weights
        decoder_model = self.decoder.module if isinstance(self.decoder, nn.DataParallel) else self.decoder
        decoder_model.load_state_dict(checkpoint['decoder_state_dict'])
        
        # Load optimizer state
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # Load scheduler state if available
        if scheduler and checkpoint.get('scheduler_state_dict'):
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        start_epoch = checkpoint['epoch']
        best_val_score = checkpoint.get('best_val_score', 0.0)
        
        logger.info(f"Checkpoint loaded from {ckpt_path}")
        logger.info(f"Resuming from epoch {start_epoch + 1}, best_val_score: {best_val_score:.4f}")
        
        return start_epoch, best_val_score
    
    def save_model(self, save_dir, tag):
        """仅保存模型权重（用于最终模型导出）"""
        model = self.decoder.module if isinstance(self.decoder, nn.DataParallel) else self.decoder
        torch.save(model.state_dict(), os.path.join(save_dir, f"decoder_{tag}.pt"))
        
        if self.use_lora:
            enc = self.encoder.module if isinstance(self.encoder, nn.DataParallel) else self.encoder
            if hasattr(enc, 'save_lora'):
                save_path = os.path.join(save_dir, f"encoder_lora_{tag}")
                enc.save_lora(save_path)
                logger.info(f"LoRA adapter saved to {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LabelQuery Transformer Training")
    parser.add_argument("--train_data", type=str, required=True, help="Training dataset CSV")
    parser.add_argument("--validation_data", type=str, required=True, help="Validation dataset CSV")
    parser.add_argument("--result", type=str, required=True, help="Path to save training results JSON")
    parser.add_argument("--ckpt_save_dir", type=str, required=True, help="Directory to save checkpoints")
    parser.add_argument("--epoch", type=int, default=10, help="Total epochs to train")
    parser.add_argument("--batch_size", type=int, default=4)
    # Learning rates (separate for decoder and encoder)
    parser.add_argument("--lr_decoder", type=float, default=2e-4, help="Learning rate for decoder (from scratch, recommended: 1e-4 ~ 5e-4)")
    parser.add_argument("--lr_encoder", type=float, default=2e-5, help="Learning rate for encoder LoRA (fine-tuning, recommended: 1e-5 ~ 5e-5)")
    parser.add_argument("--d_ff", type=int, default=1024, help="FFN intermediate dimension")
    parser.add_argument("--n_heads", type=int, default=4, help="Number of attention heads")
    parser.add_argument("--num_layers", type=int, default=3, help="Number of decoder layers")
    parser.add_argument("--max_protein_len", type=int, default=1280, help="Max protein sequence length (truncation)")
    parser.add_argument("--lora", action="store_true", help="Enable LoRA fine-tuning for encoder")
    parser.add_argument("--lora_r", type=int, default=8, help="LoRA rank (default: 8)")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha scaling factor (default: 16)")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA dropout rate (default: 0.1)")
    parser.add_argument("--lora_target_modules", type=str, default=None, help="Comma-separated list of target modules (e.g., 'query,key,value'). Default: ['query', 'key', 'value']")
    parser.add_argument("--lora_adapter_dir", type=str, default=None, help="Path to pre-trained LoRA adapter (for resume)")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint file for resuming training")
    parser.add_argument("--log_steps", type=int, default=10, help="Interval for step-level logging (default: 10)")
    # Label graph prior
    parser.add_argument("--use_label_graph_prior", action="store_true",
                        help="Inject a fixed label-graph prior into label self-attention")
    parser.add_argument("--label_graph_prior_source", type=str, default="train_phi",
                        choices=["train_phi", "npy", "npz"],
                        help="Where to get the label graph prior. train_phi computes phi from train labels only.")
    parser.add_argument("--label_graph_prior_path", type=str, default=None,
                        help="Path to .npy/.npz prior. For train_phi, optional output path for saving the computed prior.")
    parser.add_argument("--label_graph_prior_key", type=str, default="phi",
                        help="Matrix key when source=npz")
    parser.add_argument("--label_graph_prior_norm", type=str, default="max_abs",
                        choices=["max_abs", "zscore", "none"],
                        help="Normalize prior matrix before using it as attention bias")
    parser.add_argument("--label_graph_prior_init_gate", type=float, default=0.1,
                        help="Initial value for the learnable scalar prior gate")
    # Mixup augmentation
    parser.add_argument("--use_mixup", action="store_true", default=True, help="Enable Mixup data augmentation (default: enabled)")
    parser.add_argument("--no_mixup", action="store_true", help="Disable Mixup data augmentation")
    parser.add_argument("--mixup_k", type=int, default=2, help="Number of samples to mix in Mixup (default: 2)")
    parser.add_argument("--mixup_ratio", type=float, default=0.5, help="Ratio of batch to generate as mixed samples (default: 0.5)")
    parser.add_argument("--mixup_strategy", type=str, default="union",
                        choices=["union", "soft_pairwise", "soft_pairwise_rare"],
                        help="Mixup strategy: union (hard-label), soft_pairwise (Beta-sampled), "
                             "soft_pairwise_rare (rare-label targeted)")
    parser.add_argument("--mixup_alpha", type=float, default=0.2,
                        help="Beta(alpha, alpha) parameter for soft_pairwise Mixup")
    parser.add_argument("--mixup_loss_weight", type=float, default=1.0,
                        help="Weight for mixed-sample loss when Mixup samples are generated")
    parser.add_argument("--mixup_warmup_epochs", type=int, default=0,
                        help="Gradually ramp mixup weight from 0→target over N epochs (0=full weight from start)")
    parser.add_argument("--mixup_curriculum_start", type=int, default=0,
                        help="Epoch to start Mixup (0 = mixup always active, >0 = curriculum schedule)")
    parser.add_argument("--mixup_curriculum_end", type=int, default=999,
                        help="Epoch to stop Mixup (inclusive). Use with start for curriculum window")
    parser.add_argument("--mixup_rare_target", action="store_true", default=False,
                        help="Only mix samples involving rare-label positive samples")
    parser.add_argument("--mixup_rare_label_indices", type=str, default="6,8,9,10",
                        help="Comma-separated 0-based indices of rare labels (default: 6=KW-1216,8=KW-0260,9=KW-0959,10=KW-1255)")
    parser.add_argument("--mixup_masked_loss", action="store_true", default=False,
                        help="Compute mixed-sample loss only on selected label indices")
    parser.add_argument("--mixup_loss_label_indices", type=str, default="",
                        help="Comma-separated 0-based label indices for masked mixed-sample loss")
    parser.add_argument("--mixup_bce_only", action="store_true", default=False,
                        help="Use BCE only for mixed soft-label samples; original samples retain the configured loss")
    # Weighted sampler (sampling frequency enhancement)
    # Default behavior: follow mixup switch (enabled when mixup enabled, disabled when no_mixup)
    sampler_group = parser.add_mutually_exclusive_group()
    sampler_group.add_argument("--use_weighted_sampler", dest="weighted_sampler", action="store_true", default=None,
                               help="Enable WeightedRandomSampler for class-imbalance sampling enhancement")
    sampler_group.add_argument("--no_weighted_sampler", dest="weighted_sampler", action="store_false",
                               help="Disable WeightedRandomSampler and use normal shuffled sampling")
    # BCE pos_weight (loss-level imbalance handling)
    pos_weight_group = parser.add_mutually_exclusive_group()
    pos_weight_group.add_argument("--use_pos_weight", dest="use_pos_weight", action="store_true", default=None,
                                  help="Enable BCE pos_weight (class imbalance weighting)")
    pos_weight_group.add_argument("--no_pos_weight", dest="use_pos_weight", action="store_false",
                                  help="Disable BCE pos_weight for loss-function ablation")
    # Loss function
    parser.add_argument("--loss_type", type=str, default="bce_softjaccard",
                        choices=["bce_softjaccard", "asl"],
                        help="Loss function: bce_softjaccard (legacy) or asl (Asymmetric Loss)")
    parser.add_argument("--bce_lambda", type=float, default=0.5, help="Weight for BCE in combined loss (default: 0.5, range 0-1)")
    parser.add_argument("--label_smoothing", type=float, default=0.0, help="Label smoothing factor (0=off). Softens BCE targets to prevent overconfidence. Recommended: 0.05-0.1")
    parser.add_argument("--asl_gamma_neg", type=float, default=4.0,
                        help="ASL focusing parameter for negative labels (default: 4.0)")
    parser.add_argument("--asl_gamma_pos", type=float, default=0.0,
                        help="ASL focusing parameter for positive labels (default: 0.0)")
    parser.add_argument("--asl_clip", type=float, default=0.05,
                        help="ASL negative probability clip (default: 0.05)")
    parser.add_argument("--asl_eps", type=float, default=1e-8,
                        help="ASL numerical epsilon (default: 1e-8)")
    # Early stopping
    parser.add_argument("--early_stop_patience", type=int, default=0, help="Early stopping patience (0 = disabled)")
    parser.add_argument("--early_stop_min_delta", type=float, default=0.0, help="Min improvement to reset patience")
    # Device configuration (Model Parallelism)
    parser.add_argument("--device_encoder", type=str, default=None, help="Device for encoder (e.g., 'cuda:0', 'cuda:3'). Defaults to 'cuda'")
    parser.add_argument("--device_decoder", type=str, default=None, help="Device for decoder (e.g., 'cuda:0', 'cuda:4'). Defaults to same as encoder")
    # Ablation: replace Label Query Decoder with linear baseline
    parser.add_argument("--linear_baseline", action="store_true", help="[Ablation] Replace Label Query Decoder with single linear layer (w/o Label Query)")
    parser.add_argument("--disable_lqa_decoder", action="store_true",
                        help="[Ablation] Disable label-to-sequence cross-attention while keeping label queries/self-attention (w/o LQA Decoder)")
    # Encoder type selection
    parser.add_argument("--encoder_type", type=str, default="esm2", choices=["esm2", "esmc"],
                        help="Encoder backbone: 'esm2' (ESM2-650M, default) or 'esmc' (ESM-C 600M)")
    # Reproducibility
    parser.add_argument("--seed", type=int, default=42,
                        help="Global random seed for python/numpy/torch/cuda + DataLoader sampler/shuffle.")
    parser.add_argument("--no_deterministic", action="store_true",
                        help="Skip cudnn deterministic mode (faster but less reproducible).")

    args = parser.parse_args()

    if args.mixup_alpha <= 0:
        raise ValueError("--mixup_alpha must be > 0")
    if args.mixup_loss_weight < 0:
        raise ValueError("--mixup_loss_weight must be >= 0")
    if args.asl_gamma_neg < 0 or args.asl_gamma_pos < 0:
        raise ValueError("--asl_gamma_neg and --asl_gamma_pos must be >= 0")
    if args.asl_clip < 0:
        raise ValueError("--asl_clip must be >= 0")
    if args.asl_eps <= 0:
        raise ValueError("--asl_eps must be > 0")

    set_global_seed(args.seed, deterministic=(not args.no_deterministic))
    
    # Handle mixup flag
    use_mixup = not args.no_mixup
    # Weighted sampler follows mixup by default unless explicitly overridden
    use_weighted_sampler = args.weighted_sampler if args.weighted_sampler is not None else use_mixup
    # pos_weight defaults to enabled unless explicitly overridden
    use_pos_weight = args.use_pos_weight if args.use_pos_weight is not None else True
    
    # Handle LoRA target modules
    lora_target_modules = args.lora_target_modules.split(',') if args.lora_target_modules else None
    
    # Handle device configuration
    device_encoder = args.device_encoder
    device_decoder = args.device_decoder if args.device_decoder else args.device_encoder
    
    # Encoder path based on encoder type
    ENCODER_PATHS = {
        'esm2': 'data/models/pre-trained/ESM2/esm2_t33_650M_UR50D',
        'esmc': 'data/models/pre-trained/EvolutionaryScale/esmc-600m-2024-12',
    }
    ESM_PATH = ENCODER_PATHS[args.encoder_type]
    logger.info(f"Encoder type: {args.encoder_type}, path: {ESM_PATH}")
    
    trainer = LabelQueryPredictor(
        batch_size=args.batch_size,
        accumu_steps=1,
        max_protein_len=args.max_protein_len,
        hgf_encoder_dir=ESM_PATH,
        encoder_type=args.encoder_type,
        device_encoder=device_encoder,
        device_decoder=device_decoder
    )

    label_graph_prior = None
    if args.use_label_graph_prior:
        label_graph_prior = build_label_graph_prior(
            train_data=args.train_data,
            source=args.label_graph_prior_source,
            path=args.label_graph_prior_path,
            key=args.label_graph_prior_key,
            norm=args.label_graph_prior_norm,
            num_labels=trainer.num_labels,
        )
        prior_save_path = args.label_graph_prior_path
        if args.label_graph_prior_source == "train_phi" or not prior_save_path:
            prior_save_path = os.path.join(
                os.path.dirname(args.result) if os.path.dirname(args.result) else ".",
                "label_graph_prior.npy",
            )
        os.makedirs(os.path.dirname(prior_save_path) if os.path.dirname(prior_save_path) else ".", exist_ok=True)
        np.save(prior_save_path, label_graph_prior.cpu().numpy())
        args.label_graph_prior_path = prior_save_path
        logger.info(
            f"Label graph prior enabled: source={args.label_graph_prior_source}, "
            f"norm={args.label_graph_prior_norm}, saved={prior_save_path}, "
            f"range=[{label_graph_prior.min().item():.4f}, {label_graph_prior.max().item():.4f}]"
        )
    
    trainer.init_model(
        use_lora=args.lora,
        safetensors_dir=args.lora_adapter_dir,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        num_layers=args.num_layers,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=lora_target_modules,
        use_linear_baseline=args.linear_baseline,
        disable_lqa_decoder=args.disable_lqa_decoder,
        label_graph_prior=label_graph_prior,
        label_graph_prior_init_gate=args.label_graph_prior_init_gate,
    )
    
    trainer.init_optimizer(
        lr_decoder=args.lr_decoder,
        lr_encoder=args.lr_encoder,
        use_lora=args.lora,
        bce_lambda=args.bce_lambda,
        use_pos_weight=use_pos_weight,
        label_smoothing=args.label_smoothing,
        loss_type=args.loss_type,
        asl_gamma_neg=args.asl_gamma_neg,
        asl_gamma_pos=args.asl_gamma_pos,
        asl_clip=args.asl_clip,
        asl_eps=args.asl_eps,
    )

    logger.info(
        f"Use mixup: {use_mixup}, mixup_strategy: {args.mixup_strategy}, "
        f"mixup_alpha: {args.mixup_alpha}, mixup_loss_weight: {args.mixup_loss_weight}, "
        f"mixup_masked_loss: {args.mixup_masked_loss}, "
        f"use weighted sampler: {use_weighted_sampler}, use pos_weight: {use_pos_weight}, "
        f"loss_type: {args.loss_type}, label_smoothing: {args.label_smoothing}"
    )
    trainer.prepare_dataloader(
        args.train_data,
        args.validation_data,
        use_weighted_sampler=use_weighted_sampler,
        seed=args.seed
    )
    
    # Persist run metadata (incl. seed) alongside the result file for traceability.
    run_meta_path = os.path.join(
        os.path.dirname(args.result) if os.path.dirname(args.result) else ".",
        "run_meta.json"
    )
    try:
        os.makedirs(os.path.dirname(run_meta_path) if os.path.dirname(run_meta_path) else ".", exist_ok=True)
        with open(run_meta_path, "w") as _f:
            json.dump({k: (v if not isinstance(v, (list, tuple)) else list(v)) for k, v in vars(args).items()}, _f, indent=2)
        logger.info(f"Run metadata saved: {run_meta_path}")
    except Exception as _e:  # pragma: no cover - non-fatal
        logger.warning(f"Failed to save run metadata: {_e}")

    # Parse rare label indices
    mixup_rare_label_indices = None
    if args.mixup_rare_label_indices:
        mixup_rare_label_indices = [int(x.strip()) for x in args.mixup_rare_label_indices.split(",") if x.strip()]

    mixup_loss_label_indices = None
    if args.mixup_loss_label_indices:
        mixup_loss_label_indices = [int(x.strip()) for x in args.mixup_loss_label_indices.split(",") if x.strip()]
    elif args.mixup_masked_loss:
        mixup_loss_label_indices = mixup_rare_label_indices

    if args.mixup_masked_loss and not mixup_loss_label_indices:
        raise ValueError("--mixup_masked_loss requires --mixup_loss_label_indices or --mixup_rare_label_indices")
    if args.mixup_bce_only and args.loss_type != "bce_softjaccard":
        raise ValueError("--mixup_bce_only currently requires --loss_type bce_softjaccard")

    trainer.train(
        epochs=args.epoch,
        result_file=args.result,
        ckpt_dir=args.ckpt_save_dir,
        use_mixup=use_mixup,
        mixup_k=args.mixup_k,
        mixup_ratio=args.mixup_ratio,
        mixup_strategy=args.mixup_strategy,
        mixup_alpha=args.mixup_alpha,
        mixup_loss_weight=args.mixup_loss_weight,
        mixup_warmup_epochs=args.mixup_warmup_epochs,
        mixup_curriculum_start=args.mixup_curriculum_start,
        mixup_curriculum_end=args.mixup_curriculum_end,
        mixup_rare_target=args.mixup_rare_target,
        mixup_rare_label_indices=mixup_rare_label_indices,
        mixup_masked_loss=args.mixup_masked_loss,
        mixup_loss_label_indices=mixup_loss_label_indices,
        mixup_bce_only=args.mixup_bce_only,
        resume_from=args.resume,
        log_steps=args.log_steps,
        early_stop_patience=args.early_stop_patience,
        early_stop_min_delta=args.early_stop_min_delta
    )
