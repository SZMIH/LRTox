import argparse
import csv
import json
import logging
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import get_cosine_schedule_with_warmup
from tqdm.auto import tqdm

from src.dataset import DatasetForCNNBaseline
from src.networks.baseline import CNNBaseline
from src.predictors.loss_funcs.combined_bce_jaccard import CombinedBCESoftJaccardLoss
from src.utils import learner as u_learner


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d_%H-%M-%S",
)
logger = logging.getLogger("CNNBaselineTrainer")


def set_global_seed(seed: int, deterministic: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    logger.info(f"Global seed set to {seed}, deterministic={deterministic}")


class BaselinePredictor:
    def __init__(
        self,
        batch_size: int,
        accumu_steps: int,
        max_protein_len: int,
        num_labels: int = 11,
        device: str = None,
        seed: int = 42,
    ):
        self.batch_size = batch_size
        self.accumu_steps = accumu_steps
        self.max_protein_len = max_protein_len
        self.num_labels = num_labels
        self.seed = seed
        if device:
            self.device = device
        elif torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
        logger.info(f"Initialized BaselinePredictor on {self.device}")

    def init_model(self, input_channels=21, dropout_rate=0.3):
        self.model = CNNBaseline(
            input_channels=input_channels,
            num_labels=self.num_labels,
            dropout_rate=dropout_rate,
        )
        self.model.to(self.device)

        is_default_device = self.device == "cuda" or str(self.device).startswith("cuda:0")
        if torch.cuda.device_count() > 1 and is_default_device:
            logger.info(f"Using DataParallel with {torch.cuda.device_count()} GPUs")
            self.model = nn.DataParallel(self.model)
        else:
            logger.info(f"Single device mode on {self.device}")

        total_params, trainable_params = u_learner.count_parameters(self.model)
        logger.info(f"Baseline params: total={total_params}, trainable={trainable_params}")

    def init_optimizer(self, lr=1e-4, weight_decay=0.01, bce_lambda=0.5, use_pos_weight=True):
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

        pos_weight = None
        if use_pos_weight:
            pos_weight = torch.tensor(
                [0.29, 5.72, 6.45, 7.50, 25.11, 12.23, 25.64, 54.54, 56.99, 73.40, 69.41],
                device=self.device,
            )
            logger.info("BCE pos_weight enabled.")
        else:
            logger.info("BCE pos_weight disabled.")

        self.criterion = CombinedBCESoftJaccardLoss(
            bce_lambda=bce_lambda,
            pos_weight=pos_weight,
        ).to(self.device)

    def prepare_dataloader(self, train_file, val_file, use_weighted_sampler=True):
        self.train_dataset = DatasetForCNNBaseline(
            csv_file=train_file,
            max_slen=self.max_protein_len,
        )
        self.val_dataset = DatasetForCNNBaseline(
            csv_file=val_file,
            max_slen=self.max_protein_len,
        )

        sampler = None
        generator = torch.Generator()
        generator.manual_seed(self.seed)
        if use_weighted_sampler:
            labels = np.asarray(self.train_dataset.labels, dtype=np.float32)
            label_counts = labels.sum(axis=0) + 1e-6
            label_weights = 1.0 / label_counts
            sample_weights = (labels * label_weights).sum(axis=1)
            sample_weights = np.maximum(sample_weights, 1e-6)

            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(self.train_dataset),
                replacement=True,
                generator=generator,
            )
            logger.info("Weighted Sampler prepared.")
        else:
            logger.info("Weighted Sampler disabled. Using shuffle=True for train loader.")

        pin_memory = str(self.device).startswith("cuda")

        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            sampler=sampler,
            shuffle=sampler is None,
            drop_last=False,
            num_workers=0,
            pin_memory=pin_memory,
            generator=generator,
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=pin_memory,
        )
        logger.info(
            f"DataLoaders ready. Train: {len(self.train_loader)}, Val: {len(self.val_loader)}, "
            f"pin_memory={pin_memory}"
        )

    def train(self, epochs, result_file, ckpt_dir, resume_from=None, log_steps=10, warmup_ratio=0.15):
        os.makedirs(os.path.dirname(result_file) if os.path.dirname(result_file) else ".", exist_ok=True)
        os.makedirs(ckpt_dir, exist_ok=True)

        num_steps = len(self.train_loader) * epochs
        scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=int(warmup_ratio * num_steps),
            num_training_steps=num_steps,
        )

        start_epoch = 0
        best_val_score = 0.0
        results_history = []
        global_step = 0

        if resume_from:
            start_epoch, best_val_score = self.load_checkpoint(resume_from, scheduler)
            global_step = start_epoch * len(self.train_loader)
            if os.path.exists(result_file):
                with open(result_file, "r") as f:
                    results_history = json.load(f)
                logger.info(f"Loaded {len(results_history)} previous epochs from results file")

        step_log_file = os.path.join(ckpt_dir, "step_logs.csv")
        step_log_mode = "a" if resume_from and os.path.exists(step_log_file) else "w"
        step_log_handle = open(step_log_file, step_log_mode, newline="")
        step_log_writer = csv.writer(step_log_handle)
        if step_log_mode == "w":
            step_log_writer.writerow(["global_step", "epoch", "step", "train_loss", "learning_rate"])

        logger.info(f">>> Start Training (epochs {start_epoch + 1} to {epochs})")
        logger.info(f">>> Step-level logs will be saved to: {step_log_file}")

        try:
            for epoch in range(start_epoch, epochs):
                start_time = time.time()
                self.model.train()

                epoch_loss = 0.0
                steps = 0

                progress = tqdm(self.train_loader, desc=f"Epoch {epoch + 1}/{epochs}")
                self.optimizer.zero_grad()

                for i, batch in enumerate(progress):
                    samples = batch["sample"].to(self.device)
                    labels = batch["label"].to(self.device)

                    logits = self.model(samples)
                    loss = self.criterion(logits, labels)
                    (loss / self.accumu_steps).backward()

                    epoch_loss += loss.item()
                    steps += 1
                    global_step += 1

                    if (i + 1) % self.accumu_steps == 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                        self.optimizer.step()
                        scheduler.step()
                        self.optimizer.zero_grad()

                    current_lr = scheduler.get_last_lr()[0]
                    if global_step % log_steps == 0:
                        step_log_writer.writerow(
                            [global_step, epoch + 1, i + 1, round(loss.item(), 6), round(current_lr, 8)]
                        )
                        step_log_handle.flush()

                    progress.set_postfix({"loss": f"{loss.item():.4f}", "lr": f"{current_lr:.2e}"})

                if steps % self.accumu_steps != 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                    scheduler.step()
                    self.optimizer.zero_grad()

                avg_loss = epoch_loss / max(steps, 1)
                duration = (time.time() - start_time) / 60.0
                final_lr = scheduler.get_last_lr()[0]

                val_metrics, val_loss = self.validate()
                epoch_res = {
                    "epoch": epoch + 1,
                    "train_loss": round(avg_loss, 6),
                    "val_loss": round(val_loss, 6),
                    "learning_rate": round(final_lr, 8),
                    "metrics": val_metrics,
                    "time_min": round(duration, 2),
                }
                results_history.append(epoch_res)

                with open(result_file, "w") as f:
                    json.dump(results_history, f, indent=2)

                logger.info(
                    f"Epoch {epoch + 1} done. loss={avg_loss:.4f}, val_loss={val_loss:.4f}, "
                    f"val_sub_acc={val_metrics['Subset Accuracy']:.4f}, lr={final_lr:.2e}"
                )

                self.save_checkpoint(ckpt_dir, epoch + 1, best_val_score, scheduler, tag="latest")

                subset_acc = val_metrics["Subset Accuracy"]
                if subset_acc > best_val_score:
                    best_val_score = subset_acc
                    self.save_model(ckpt_dir, "best")
                    self.save_checkpoint(ckpt_dir, epoch + 1, best_val_score, scheduler, tag="best")

        finally:
            step_log_handle.close()
            logger.info(f"Step logs saved to: {step_log_file}")

    def validate(self):
        self.model.eval()
        val_loss_accum = 0.0
        all_preds = []
        all_trues = []

        with torch.no_grad():
            progress = tqdm(self.val_loader, desc="Validating", leave=False)
            for batch in progress:
                samples = batch["sample"].to(self.device)
                labels = batch["label"].to(self.device)

                logits = self.model(samples)
                loss = self.criterion(logits, labels)
                val_loss_accum += loss.item()

                preds = (torch.sigmoid(logits) > 0.5).int()
                all_preds.append(preds.cpu().numpy())
                all_trues.append(labels.cpu().numpy())
                progress.set_postfix({"val_loss": f"{loss.item():.4f}"})

        all_preds = np.vstack(all_preds)
        all_trues = np.vstack(all_trues)
        metrics = u_learner.multilabel_metrics(all_trues, all_preds)
        return metrics, val_loss_accum / len(self.val_loader)

    def save_checkpoint(self, save_dir, epoch, best_val_score, scheduler, tag="latest"):
        os.makedirs(save_dir, exist_ok=True)
        model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "best_val_score": best_val_score,
        }
        ckpt_path = os.path.join(save_dir, f"checkpoint_{tag}.pt")
        torch.save(checkpoint, ckpt_path)
        logger.info(f"Checkpoint saved to {ckpt_path} (epoch {epoch})")

    def load_checkpoint(self, ckpt_path, scheduler=None):
        if not os.path.exists(ckpt_path):
            logger.warning(f"Checkpoint not found: {ckpt_path}")
            return 0, 0.0

        try:
            checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(ckpt_path, map_location=self.device)

        model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if scheduler and checkpoint.get("scheduler_state_dict"):
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        start_epoch = checkpoint["epoch"]
        best_val_score = checkpoint.get("best_val_score", 0.0)
        logger.info(f"Checkpoint loaded from {ckpt_path}")
        logger.info(f"Resuming from epoch {start_epoch + 1}, best_val_score: {best_val_score:.4f}")
        return start_epoch, best_val_score

    def save_model(self, save_dir, tag):
        model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        torch.save(model.state_dict(), os.path.join(save_dir, f"decoder_{tag}.pt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LRTox CNN Baseline Training")
    parser.add_argument("--train_data", type=str, required=True, help="Training dataset CSV")
    parser.add_argument("--validation_data", type=str, required=True, help="Validation dataset CSV")
    parser.add_argument("--result", type=str, required=True, help="Path to save training results JSON")
    parser.add_argument("--ckpt_save_dir", type=str, required=True, help="Directory to save checkpoints")
    parser.add_argument("--epoch", type=int, default=10, help="Total epochs to train")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--accumu_steps", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay for AdamW")
    parser.add_argument("--dropout_rate", type=float, default=0.3, help="Dropout rate for CNN baseline")
    parser.add_argument("--max_protein_len", type=int, default=1024, help="Max protein sequence length")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint file for resuming training")
    parser.add_argument("--log_steps", type=int, default=10, help="Interval for step-level logging")
    parser.add_argument("--bce_lambda", type=float, default=0.5, help="Weight for BCE in combined loss")
    parser.add_argument("--device", type=str, default=None, help="Training device. Defaults to cuda if available.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible baseline training")
    parser.add_argument("--no_deterministic", action="store_true", help="Disable deterministic CuDNN settings")

    sampler_group = parser.add_mutually_exclusive_group()
    sampler_group.add_argument(
        "--use_weighted_sampler",
        dest="weighted_sampler",
        action="store_true",
        default=True,
        help="Enable WeightedRandomSampler for class-imbalance sampling enhancement",
    )
    sampler_group.add_argument(
        "--no_weighted_sampler",
        dest="weighted_sampler",
        action="store_false",
        help="Disable WeightedRandomSampler and use normal shuffled sampling",
    )

    pos_weight_group = parser.add_mutually_exclusive_group()
    pos_weight_group.add_argument(
        "--use_pos_weight",
        dest="use_pos_weight",
        action="store_true",
        default=True,
        help="Enable BCE pos_weight (class imbalance weighting)",
    )
    pos_weight_group.add_argument(
        "--no_pos_weight",
        dest="use_pos_weight",
        action="store_false",
        help="Disable BCE pos_weight for loss-function ablation",
    )

    args = parser.parse_args()
    set_global_seed(args.seed, deterministic=not args.no_deterministic)

    trainer = BaselinePredictor(
        batch_size=args.batch_size,
        accumu_steps=args.accumu_steps,
        max_protein_len=args.max_protein_len,
        device=args.device,
        seed=args.seed,
    )
    trainer.init_model(dropout_rate=args.dropout_rate)
    trainer.init_optimizer(
        lr=args.lr,
        weight_decay=args.weight_decay,
        bce_lambda=args.bce_lambda,
        use_pos_weight=args.use_pos_weight,
    )
    logger.info(
        f"Use weighted sampler: {args.weighted_sampler}, use pos_weight: {args.use_pos_weight}"
    )
    trainer.prepare_dataloader(
        args.train_data,
        args.validation_data,
        use_weighted_sampler=args.weighted_sampler,
    )
    trainer.train(
        epochs=args.epoch,
        result_file=args.result,
        ckpt_dir=args.ckpt_save_dir,
        resume_from=args.resume,
        log_steps=args.log_steps,
    )
