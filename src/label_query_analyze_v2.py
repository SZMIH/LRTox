"""
LRTox Label Query Transformer v2 协同解析脚本。

目标：
1. 统计证据：基于真实多标签共现，计算 lift / odds ratio / phi / Fisher + FDR。
2. 模型证据：基于模型概率输出，计算条件概率增益与概率相关。
3. 结构证据：基于 Label Self-Attention，提取标签互作强度。
4. 共识评分：融合三类证据，输出候选“协同/拮抗”标签对。

Usage:
    python -m src.label_query_analyze_v2 \
        --decoder_ckpt checkpoints/decoder_best.pt \
        --validation_data data/dataset/lrtox/test.csv \
        --output_dir outputs/label_relations
"""

import argparse
import json
import logging
import os
from typing import Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import numpy as np
import pandas as pd
import torch
from scipy.stats import fisher_exact
from torch.utils.data import DataLoader

from src.dataset import ProteinMultiLabelDataset
from src.networks.encoders import ESM2Encoder, ESM2LoRATrain, ESMCEncoder, ESMCLoRATrain
from src.networks.label_query import LabelQueryDecoder


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("LabelSynergyAnalyzerV2")


LABEL_IDS = [
    "KW-0528",
    "KW-1199",
    "KW-1213",
    "KW-0872",
    "KW-0123",
    "KW-1217",
    "KW-1216",
    "KW-1061",
    "KW-0260",
    "KW-0959",
    "KW-1255",
]

LABEL_NAMES = [
    "Neurotoxin",
    "Hemostasis impairing toxin",
    "G-protein coupled receptor impairing toxin",
    "Ion channel impairing toxin",
    "Cardiotoxin",
    "Cell adhesion impairing toxin",
    "Complement system impairing toxin",
    "Dermonecrotic toxin",
    "Enterotoxin",
    "Myotoxin",
    "Viral exotoxin",
]

LABEL_META = {label_id: label_name for label_id, label_name in zip(LABEL_IDS, LABEL_NAMES)}


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR correction."""
    pvals = np.asarray(pvals, dtype=float)
    n = pvals.size
    if n == 0:
        return pvals

    order = np.argsort(pvals)
    ranked = pvals[order]
    adjusted = np.empty(n, dtype=float)

    prev = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        val = ranked[i] * n / rank
        prev = min(prev, val)
        adjusted[i] = min(prev, 1.0)

    out = np.empty(n, dtype=float)
    out[order] = adjusted
    return out


def safe_zscore(values: np.ndarray) -> np.ndarray:
    """Z-score with NaN protection."""
    arr = np.asarray(values, dtype=float)
    mean = np.nanmean(arr)
    std = np.nanstd(arr)
    if not np.isfinite(std) or std < 1e-12:
        return np.zeros_like(arr, dtype=float)
    return (arr - mean) / std


def matrix_from_pairs(
    pair_df: pd.DataFrame,
    value_col: str,
    num_labels: int,
    diagonal_value: float = np.nan,
) -> np.ndarray:
    """Build symmetric matrix from pair table."""
    mat = np.full((num_labels, num_labels), np.nan, dtype=float)
    for i in range(num_labels):
        mat[i, i] = diagonal_value

    for row in pair_df.itertuples(index=False):
        i = int(getattr(row, "i_idx"))
        j = int(getattr(row, "j_idx"))
        val = float(getattr(row, value_col))
        mat[i, j] = val
        mat[j, i] = val
    return mat


def markdown_table(df: pd.DataFrame, columns: List[str], float_fmt: str = ".4f") -> List[str]:
    """Convert a dataframe slice to markdown lines."""
    lines = []
    lines.append("| " + " | ".join(columns) + " |\n")
    lines.append("|" + "|".join(["---"] * len(columns)) + "|\n")
    for row in df[columns].itertuples(index=False):
        cells = []
        for val in row:
            if isinstance(val, float):
                cells.append(format(val, float_fmt))
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |\n")
    return lines


class LabelSynergyAnalyzerV2:
    def __init__(
        self,
        hgf_encoder_dir: str,
        encoder_type: str = "esmc",
        max_protein_len: int = 1024,
        num_labels: int = 11,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.hgf_encoder_dir = hgf_encoder_dir
        self.encoder_type = encoder_type
        self.max_protein_len = max_protein_len
        self.num_labels = num_labels
        self.device = device

        if encoder_type == "esmc":
            self.encoder_hidden_size = ESMCEncoder.HIDDEN_SIZE
        else:
            with open(os.path.join(hgf_encoder_dir, "config.json"), "r") as f:
                self.encoder_hidden_size = json.load(f)["hidden_size"]

        self.encoder = None
        self.decoder = None

    def load_model(
        self,
        decoder_ckpt: str,
        n_heads: int = 8,
        d_ff: int = 2560,
        num_layers: int = 3,
        use_lora: bool = False,
        lora_adapter_dir: str = None,
        label_graph_prior_path: str = None,
        label_graph_prior_init_gate: float = 0.0,
    ) -> None:
        """Load encoder + decoder weights."""
        if self.encoder_type == "esmc":
            if use_lora and lora_adapter_dir:
                self.encoder = ESMCLoRATrain(
                    model_path=self.hgf_encoder_dir,
                    safetensors_dir=lora_adapter_dir,
                )
            else:
                self.encoder = ESMCEncoder(self.hgf_encoder_dir)
        else:
            if use_lora and lora_adapter_dir:
                self.encoder = ESM2LoRATrain(
                    pretrained_model=self.hgf_encoder_dir,
                    safetensors_dir=lora_adapter_dir,
                )
            else:
                self.encoder = ESM2Encoder(self.hgf_encoder_dir)

        label_graph_prior = None
        if label_graph_prior_path:
            matrix = np.load(label_graph_prior_path)
            label_graph_prior = torch.tensor(matrix, dtype=torch.float32)
            logger.info("Loaded label graph prior from %s", label_graph_prior_path)

        self.decoder = LabelQueryDecoder(
            d_model=self.encoder_hidden_size,
            n_heads=n_heads,
            d_ff=d_ff,
            num_layers=num_layers,
            num_labels=self.num_labels,
            label_graph_prior=label_graph_prior,
            label_graph_prior_init_gate=label_graph_prior_init_gate,
        )

        state_dict = torch.load(decoder_ckpt, map_location=self.device)
        if isinstance(state_dict, dict) and "decoder_state_dict" in state_dict:
            state_dict = state_dict["decoder_state_dict"]
        try:
            self.decoder.load_state_dict(state_dict)
        except RuntimeError:
            # Compatible with DataParallel checkpoints.
            if any(k.startswith("module.") for k in state_dict.keys()):
                stripped = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
                self.decoder.load_state_dict(stripped)
            else:
                raise

        self.encoder.to(self.device).eval()
        self.decoder.to(self.device).eval()
        logger.info("Model loaded from %s", decoder_ckpt)

    def _collect_model_outputs(
        self,
        validation_data: str,
        batch_size: int = 8,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """Run model on dataset and collect labels/probs/attentions."""
        tokenizer = None
        hgf_model_path = self.hgf_encoder_dir
        if self.encoder_type == "esmc":
            from esm.tokenization import get_esmc_model_tokenizers

            tokenizer = get_esmc_model_tokenizers()
            hgf_model_path = None

        dataset = ProteinMultiLabelDataset(
            csv_file=validation_data,
            max_protein_len=self.max_protein_len,
            hgf_pretrained_model=hgf_model_path,
            tokenizer=tokenizer,
        )
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        y_true_chunks = []
        prob_chunks = []

        num_layers = self.decoder.num_layers
        attn_sum = [np.zeros((self.num_labels, self.num_labels), dtype=np.float64) for _ in range(num_layers)]
        total_samples = 0

        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch["protein_input_ids"].to(self.device)
                mask = batch["protein_padding_mask"].to(self.device)
                labels = batch["labels"].cpu().numpy()

                enc_out = self.encoder(input_ids, mask)
                logits = self.decoder(enc_out, mask, need_weights=True)
                probs = torch.sigmoid(logits).cpu().numpy()

                y_true_chunks.append(labels)
                prob_chunks.append(probs)

                batch_size_actual = probs.shape[0]
                total_samples += batch_size_actual

                for layer_idx, layer in enumerate(self.decoder.layers):
                    if layer.last_self_attn_weights is None:
                        continue
                    weights = layer.last_self_attn_weights.detach().cpu().numpy()
                    attn_sum[layer_idx] += weights.sum(axis=0)

        y_true = np.vstack(y_true_chunks)
        probs = np.vstack(prob_chunks)
        y_true = (y_true >= 0.5).astype(int)

        attn_results = {}
        for layer_idx in range(num_layers):
            key = f"layer_{layer_idx}_self_attn"
            if total_samples > 0:
                attn_results[key] = attn_sum[layer_idx] / total_samples

        logger.info("Collected outputs on %d samples", total_samples)
        return y_true, probs, attn_results

    @staticmethod
    def _conditional_delta_matrix(y_true: np.ndarray, probs: np.ndarray) -> np.ndarray:
        """
        delta[i, j] = E[p(label_j) | y_i=1] - E[p(label_j) | y_i=0]
        """
        y = y_true.astype(float)
        n = y.shape[0]

        pos_counts = y.sum(axis=0)
        neg_counts = n - pos_counts

        pos_sum = y.T @ probs
        neg_sum = (1.0 - y).T @ probs

        mean_pos = np.divide(
            pos_sum,
            pos_counts[:, None],
            out=np.full_like(pos_sum, np.nan, dtype=float),
            where=pos_counts[:, None] > 0,
        )
        mean_neg = np.divide(
            neg_sum,
            neg_counts[:, None],
            out=np.full_like(neg_sum, np.nan, dtype=float),
            where=neg_counts[:, None] > 0,
        )

        delta = mean_pos - mean_neg
        np.fill_diagonal(delta, np.nan)
        return delta

    def _compute_pairwise_stats(
        self,
        y_true: np.ndarray,
        fdr_alpha: float = 0.05,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Compute pair-level statistical evidence from true labels."""
        n_samples, n_labels = y_true.shape
        eps = 1e-12

        rows = []
        p_pos_all = []
        p_neg_all = []
        row_indices = []

        for i in range(n_labels):
            yi = y_true[:, i]
            for j in range(i + 1, n_labels):
                yj = y_true[:, j]

                n11 = int(np.sum((yi == 1) & (yj == 1)))
                n10 = int(np.sum((yi == 1) & (yj == 0)))
                n01 = int(np.sum((yi == 0) & (yj == 1)))
                n00 = int(np.sum((yi == 0) & (yj == 0)))

                p_i = (n11 + n10) / n_samples
                p_j = (n11 + n01) / n_samples
                p11 = n11 / n_samples
                expected = p_i * p_j
                lift = p11 / (expected + eps)
                log2_lift = np.log2(lift + eps)

                or_corrected = ((n11 + 0.5) * (n00 + 0.5)) / ((n10 + 0.5) * (n01 + 0.5))
                table = np.array([[n11, n10], [n01, n00]], dtype=int)
                _, p_fisher_pos = fisher_exact(table, alternative="greater")
                _, p_fisher_neg = fisher_exact(table, alternative="less")

                denom = np.sqrt((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00)) + eps
                phi = ((n11 * n00) - (n10 * n01)) / denom

                p_b_given_a = n11 / (n11 + n10 + eps)
                p_b_given_not_a = n01 / (n01 + n00 + eps)
                rr = p_b_given_a / (p_b_given_not_a + eps)

                row_indices.append(len(rows))
                p_pos_all.append(p_fisher_pos)
                p_neg_all.append(p_fisher_neg)

                rows.append(
                    {
                        "i_idx": i,
                        "j_idx": j,
                        "label_i": LABEL_IDS[i],
                        "label_j": LABEL_IDS[j],
                        "label_name_i": LABEL_NAMES[i],
                        "label_name_j": LABEL_NAMES[j],
                        "n11": n11,
                        "n10": n10,
                        "n01": n01,
                        "n00": n00,
                        "co_occurrence_rate": p11,
                        "expected_rate_independent": expected,
                        "lift": lift,
                        "log2_lift": log2_lift,
                        "odds_ratio_corrected": or_corrected,
                        "phi": phi,
                        "relative_risk": rr,
                        "p_fisher_pos": p_fisher_pos,
                        "p_fisher_neg": p_fisher_neg,
                        "q_fisher_pos": np.nan,
                        "q_fisher_neg": np.nan,
                        "stats_relation": "neutral",
                    }
                )

        q_pos = benjamini_hochberg(np.array(p_pos_all, dtype=float))
        q_neg = benjamini_hochberg(np.array(p_neg_all, dtype=float))

        for row_idx, q_p, q_n in zip(row_indices, q_pos, q_neg):
            rows[row_idx]["q_fisher_pos"] = float(q_p)
            rows[row_idx]["q_fisher_neg"] = float(q_n)
            lift_val = rows[row_idx]["lift"]
            if q_p < fdr_alpha and lift_val > 1.0:
                rows[row_idx]["stats_relation"] = "synergy"
            elif q_n < fdr_alpha and lift_val < 1.0:
                rows[row_idx]["stats_relation"] = "antagonism"
            else:
                rows[row_idx]["stats_relation"] = "neutral"

        pair_df = pd.DataFrame(rows)

        prevalence = y_true.mean(axis=0)
        prevalence_df = pd.DataFrame(
            {
                "label_id": LABEL_IDS,
                "label_name": LABEL_NAMES,
                "positive_count": y_true.sum(axis=0).astype(int),
                "prevalence": prevalence,
            }
        )
        return pair_df, prevalence_df

    def _compute_model_evidence(
        self,
        y_true: np.ndarray,
        probs: np.ndarray,
        bootstrap_iters: int = 200,
        seed: int = 42,
    ) -> Dict[str, np.ndarray]:
        """Compute probability-based coupling evidence."""
        delta_directed = self._conditional_delta_matrix(y_true, probs)
        delta_symmetric = 0.5 * (delta_directed + delta_directed.T)

        probs_df = pd.DataFrame(probs, columns=LABEL_IDS)
        spearman = probs_df.corr(method="spearman").to_numpy()
        cov = np.cov(probs, rowvar=False)

        ci_low = np.full_like(delta_symmetric, np.nan)
        ci_high = np.full_like(delta_symmetric, np.nan)

        if bootstrap_iters > 0:
            rng = np.random.default_rng(seed)
            n_samples = y_true.shape[0]
            boot = np.full((bootstrap_iters, self.num_labels, self.num_labels), np.nan, dtype=float)
            for b in range(bootstrap_iters):
                idx = rng.integers(0, n_samples, size=n_samples)
                delta_b = self._conditional_delta_matrix(y_true[idx], probs[idx])
                boot[b] = 0.5 * (delta_b + delta_b.T)
            ci_low = np.nanpercentile(boot, 2.5, axis=0)
            ci_high = np.nanpercentile(boot, 97.5, axis=0)

        return {
            "delta_directed": delta_directed,
            "delta_symmetric": delta_symmetric,
            "spearman": spearman,
            "cov": cov,
            "delta_ci_low": ci_low,
            "delta_ci_high": ci_high,
        }

    def _merge_evidence(
        self,
        pair_df: pd.DataFrame,
        model_evidence: Dict[str, np.ndarray],
        attn_results: Dict[str, np.ndarray],
        fdr_alpha: float = 0.05,
    ) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
        """Merge statistical/model/attention evidence and compute consensus score."""
        if not attn_results:
            raise RuntimeError("No attention results were collected.")

        last_layer = max(
            attn_results.keys(),
            key=lambda x: int(x.split("_")[1]),
        )
        last_attn = attn_results[last_layer]
        attn_sym = 0.5 * (last_attn + last_attn.T)
        attn_excess_sym = attn_sym - (1.0 / self.num_labels)

        delta_directed = model_evidence["delta_directed"]
        delta_sym = model_evidence["delta_symmetric"]
        ci_low = model_evidence["delta_ci_low"]
        ci_high = model_evidence["delta_ci_high"]
        spearman = model_evidence["spearman"]
        cov = model_evidence["cov"]

        pair_df = pair_df.copy()
        pair_df["model_delta_i_to_j"] = np.nan
        pair_df["model_delta_j_to_i"] = np.nan
        pair_df["model_delta_sym"] = np.nan
        pair_df["model_delta_sym_ci_low"] = np.nan
        pair_df["model_delta_sym_ci_high"] = np.nan
        pair_df["model_spearman_prob"] = np.nan
        pair_df["model_cov_prob"] = np.nan
        pair_df["attn_last_i_to_j"] = np.nan
        pair_df["attn_last_j_to_i"] = np.nan
        pair_df["attn_last_sym"] = np.nan
        pair_df["attn_last_excess_sym"] = np.nan

        for idx, row in pair_df.iterrows():
            i = int(row["i_idx"])
            j = int(row["j_idx"])

            pair_df.at[idx, "model_delta_i_to_j"] = delta_directed[i, j]
            pair_df.at[idx, "model_delta_j_to_i"] = delta_directed[j, i]
            pair_df.at[idx, "model_delta_sym"] = delta_sym[i, j]
            pair_df.at[idx, "model_delta_sym_ci_low"] = ci_low[i, j]
            pair_df.at[idx, "model_delta_sym_ci_high"] = ci_high[i, j]
            pair_df.at[idx, "model_spearman_prob"] = spearman[i, j]
            pair_df.at[idx, "model_cov_prob"] = cov[i, j]
            pair_df.at[idx, "attn_last_i_to_j"] = last_attn[i, j]
            pair_df.at[idx, "attn_last_j_to_i"] = last_attn[j, i]
            pair_df.at[idx, "attn_last_sym"] = attn_sym[i, j]
            pair_df.at[idx, "attn_last_excess_sym"] = attn_excess_sym[i, j]

        z_lift = safe_zscore(pair_df["log2_lift"].values)
        z_phi = safe_zscore(pair_df["phi"].values)
        z_delta = safe_zscore(pair_df["model_delta_sym"].values)
        z_attn = safe_zscore(pair_df["attn_last_excess_sym"].values)

        pair_df["z_log2_lift"] = z_lift
        pair_df["z_phi"] = z_phi
        pair_df["z_model_delta_sym"] = z_delta
        pair_df["z_attn_excess_sym"] = z_attn

        stat_signal = np.where(
            pair_df["q_fisher_pos"].values < fdr_alpha,
            1.0,
            np.where(pair_df["q_fisher_neg"].values < fdr_alpha, -1.0, 0.0),
        )
        pair_df["stat_signal"] = stat_signal

        pair_df["consensus_score"] = (
            0.30 * pair_df["z_log2_lift"]
            + 0.25 * pair_df["z_phi"]
            + 0.30 * pair_df["z_model_delta_sym"]
            + 0.15 * pair_df["z_attn_excess_sym"]
            + 0.20 * pair_df["stat_signal"]
        )

        relations = []
        for row in pair_df.itertuples(index=False):
            if (
                row.q_fisher_pos < fdr_alpha
                and row.model_delta_sym > 0
                and row.attn_last_excess_sym > 0
            ):
                relations.append("high_conf_synergy")
            elif (
                row.q_fisher_neg < fdr_alpha
                and row.model_delta_sym < 0
            ):
                relations.append("high_conf_antagonism")
            elif row.consensus_score >= 0.8:
                relations.append("candidate_synergy")
            elif row.consensus_score <= -0.8:
                relations.append("candidate_antagonism")
            else:
                relations.append("neutral")
        pair_df["consensus_relation"] = relations

        matrices = {
            "lift": matrix_from_pairs(pair_df, "lift", self.num_labels, diagonal_value=1.0),
            "phi": matrix_from_pairs(pair_df, "phi", self.num_labels, diagonal_value=1.0),
            "model_delta_sym": matrix_from_pairs(pair_df, "model_delta_sym", self.num_labels, diagonal_value=0.0),
            "model_spearman_prob": matrix_from_pairs(pair_df, "model_spearman_prob", self.num_labels, diagonal_value=1.0),
            "attn_last_sym": matrix_from_pairs(pair_df, "attn_last_sym", self.num_labels, diagonal_value=np.nan),
            "attn_last_excess_sym": matrix_from_pairs(pair_df, "attn_last_excess_sym", self.num_labels, diagonal_value=0.0),
            "consensus_score": matrix_from_pairs(pair_df, "consensus_score", self.num_labels, diagonal_value=0.0),
            "model_delta_directed": delta_directed,
            "attn_last_directed": last_attn,
        }
        return pair_df, matrices

    def _save_results(
        self,
        output_dir: str,
        pair_df: pd.DataFrame,
        prevalence_df: pd.DataFrame,
        matrices: Dict[str, np.ndarray],
        attn_results: Dict[str, np.ndarray],
        run_config: Dict[str, object],
    ) -> None:
        os.makedirs(output_dir, exist_ok=True)

        pair_csv = os.path.join(output_dir, "pair_evidence_table.csv")
        prevalence_csv = os.path.join(output_dir, "label_prevalence.csv")
        pair_df.sort_values("consensus_score", ascending=False).to_csv(pair_csv, index=False)
        prevalence_df.to_csv(prevalence_csv, index=False)

        matrix_npz = os.path.join(output_dir, "synergy_matrices.npz")
        np.savez_compressed(
            matrix_npz,
            labels=np.array(LABEL_IDS, dtype=object),
            **matrices,
            **attn_results,
        )

        with open(os.path.join(output_dir, "run_config.json"), "w") as f:
            json.dump(run_config, f, indent=2)

        self._generate_report(output_dir, pair_df, prevalence_df, run_config)
        logger.info("Saved data artifacts to %s", output_dir)

    def _generate_report(
        self,
        output_dir: str,
        pair_df: pd.DataFrame,
        prevalence_df: pd.DataFrame,
        run_config: Dict[str, object],
    ) -> None:
        report_path = os.path.join(output_dir, "analysis_report_v2.md")

        top_synergy = pair_df.sort_values("consensus_score", ascending=False).head(10).copy()
        top_antagonism = pair_df.sort_values("consensus_score", ascending=True).head(10).copy()
        sig_pairs = pair_df[
            (pair_df["q_fisher_pos"] < run_config["fdr_alpha"])
            | (pair_df["q_fisher_neg"] < run_config["fdr_alpha"])
        ].sort_values("consensus_score", ascending=False)

        lines = []
        lines.append("# LRTox Label Synergy Analysis Report (v2)\n\n")
        lines.append("## Run Setup\n\n")
        lines.append(f"- Samples: {int(run_config['num_samples'])}\n")
        lines.append(f"- Labels: {int(run_config['num_labels'])}\n")
        lines.append(f"- FDR alpha: {run_config['fdr_alpha']}\n")
        lines.append(f"- Bootstrap iters: {run_config['bootstrap_iters']}\n")
        lines.append(f"- Device: {run_config['device']}\n\n")

        lines.append("## Label Prevalence\n\n")
        lines.extend(markdown_table(prevalence_df, ["label_id", "label_name", "positive_count", "prevalence"]))
        lines.append("\n")

        lines.append("## Top Candidate Synergy Pairs (Consensus)\n\n")
        lines.extend(
            markdown_table(
                top_synergy,
                [
                    "label_i",
                    "label_j",
                    "consensus_score",
                    "stats_relation",
                    "consensus_relation",
                    "lift",
                    "phi",
                    "model_delta_sym",
                    "attn_last_excess_sym",
                    "q_fisher_pos",
                ],
            )
        )
        lines.append("\n")

        lines.append("## Top Candidate Antagonism Pairs (Consensus)\n\n")
        lines.extend(
            markdown_table(
                top_antagonism,
                [
                    "label_i",
                    "label_j",
                    "consensus_score",
                    "stats_relation",
                    "consensus_relation",
                    "lift",
                    "phi",
                    "model_delta_sym",
                    "attn_last_excess_sym",
                    "q_fisher_neg",
                ],
            )
        )
        lines.append("\n")

        lines.append("## Statistically Significant Pairs (Fisher + FDR)\n\n")
        if sig_pairs.empty:
            lines.append("No statistically significant pairs under current FDR threshold.\n")
        else:
            lines.extend(
                markdown_table(
                    sig_pairs.head(20),
                    [
                        "label_i",
                        "label_j",
                        "stats_relation",
                        "lift",
                        "odds_ratio_corrected",
                        "phi",
                        "q_fisher_pos",
                        "q_fisher_neg",
                        "model_delta_sym",
                        "model_delta_sym_ci_low",
                        "model_delta_sym_ci_high",
                    ],
                )
            )
        lines.append("\n")

        lines.append("## Interpretation Notes\n\n")
        lines.append("- `stats_relation` reflects population-level co-occurrence enrichment/depletion.\n")
        lines.append("- `model_delta_sym` reflects whether one label being present increases the other label probability in model space.\n")
        lines.append("- `attn_last_excess_sym` > 0 means stronger-than-uniform label-to-label attention in decoder last layer.\n")
        lines.append("- `consensus_score` is a weighted fusion of statistical/model/attention evidence; it is for ranking, not a direct causal claim.\n")

        with open(report_path, "w", encoding="utf-8") as f:
            f.writelines(lines)

    def analyze(
        self,
        validation_data: str,
        output_dir: str,
        batch_size: int = 8,
        bootstrap_iters: int = 200,
        seed: int = 42,
        fdr_alpha: float = 0.05,
    ) -> None:
        y_true, probs, attn_results = self._collect_model_outputs(validation_data, batch_size=batch_size)

        pair_df, prevalence_df = self._compute_pairwise_stats(y_true, fdr_alpha=fdr_alpha)
        model_evidence = self._compute_model_evidence(
            y_true=y_true,
            probs=probs,
            bootstrap_iters=bootstrap_iters,
            seed=seed,
        )
        pair_df, matrices = self._merge_evidence(
            pair_df=pair_df,
            model_evidence=model_evidence,
            attn_results=attn_results,
            fdr_alpha=fdr_alpha,
        )

        run_config = {
            "validation_data": validation_data,
            "output_dir": output_dir,
            "num_samples": int(y_true.shape[0]),
            "num_labels": int(y_true.shape[1]),
            "fdr_alpha": float(fdr_alpha),
            "bootstrap_iters": int(bootstrap_iters),
            "seed": int(seed),
            "device": self.device,
            "hgf_encoder_dir": self.hgf_encoder_dir,
            "encoder_type": self.encoder_type,
            "max_protein_len": int(self.max_protein_len),
        }
        self._save_results(
            output_dir=output_dir,
            pair_df=pair_df,
            prevalence_df=prevalence_df,
            matrices=matrices,
            attn_results=attn_results,
            run_config=run_config,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LRTox Label Query Decoder v2 Synergy Analysis"
    )
    parser.add_argument("--decoder_ckpt", type=str, required=True, help="Path to decoder checkpoint (.pt)")
    parser.add_argument("--validation_data", type=str, required=True, help="Validation CSV path")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")

    parser.add_argument(
        "--hgf_encoder_dir",
        type=str,
        default=None,
        help="Path to pretrained encoder directory. Defaults follow --encoder_type.",
    )
    parser.add_argument(
        "--encoder_type",
        type=str,
        default="esmc",
        choices=["esm2", "esmc"],
        help="Encoder backbone used by the analyzed checkpoint.",
    )
    parser.add_argument("--max_protein_len", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--d_ff", type=int, default=2560)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--bootstrap_iters", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fdr_alpha", type=float, default=0.05)

    parser.add_argument("--lora", action="store_true", help="Whether model used LoRA")
    parser.add_argument("--lora_adapter_dir", type=str, default=None, help="LoRA adapter path")
    parser.add_argument("--label_graph_prior_path", type=str, default=None, help="Optional .npy label graph prior path")
    parser.add_argument("--label_graph_prior_init_gate", type=float, default=0.0)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Running device, e.g. cuda / cpu / cuda:0",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.hgf_encoder_dir is None:
        encoder_paths = {
            "esm2": "data/models/pre-trained/ESM2/esm2_t33_650M_UR50D",
            "esmc": "data/models/pre-trained/EvolutionaryScale/esmc-600m-2024-12",
        }
        args.hgf_encoder_dir = encoder_paths[args.encoder_type]

    analyzer = LabelSynergyAnalyzerV2(
        hgf_encoder_dir=args.hgf_encoder_dir,
        encoder_type=args.encoder_type,
        max_protein_len=args.max_protein_len,
        num_labels=len(LABEL_IDS),
        device=args.device,
    )
    analyzer.load_model(
        decoder_ckpt=args.decoder_ckpt,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        num_layers=args.num_layers,
        use_lora=args.lora,
        lora_adapter_dir=args.lora_adapter_dir,
        label_graph_prior_path=args.label_graph_prior_path,
        label_graph_prior_init_gate=args.label_graph_prior_init_gate,
    )
    analyzer.analyze(
        validation_data=args.validation_data,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        bootstrap_iters=args.bootstrap_iters,
        seed=args.seed,
        fdr_alpha=args.fdr_alpha,
    )


if __name__ == "__main__":
    main()
