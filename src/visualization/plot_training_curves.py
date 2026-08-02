"""
Plot training curves from LRTox Label Query Transformer training logs.

Usage:
    python -m src.visualization.plot_training_curves \
        --log-dir data/models/label_query_transformer/<experiment>
"""

import argparse
import json
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

def plot_training_curves(log_dir: str, save_dir: str = None):
    """
    绘制 LRTox 训练曲线
    
    Args:
        log_dir: 日志目录路径（包含 training_result.json 和 step_logs.csv）
        save_dir: 图片保存目录（默认为 log_dir）
    """
    log_dir = Path(log_dir)
    save_dir = Path(save_dir) if save_dir else log_dir
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # ============================================================
    # 1. 读取 Step 级别日志 (Training Loss & LR)
    # ============================================================
    step_log_file = log_dir / "checkpoints" / "step_logs.csv"
    if not step_log_file.exists():
        step_log_file = log_dir / "step_logs.csv"
    
    if step_log_file.exists():
        try:
            with open(step_log_file) as f:
                first_line = f.readline().strip()
            
            if "global_step" in first_line:
                step_df = pd.read_csv(step_log_file)
            else:
                step_df = pd.read_csv(step_log_file, names=['global_step', 'epoch', 'step', 'train_loss', 'learning_rate'])
            
            print(f"Loaded step logs: {len(step_df)} steps")
            
            # ------------------------------------------------------------
            # 图 2: 训练时逐step的损失和学习率曲线（2个子图）
            # ------------------------------------------------------------
            plt.figure(figsize=(12, 5))
            
            # Subplot 1: Step Loss
            plt.subplot(1, 2, 1)
            plt.plot(step_df['global_step'], step_df['train_loss'], alpha=0.6, linewidth=0.5, label='Train Loss (per step)')
            
            # 滑动平均
            window = min(100, len(step_df) // 10)
            if window > 1:
                step_df['loss_smooth'] = step_df['train_loss'].rolling(window=window, center=True).mean()
                plt.plot(step_df['global_step'], step_df['loss_smooth'], linewidth=2, color='blue', label=f'Smoothed (window={window})')
                
            plt.xlabel('Training Steps')
            plt.ylabel('Loss')
            plt.title('Training Loss (Step-level)')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # Subplot 2: Learning Rate
            plt.subplot(1, 2, 2)
            plt.plot(step_df['global_step'], step_df['learning_rate'], color='orange', linewidth=1.5)
            plt.xlabel('Training Steps')
            plt.ylabel('Learning Rate')
            plt.title('Learning Rate Schedule')
            plt.yscale('log')
            plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(save_dir / 'training_curves_steps.png', dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {save_dir / 'training_curves_steps.png'}")
            plt.close()
            
        except Exception as e:
            print(f"Error reading step logs: {e}")
    else:
        print(f"Warning: Step logs not found at {step_log_file}")

    # ============================================================
    # 2. 读取 Epoch 级别结果 (Metrics)
    # ============================================================
    result_file = log_dir / "training_result.json"
    if not result_file.exists():
        result_file = log_dir / "result.json"
    
    if result_file.exists():
        try:
            with open(result_file, 'r') as f:
                results = json.load(f)
            
            epochs_data = []
            for res in results:
                item = {
                    'epoch': res.get('epoch'),
                    'train_loss': res.get('train_loss'),
                    'val_loss': res.get('val_loss'),
                    'learning_rate': res.get('learning_rate'),
                    'time_min': res.get('time_min')
                }
                if 'metrics' in res:
                    for k, v in res['metrics'].items():
                        item[k] = v
                epochs_data.append(item)
                
            epoch_df = pd.DataFrame(epochs_data)
            print(f"Loaded epoch results: {len(epoch_df)} epochs")
            
            if len(epoch_df) == 0:
                print("No data found in result file.")
                return

            # ------------------------------------------------------------
            # 图 1: 训练和验证逐epoch的损失值
            # ------------------------------------------------------------
            plt.figure(figsize=(10, 6))
            
            plt.plot(epoch_df['epoch'], epoch_df['train_loss'], 
                     marker='o', linewidth=2, markersize=5, label='Train Loss (avg per epoch)', color='blue')
            plt.plot(epoch_df['epoch'], epoch_df['val_loss'], 
                     marker='s', linewidth=2, markersize=5, label='Val Loss', color='red')
            
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.title('Training vs Validation Loss')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(save_dir / 'train_vs_val.png', dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {save_dir / 'train_vs_val.png'}")
            plt.close()
            
            # ------------------------------------------------------------
            # 图 3: 验证时的逐epoch损失和验证集的指标（2个子图）
            # ------------------------------------------------------------
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # Subplot 1: Validation Loss
            axes[0].plot(epoch_df['epoch'], epoch_df['val_loss'], marker='o', linewidth=2, markersize=6, color='red')
            axes[0].set_xlabel('Epoch')
            axes[0].set_ylabel('Validation Loss')
            axes[0].set_title('Validation Loss (Epoch-level)')
            axes[0].grid(True, alpha=0.3)
            
            # 标记最佳 epoch
            best_idx = epoch_df['val_loss'].idxmin()
            best_epoch = epoch_df.loc[best_idx, 'epoch']
            best_loss = epoch_df.loc[best_idx, 'val_loss']
            axes[0].scatter([best_epoch], [best_loss], color='green', s=200, marker='*', 
                            label=f'Best (Epoch {best_epoch}: {best_loss:.4f})', zorder=5)
            axes[0].legend()
            
            # Subplot 2: Metrics (Subset Acc, Hamming Acc, Jaccard)
            cols_to_plot = [
                ('Subset Accuracy', 'Subset Acc', '#1f77b4', 'o'),
                ('Hamming Accuracy', 'Hamming Acc', '#ff7f0e', 's'),
                ('Jaccard Score', 'Jaccard Score', '#2ca02c', '^')
            ]
            
            for col, label, color, marker in cols_to_plot:
                if col in epoch_df.columns:
                    axes[1].plot(epoch_df['epoch'], epoch_df[col], marker=marker, linewidth=2, 
                                 markersize=6, label=label, color=color)

            axes[1].set_xlabel('Epoch')
            axes[1].set_ylabel('Score')
            axes[1].set_title('Validation Metrics')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            axes[1].set_ylim([0, 1.05])
            
            plt.tight_layout()
            plt.savefig(save_dir / 'validation_curves.png', dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {save_dir / 'validation_curves.png'}")
            plt.close()

            # ============================================================
            # 打印摘要
            # ============================================================
            print("\n" + "=" * 60)
            print("TRAINING SUMMARY")
            print("=" * 60)
            print(f"Total Epochs: {len(epoch_df)}")
            print(f"Best Validation Loss: {best_loss:.4f} (Epoch {best_epoch})")
            
            # Find Best Metrics
            if 'Subset Accuracy' in epoch_df.columns:
                best_sub_idx = epoch_df['Subset Accuracy'].idxmax()
                print(f"Best Subset Acc:      {epoch_df.loc[best_sub_idx, 'Subset Accuracy']:.4f} (Epoch {epoch_df.loc[best_sub_idx, 'epoch']})")
                
            if 'Jaccard Score' in epoch_df.columns:
                best_jac_idx = epoch_df['Jaccard Score'].idxmax()
                print(f"Best Jaccard Score:   {epoch_df.loc[best_jac_idx, 'Jaccard Score']:.4f} (Epoch {epoch_df.loc[best_jac_idx, 'epoch']})")
            
            print("\nLast 3 Epochs Average:")
            last_3 = epoch_df.tail(3)
            cols_to_avg = ['train_loss', 'val_loss', 'Subset Accuracy', 'Jaccard Score', 'Hamming Accuracy']
            for col in cols_to_avg:
                if col in last_3.columns:
                    print(f"  {col}: {last_3[col].astype(float).mean():.4f}")
            print("=" * 60)

        except Exception as e:
            print(f"Error processing result file: {e}")
            import traceback
            traceback.print_exc()
            
    else:
        print(f"Error: Result file not found at {result_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot LRTox training curves")
    parser.add_argument(
        '--log-dir', type=str, required=True,
        help='Directory containing training logs (training_result.json, step_logs.csv)'
    )
    parser.add_argument(
        '--save-dir', type=str, default=None,
        help='Directory to save plots (default: same as log-dir)'
    )
    
    args = parser.parse_args()
    
    plot_training_curves(args.log_dir, args.save_dir)
    print("\n✅ All plots generated successfully!")
