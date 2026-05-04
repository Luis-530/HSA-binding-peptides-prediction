#!/usr/bin/env python3
"""11-finetune-esm2.py — ESM-2 微调脚本（HSA 结合肽分类任务）。

微调策略:
  1. Gradual Unfreezing: 先训练分类头，再逐步解锁 ESM-2 浅层
  2. 梯度累积: micro_batch=4, accum=8 → effective_batch=32
  3. Mixed Precision (FP16): 加速 + 降低显存
  4. Cosine LR Schedule + Warmup
  5. Early Stopping: 基于 val AUROC
  6. MMseqs2 肽序列聚类划分（与基线一致）

任务: (receptor_seq, peptide_seq) → 二分类（HSA 特异性结合 / 非结合）
  - 正样本: hsa_binding_peptides.csv 中的 171 条
  - 负样本: fold 内打乱正样本肽序列

指标: AUROC, AUPR, Accuracy, Precision, Recall, F1

运行:
  python 11-finetune-esm2.py

输出:
  eval_results/finetuned_esm2_metrics.json
  eval_results/finetuned_esm2_cv_folds.png
  eval_results/finetuned_esm2_curves.png
  models/esm2_650m_finetuned/  (每 fold 最佳权重)
"""
import csv, json, math, os, random, shutil, subprocess, sys, tempfile, time
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, precision_recall_curve,
)
from sklearn.model_selection import KFold, StratifiedKFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from typing import List, Dict
# ========== 路径配置 ==========
BASE      = Path(".")
DATA_DIR  = BASE / "hsa_data" / "dataset"
MODEL_DIR = BASE / "models" / "esm2_650m"
OUT_DIR   = BASE / "eval_results"; OUT_DIR.mkdir(exist_ok=True)
CKPT_DIR  = BASE / "models" / "esm2_650m_finetuned"; CKPT_DIR.mkdir(parents=True, exist_ok=True)
MMSEQS_BIN = r"C:\mmseqs\mmseqs.bat"

# ========== 随机种子 ==========
SEED = 42

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(SEED)

# ========== 超参数 ==========
SEQ_MAX_LEN          = 1024
HIDDEN_DIM            = 1280       # ESM-2 650M
LR_HEAD               = 1e-2       # 分类头学习率
LR_ENCODER            = 5e-6        # ESM-2 学习率
WEIGHT_DECAY          = 0.01
WARMUP_RATIO          = 0.1         # warmup 占比
N_EPOCHS_HEAD         = 10          # 第一阶段: 仅训练分类头
N_EPOCHS_UNFREEZE     = 20          # 第二阶段: 解冻微调
UNFREEZE_EVERY        = 5           # 每 N_EPOCHS 解冻一层
MICRO_BATCH_SIZE      = 4
GRAD_ACCUM_STEPS      = 8           # effective_batch = 4×8 = 32
N_FOLDS               = 5
EARLY_STOP_PATIENCE   = 5
CLIP_GRAD             = 1.0
USE_AMP               = True        # 混合精度

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[设备] {DEVICE}")
print(f"[配置] micro_batch={MICRO_BATCH_SIZE}  accum={GRAD_ACCUM_STEPS}  "
      f"eff_batch={MICRO_BATCH_SIZE*GRAD_ACCUM_STEPS}")


# ========== 1. 数据加载（与基线一致） ==========

def load_hsa_binding() -> List[dict]:
    rows = []
    with open(DATA_DIR / "hsa_binding_peptides.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "receptor_seq": r["receptor_seq"],
                "peptide_seq":  r["peptide_seq"],
                "pdb_id":       r["pdb_id"],
                "source":       r.get("source", "unknown"),
            })
    return rows


def load_negative_candidates() -> List[str]:
    candidates, seen = [], set()
    try:
        with open(DATA_DIR / "pepbdb_clean.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rec = r["receptor_seq"]
                if any(m in rec for m in [
                    "RHPYFYAPELLFFAK", "LVRYTKKVPQVSTPTL", "CCKHPEAK",
                ]):
                    continue
                pep = r["peptide_seq"]
                if pep and pep not in seen:
                    seen.add(pep); candidates.append(pep)
    except FileNotFoundError:
        pass
    return candidates


# ========== 2. MMseqs2 聚类 ==========

def cluster_peptides(peptide_seqs: List[str], min_id: float = 0.40) -> List[int]:
    tmp = Path(tempfile.mkdtemp(prefix="mmseqs_pep_"))
    fasta = tmp / "peptides.fasta"
    db    = tmp / "pep_db"
    clust = tmp / "pep_clust"

    with open(fasta, "w", encoding="utf-8") as f:
        for i, seq in enumerate(peptide_seqs):
            f.write(f">pep_{i}\n{seq}\n")

    cmd = [MMSEQS_BIN, "easy-cluster",
           str(fasta), str(db), str(clust),
           "--min-seq-id", str(min_id), "-s", "5",
           "--cov-mode", "1", "--cluster-mode", "1"]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=60)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        return list(range(len(peptide_seqs)))

    tsv_candidates = [
        clust / "clust_cluster.tsv",
        clust / "cluster.tsv",
    ]
    cluster_tsv = next((p for p in tsv_candidates if p.exists()), None)
    if cluster_tsv is None:
        shutil.rmtree(tmp, ignore_errors=True)
        return list(range(len(peptide_seqs)))

    label_map = {}
    with open(cluster_tsv, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            rep = parts[0].replace("pep_", "")
            members = [m.replace("pep_", "") for m in parts[1:]]
            try:
                rep_idx = int(rep)
                for m in members:
                    label_map[int(m)] = rep_idx
            except ValueError:
                pass

    for i in range(len(peptide_seqs)):
        label_map.setdefault(i, i)

    shutil.rmtree(tmp, ignore_errors=True)
    return [label_map[i] for i in range(len(peptide_seqs))]


# ========== 3. 负样本生成 ==========

def generate_negatives_for_fold(pos_in_fold, neg_candidates, all_pos_seqs, n_neg):
    negs, hsa_rec = [], pos_in_fold[0]["receptor_seq"]

    if neg_candidates:
        pool = neg_candidates.copy()
        random.shuffle(pool)
        for pep in pool:
            if len(negs) >= n_neg:
                break
            if 2 <= len(pep) <= 50:
                negs.append({
                    "receptor_seq": hsa_rec, "peptide_seq": pep,
                    "pdb_id": "neg_pepbdb", "source": "random_pairing_pepbdb",
                })

    if len(negs) < n_neg:
        needed = n_neg - len(negs)
        pos_peps = [p["peptide_seq"] for p in pos_in_fold]
        for _ in range(20):
            shuffled = pos_peps.copy()
            random.shuffle(shuffled)
            for seq in shuffled:
                if len(negs) >= n_neg:
                    break
                if seq not in all_pos_seqs:
                    negs.append({
                        "receptor_seq": hsa_rec, "peptide_seq": seq,
                        "pdb_id": "neg_shuffle", "source": "shuffled_peptide",
                    })

    if len(negs) < n_neg:
        print(f"    [!] 仅生成 {len(negs)}/{n_neg} 条负样本")
    return negs


# ========== 4. Tokenizer & Dataset ==========

class PairTokenizer:
    """将 (receptor_seq, peptide_seq) 转换为 token ids。"""

    def __init__(self, model_dir: Path):
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.pad_token = self.tokenizer.pad_token or "<pad>"

    def encode(self, receptor_seq: str, peptide_seq: str, max_len: int = SEQ_MAX_LEN):
        """返回 token ids + attention mask。"""
        combined = f"{receptor_seq}{self.pad_token}{peptide_seq}"
        enc = self.tokenizer(
            combined,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=max_len,
            add_special_tokens=True,
        )
        return (
            enc["input_ids"].squeeze(0),
            enc["attention_mask"].squeeze(0),
        )


class BindingDataset(torch.utils.data.Dataset):
    def __init__(self, pairs, tokenizer, label: int = None):
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.default_label = label

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        p = self.pairs[idx]
        ids, mask = self.tokenizer.encode(p["receptor_seq"], p["peptide_seq"])
        label = self.default_label if self.default_label is not None else int(p.get("_label", 0))
        return ids, mask, label


def collate_fn(batch):
    ids_batch  = torch.stack([b[0] for b in batch])
    mask_batch = torch.stack([b[1] for b in batch])
    labels     = torch.tensor([b[2] for b in batch], dtype=torch.float32)
    return ids_batch, mask_batch, labels


# ========== 5. 模型: ESM-2 + 分类头 ==========

class ESM2BindingClassifier(nn.Module):
    """ESM-2 (可选冻结) + 分类头。

    分类策略: [CLS] 表征 + mean-pool 表征 → concat → 分类头
    """

    def __init__(self, model_dir: Path, freeze_encoder: bool = True):
        from transformers import AutoModel, AutoTokenizer
        super().__init__()

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.esm = AutoModel.from_pretrained(str(model_dir))
        hidden = self.esm.config.hidden_size  # 1280

        # 分类头: [CLS] + mean-pool → concat → MLP
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, 1),
        )

        if freeze_encoder:
            self.freeze_encoder()

    def freeze_encoder(self):
        for p in self.esm.parameters():
            p.requires_grad = False

    def unfreeze_last_k_layers(self, k: int):
        """逐步解锁最后 k 层 transformer。"""
        encoder = self.esm.encoder.layer
        total = len(encoder)
        for i in range(total - k, total):
            for p in encoder[i].parameters():
                p.requires_grad = True

    def forward(self, input_ids, attention_mask):
        # ESM-2 前向
        out = self.esm(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        last_hidden = out.hidden_states[-1]   # (B, L, 1280)

        # [CLS] token
        cls_vec = last_hidden[:, 0, :]          # (B, 1280)

        # mean-pool (masked)
        mask_expanded = attention_mask.unsqueeze(-1).float()
        mean_vec = (last_hidden * mask_expanded).sum(1) / mask_expanded.sum(1).clamp(min=1)

        # concat [CLS] + mean
        combined = torch.cat([cls_vec, mean_vec], dim=-1)   # (B, 2560)

        logits = self.head(combined).squeeze(-1)  # (B,)
        return logits


# ========== 6. 训练工具 ==========

def get_scheduler(optimizer, total_steps: int, warmup_steps: int):
    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps)
    cosine = CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=1e-7)
    return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (np.array(y_prob) >= threshold).astype(int)
    return {
        "auroc":      float(roc_auc_score(y_true, y_prob)),
        "aupr":       float(average_precision_score(y_true, y_prob)),
        "accuracy":    float(accuracy_score(y_true, y_pred)),
        "precision":   float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":      float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":          float(f1_score(y_true, y_pred, zero_division=0)),
    }


def train_epoch(model, loader, optimizer, scheduler, scaler, device, grad_accum, clip_grad):
    model.train()
    total_loss, n_samples, n_batches = 0.0, 0, 0
    optimizer.zero_grad()

    for step, (ids, mask, labels) in enumerate(loader):
        ids    = ids.to(device)
        mask   = mask.to(device)
        labels = labels.to(device)

        with autocast('cuda', enabled=USE_AMP, dtype=torch.float16):
            logits = model(ids, mask)
            loss   = nn.functional.binary_cross_entropy_with_logits(logits, labels)
            loss   = loss / grad_accum

        scaler.scale(loss).backward()

        if (step + 1) % grad_accum == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * grad_accum * labels.size(0)
        n_samples  += labels.size(0)
        n_batches  += 1

    return total_loss / n_samples


@torch.no_grad()
def eval_model(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []

    for ids, mask, labels in loader:
        ids    = ids.to(device)
        mask   = mask.to(device)

        with autocast('cuda', enabled=USE_AMP, dtype=torch.float16):
            logits = model(ids, mask)

        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.extend(probs.tolist())
        all_labels.extend(labels.numpy().tolist())

    return np.array(all_labels), np.array(all_probs)


def fineune_one_fold(
    pos_train, neg_train, pos_val, neg_val,
    fold_idx, tokenizer,
    best_ckpt_dir: Path,
):
    """对一个 fold 进行两阶段微调: 阶段1(分类头) → 阶段2(逐步解冻)。"""
    print(f"\n{'='*50}")
    print(f"Fold {fold_idx}  train={len(pos_train)}+{len(neg_train)}  val={len(pos_val)}+{len(neg_val)}")

    # 构造数据集
    for i, p in enumerate(neg_train): p["_label"] = 0
    for i, p in enumerate(pos_train): p["_label"] = 1
    for i, p in enumerate(neg_val):   p["_label"] = 0
    for i, p in enumerate(pos_val):   p["_label"] = 1

    train_pairs = pos_train + neg_train
    val_pairs   = pos_val   + neg_val

    train_ds = BindingDataset(train_pairs, tokenizer)
    val_ds   = BindingDataset(val_pairs,   tokenizer)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=MICRO_BATCH_SIZE,
        shuffle=True, collate_fn=collate_fn, num_workers=0, drop_last=False,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=MICRO_BATCH_SIZE * 2,
        shuffle=False, collate_fn=collate_fn, num_workers=0,
    )

    # 模型
    model = ESM2BindingClassifier(MODEL_DIR, freeze_encoder=True)
    model = model.to(DEVICE)

    n_total_params = sum(p.numel() for p in model.parameters())
    n_trainable    = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  总参数量: {n_total_params/1e6:.1f}M  可训练: {n_trainable/1e6:.1f}M")

    scaler    = GradScaler(enabled=USE_AMP)
    best_val_auroc = 0.0
    no_improve    = 0
    history       = []

    # ========== 阶段1: 仅训练分类头 ==========
    print(f"\n  [阶段1] 仅训练分类头  ({N_EPOCHS_HEAD} epochs)")
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR_HEAD, weight_decay=WEIGHT_DECAY,
    )
    total_steps = len(train_loader) // GRAD_ACCUM_STEPS * N_EPOCHS_HEAD
    warmup_steps = max(1, int(total_steps * WARMUP_RATIO))
    scheduler = get_scheduler(optimizer, total_steps, warmup_steps)

    for epoch in range(N_EPOCHS_HEAD):
        t0 = time.time()
        loss = train_epoch(model, train_loader, optimizer, scheduler, scaler,
                           DEVICE, GRAD_ACCUM_STEPS, CLIP_GRAD)
        y_true, y_prob = eval_model(model, val_loader, DEVICE)
        metrics = compute_metrics(y_true, y_prob)
        elapsed = time.time() - t0
        print(f"    Epoch {epoch+1}/{N_EPOCHS_HEAD}  loss={loss:.4f}  "
              f"AUROC={metrics['auroc']:.4f}  AUPR={metrics['aupr']:.4f}  "
              f"F1={metrics['f1']:.4f}  ({elapsed:.0f}s)")

        if metrics["auroc"] > best_val_auroc:
            best_val_auroc = metrics["auroc"]
            no_improve     = 0
            torch.save(model.state_dict(), best_ckpt_dir / f"fold{fold_idx}_best.pt")
        else:
            no_improve += 1

        history.append({"epoch": epoch+1, "phase": 1, **metrics})

        if no_improve >= EARLY_STOP_PATIENCE:
            print(f"    [早停] 阶段1 在 epoch {epoch+1} 停止")
            break

    # ========== 阶段2: 逐步解冻 + 微调 ==========
    print(f"\n  [阶段2] 逐步解冻 ESM-2  ({N_EPOCHS_UNFREEZE} epochs)")
    # 重置 optimizer + scheduler
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR_ENCODER, weight_decay=WEIGHT_DECAY,
    )
    total_steps = len(train_loader) // GRAD_ACCUM_STEPS * N_EPOCHS_UNFREEZE
    warmup_steps = max(1, int(total_steps * WARMUP_RATIO))
    scheduler = get_scheduler(optimizer, total_steps, warmup_steps)

    n_encoder_layers = len(model.esm.encoder.layer)  # 33
    n_unfrozen       = 0

    for epoch in range(N_EPOCHS_UNFREEZE):
        # 每 UNFREEZE_EVERY 个 epoch 解冻一层
        if epoch > 0 and epoch % UNFREEZE_EVERY == 0:
            n_unfrozen = min(n_unfrozen + 1, n_encoder_layers)
            model.unfreeze_last_k_layers(n_unfrozen)
            # 重新构建 optimizer（包含新解冻的参数）
            optimizer = AdamW(
                [p for p in model.parameters() if p.requires_grad],
                lr=LR_ENCODER * (0.5 ** (n_unfrozen - 1)), weight_decay=WEIGHT_DECAY,
            )
            total_steps2 = len(train_loader) // GRAD_ACCUM_STEPS * (N_EPOCHS_UNFREEZE - epoch)
            warmup2 = max(1, int(total_steps2 * WARMUP_RATIO))
            scheduler = get_scheduler(optimizer, total_steps2, warmup2)
            n_now = sum(1 for p in model.parameters() if p.requires_grad)
            print(f"    [解冻] epoch {epoch+1} 解冻 {n_unfrozen} 层  可训练参数量: {n_now/1e6:.1f}M")

        t0 = time.time()
        loss = train_epoch(model, train_loader, optimizer, scheduler, scaler,
                           DEVICE, GRAD_ACCUM_STEPS, CLIP_GRAD)
        y_true, y_prob = eval_model(model, val_loader, DEVICE)
        metrics = compute_metrics(y_true, y_prob)
        elapsed = time.time() - t0
        print(f"    Epoch {epoch+1}/{N_EPOCHS_UNFREEZE}  loss={loss:.4f}  "
              f"AUROC={metrics['auroc']:.4f}  AUPR={metrics['aupr']:.4f}  "
              f"F1={metrics['f1']:.4f}  ({elapsed:.0f}s)")

        if metrics["auroc"] > best_val_auroc:
            best_val_auroc = metrics["auroc"]
            no_improve     = 0
            torch.save(model.state_dict(), best_ckpt_dir / f"fold{fold_idx}_best.pt")
        else:
            no_improve += 1

        history.append({"epoch": epoch+1, "phase": 2, **metrics})

        if no_improve >= EARLY_STOP_PATIENCE:
            print(f"    [早停] 阶段2 在 epoch {epoch+1} 停止")
            break

    # 加载最佳权重，验证最终指标
    model.load_state_dict(torch.load(best_ckpt_dir / f"fold{fold_idx}_best.pt", weights_only=True))
    y_true, y_prob = eval_model(model, val_loader, DEVICE)
    final_metrics = compute_metrics(y_true, y_prob)
    print(f"  [最佳] val AUROC={final_metrics['auroc']:.4f}  AUPR={final_metrics['aupr']:.4f}")

    # 保存 y_true, y_prob 用于后续聚合分析
    np.savez(best_ckpt_dir / f"fold{fold_idx}_val_predictions.npz",
             y_true=y_true, y_prob=y_prob)

    del model
    torch.cuda.empty_cache()

    return final_metrics, history, y_true, y_prob


# ========== 7. 绘图 ==========

def plot_cv_comparison(baseline_metrics: dict, finetuned_metrics: dict, out_prefix: str):
    keys = ["auroc", "aupr", "accuracy", "precision", "recall", "f1"]
    labels = ["Baseline\n(frozen)", "Fine-tuned\n(esm2_650m)"]

    x = np.arange(len(keys))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 5))
    bvals = [baseline_metrics[k] for k in keys]
    fvals = [finetuned_metrics[k] for k in keys]
    berrs = [baseline_metrics.get(k+"_std", 0) for k in keys]
    ferrs = [finetuned_metrics.get(k+"_std", 0) for k in keys]

    ax.bar(x - width/2, bvals, width, yerr=berrs, label=labels[0], color="steelblue", alpha=0.8, capsize=3)
    ax.bar(x + width/2, fvals, width, yerr=ferrs, label=labels[1], color="darkorange", alpha=0.8, capsize=3)

    ax.set_ylabel("Score"); ax.set_xticks(x)
    ax.set_xticklabels([k.upper() for k in keys], rotation=0)
    ax.set_title("Baseline vs Fine-tuned ESM-2 (5-fold CV)")
    ax.legend(); ax.set_ylim(0.5, 1.05); ax.grid(axis="y", alpha=0.3)
    for i, (bv, fv) in enumerate(zip(bvals, fvals)):
        ax.text(i - width/2, bv + 0.01, f"{bv:.3f}", ha="center", fontsize=8)
        ax.text(i + width/2, fv + 0.01, f"{fv:.3f}", ha="center", fontsize=8)
    fig.savefig(f"{out_prefix}_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[保存] {out_prefix}_comparison.png")


def plot_curves(y_true, y_prob, out_prefix):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    auroc = roc_auc_score(y_true, y_prob)
    axes[0].plot(fpr, tpr, lw=2, label=f"Fine-tuned (AUROC={auroc:.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color="gray", lw=1, label="Random")
    axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
    axes[0].set_title("ROC Curve"); axes[0].legend(); axes[0].grid(alpha=0.3)

    aupr = average_precision_score(y_true, y_prob)
    axes[1].plot(rec, prec, lw=2, label=f"Fine-tuned (AUPR={aupr:.3f})")
    axes[1].axhline(y_true.mean(), linestyle="--", color="gray", lw=1, label="Random")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("PR Curve"); axes[1].legend(); axes[1].grid(alpha=0.3)

    fig.savefig(f"{out_prefix}_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ========== 8. 主流程 ==========

def main():
    t_start = time.time()

    # --- 加载数据 ---
    positives = load_hsa_binding()
    print(f"[数据] HSA 结合肽: {len(positives)} 条")
    all_pos_seqs = set(p["peptide_seq"] for p in positives)
    neg_candidates = load_negative_candidates()
    print(f"[数据] 负样本候选: {len(neg_candidates)} 条")

    # --- 聚类划分 ---
    print(f"\n=== MMseqs2 聚类划分 ===")
    peptide_seqs = [p["peptide_seq"] for p in positives]
    cluster_labels = cluster_peptides(peptide_seqs, min_id=0.40)
    n_clusters = len(set(cluster_labels))
    print(f"[聚类] {n_clusters} 个簇 / {len(positives)} 条样本")

    # 初始化 tokenizer（全局）
    from transformers import AutoTokenizer
    tokenizer_global = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    pad_token = tokenizer_global.pad_token or "<pad>"
    class PairTokenizerSimple:
        def encode(self, r, p):
            combined = f"{r}{pad_token}{p}"
            enc = tokenizer_global(
                combined, return_tensors="pt", padding="max_length",
                truncation=True, max_length=SEQ_MAX_LEN, add_special_tokens=True,
            )
            return enc["input_ids"].squeeze(0), enc["attention_mask"].squeeze(0)
    pair_tokenizer = PairTokenizerSimple()

    # --- 5-fold CV ---
    from sklearn.model_selection import KFold
    n_unique_clusters = len(set(cluster_labels))
    cluster_counter = Counter(cluster_labels)
    min_cluster_size = min(cluster_counter.values())
    pseudo_y = None
    use_stratify = min_cluster_size >= N_FOLDS

    if not use_stratify:
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        print(f"[信息] 使用普通 KFold (最小簇={min_cluster_size})")
    else:
        unique_cluster_list = sorted(set(cluster_labels))
        cluster_to_label = {c: i for i, c in enumerate(unique_cluster_list)}
        pseudo_y = np.array([cluster_to_label[c] for c in cluster_labels])
        kf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        print(f"[信息] 使用 Stratified Cluster CV")

    fold_results, all_test_y_true, all_test_y_prob = [], [], []
    keys = ["auroc", "aupr", "accuracy", "precision", "recall", "f1"]

    for fold_idx, (train_idx, test_idx) in enumerate(
            kf.split(positives, pseudo_y) if use_stratify
            else kf.split(positives), 1):

        pos_train = [positives[i] for i in train_idx]
        pos_val   = [positives[i] for i in test_idx]

        neg_train = generate_negatives_for_fold(pos_train, neg_candidates, all_pos_seqs, len(pos_train))
        neg_val   = generate_negatives_for_fold(pos_val,   neg_candidates, all_pos_seqs, len(pos_val))

        best_dir = CKPT_DIR / f"fold{fold_idx}"
        best_dir.mkdir(parents=True, exist_ok=True)

        metrics, _, y_true, y_prob = fineune_one_fold(
            pos_train, neg_train, pos_val, neg_val,
            fold_idx, pair_tokenizer, best_dir,
        )
        fold_results.append(metrics)

        # 直接使用 fineune_one_fold 返回的 y_true, y_prob 进行聚合
        all_test_y_true.extend(y_true.tolist())
        all_test_y_prob.extend(y_prob.tolist())

    # --- 汇总 ---
    all_test_y_true = np.array(all_test_y_true)
    all_test_y_prob = np.array(all_test_y_prob)

    print(f"\n{'='*50}")
    print("=== 微调 5-Fold CV 汇总 ===")
    for key in keys:
        vals = [r[key] for r in fold_results]
        print(f"  {key:12s}: {np.mean(vals):.4f} ± {np.std(vals):.4f}  "
              f"(min={np.min(vals):.4f}  max={np.max(vals):.4f})")

    agg_metrics = compute_metrics(all_test_y_true, all_test_y_prob)
    print(f"\n聚合 test ({len(all_test_y_true)} 样本):")
    for k, v in agg_metrics.items():
        print(f"  {k:12s}: {v:.4f}")

    # --- 保存 ---
    out_prefix = str(OUT_DIR / "finetuned_esm2")
    results = {
        "description": "Fine-tuned ESM-2 650M + Classification head, "
                       "Gradual Unfreezing, 5-fold CV, MMseqs2 clustering",
        "n_folds":       N_FOLDS,
        "n_pos_total":   len(positives),
        "n_neg_candidates": len(neg_candidates),
        "hyperparameters": {
            "lr_head": LR_HEAD, "lr_encoder": LR_ENCODER,
            "n_epochs_head": N_EPOCHS_HEAD, "n_epochs_unfreeze": N_EPOCHS_UNFREEZE,
            "micro_batch": MICRO_BATCH_SIZE, "grad_accum": GRAD_ACCUM_STEPS,
            "effective_batch": MICRO_BATCH_SIZE * GRAD_ACCUM_STEPS,
            "warmup_ratio": WARMUP_RATIO,
            "early_stop_patience": EARLY_STOP_PATIENCE,
            "clip_grad": CLIP_GRAD,
        },
        "fold_metrics": fold_results,
        "cv_summary": {key: {
            "mean": float(np.mean([r[key] for r in fold_results])),
            "std":  float(np.std([r[key] for r in fold_results])),
            "min":  float(np.min([r[key] for r in fold_results])),
            "max":  float(np.max([r[key] for r in fold_results])),
        } for key in keys},
        "aggregated_test_metrics": agg_metrics,
    }
    with open(f"{out_prefix}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[保存] {out_prefix}_metrics.json")

    # --- 绘图 ---
    # 加载基线对比
    baseline_path = OUT_DIR / "baseline_esm2_no_finetune_metrics.json"
    if baseline_path.exists():
        with open(baseline_path, encoding="utf-8") as f:
            bm = json.load(f)
        b_cv = bm.get("cv_summary", {})
        ft_cv = results["cv_summary"]
        baseline_for_plot = {k: b_cv[k]["mean"] for k in keys}
        baseline_for_plot.update({k+"_std": b_cv[k]["std"] for k in keys})
        finetuned_for_plot = {k: ft_cv[k]["mean"] for k in keys}
        finetuned_for_plot.update({k+"_std": ft_cv[k]["std"] for k in keys})
        plot_cv_comparison(baseline_for_plot, finetuned_for_plot, out_prefix)

    plot_curves(all_test_y_true, all_test_y_prob, out_prefix)

    total_time = time.time() - t_start
    print(f"\n总计耗时: {total_time/60:.1f} min")


if __name__ == "__main__":
    main()
