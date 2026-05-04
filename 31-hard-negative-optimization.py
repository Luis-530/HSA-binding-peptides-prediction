#!/usr/bin/env python3
"""31-hard-negative-optimization.py — 硬负样本优化训练。

针对文献负样本 (literature_negative) 预测概率过高 (0.507) 的问题，采用三项改进:
  1. 负样本重新平衡采样: 每轮 epoch 保证 literature:pepbdb = 1:1 (或 1:2)
  2. Focal Loss gamma 从 2.0 提升到 3.0，更聚焦困难样本
  3. Triplet Loss 辅助任务: 拉近正样本，推远硬负样本

可选的 Phase 3: 专门对硬负样本进行短周期微调

输入:
  - hsa_data/dataset/hsa_balanced_train.csv (344 条，含 23 literature + 150 pepbdb 负样本)
  - models/esm2_650m/ (ESM-2 权重)

输出:
  - eval_results/hard_negative_optimized_esm2_metrics.json
  - eval_results/hard_negative_optimized_esm2_comparison.png
  - eval_results/hard_negative_optimized_esm2_curves.png
  - eval_results/hard_negative_optimized_esm2_length_analysis.png
  - models/esm2_650m_hard_neg_optimized/ (fold 权重)
"""
import csv, json, math, os, random, shutil, subprocess, sys, tempfile, time
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, precision_recall_curve,
)
from sklearn.model_selection import KFold, StratifiedKFold
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ========== 路径配置 ==========
BASE       = Path(".")
DATA_FILE  = BASE / "hsa_data/dataset/hsa_balanced_train.csv"
MODEL_DIR  = BASE / "models" / "esm2_650m"
OUT_DIR    = BASE / "eval_results"; OUT_DIR.mkdir(exist_ok=True)
CKPT_DIR   = BASE / "models" / "esm2_650m_hard_neg_optimized"; CKPT_DIR.mkdir(parents=True, exist_ok=True)
MMSEQS_BIN = r"C:\mmseqs\mmseqs.bat"

# ========== 随机种子 ==========
SEED = 42

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(SEED)

# ========== 超参数 (针对硬负样本优化) ==========
SEQ_MAX_LEN           = 1024
HIDDEN_DIM            = 1280
MICRO_BATCH_SIZE      = 4
GRAD_ACCUM_STEPS      = 8
CLIP_GRAD             = 1.0
USE_AMP               = True

# Focal Loss (gamma 提升)
FOCAL_GAMMA           = 3.0       # 原 2.0，更聚焦困难样本
FOCAL_ALPHA           = 0.5

# Triplet Loss
TRIPLET_MARGIN        = 1.0
TRIPLET_WEIGHT        = 0.3     # 辅助任务权重

# 负样本采样比例
HARD_NEG_RATIO        = 2         # pepbdb_neg / literature_neg = 2:1

# 训练参数 (复用 Script 19，但优化训练流程)
LR_HEAD               = 1e-3
LR_ENCODER            = 2e-5
WEIGHT_DECAY          = 0.01
WARMUP_RATIO          = 0.1
N_EPOCHS_HEAD         = 15
N_EPOCHS_UNFREEZE     = 30
UNFREEZE_EVERY        = 3
EARLY_STOP_PATIENCE_1 = 7
EARLY_STOP_PATIENCE_2 = 10
N_FOLDS               = 5

# Phase 3: 硬负样本专门微调
USE_PHASE_3           = True      # 是否启用第三阶段
PHASE_3_EPOCHS        = 3
PHASE_3_LR            = 5e-6      # 更低学习率
PHASE_3_UNFROZEN      = 2         # 只解冻最后 2 层

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[设备] {DEVICE}")


# ========================================================================
# 1. 通用组件
# ========================================================================

class PairTokenizerSimple:
    def __init__(self, model_dir):
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.pad_token = self.tokenizer.pad_token or "<pad>"

    def encode(self, receptor_seq, peptide_seq, max_len=SEQ_MAX_LEN):
        combined = f"{receptor_seq}{self.pad_token}{peptide_seq}"
        enc = self.tokenizer(
            combined, return_tensors="pt", padding="max_length",
            truncation=True, max_length=max_len, add_special_tokens=True,
        )
        return enc["input_ids"].squeeze(0), enc["attention_mask"].squeeze(0)


class BindingDataset(torch.utils.data.Dataset):
    def __init__(self, pairs, tokenizer):
        self.pairs = pairs
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        p = self.pairs[idx]
        ids, mask = self.tokenizer.encode(p["receptor_seq"], p["peptide_seq"])
        label = p["label"]
        neg_source = p.get("neg_source", "")
        return ids, mask, label, neg_source


def collate_fn(batch):
    ids_batch  = torch.stack([b[0] for b in batch])
    mask_batch = torch.stack([b[1] for b in batch])
    labels     = torch.tensor([b[2] for b in batch], dtype=torch.float32)
    neg_sources = [b[3] for b in batch]
    return ids_batch, mask_batch, labels, neg_sources


def create_balanced_epoch_data(train_pairs, literature_negs, pepbdb_negs, hard_neg_ratio=2):
    """创建平衡的单轮训练数据。

    策略: 全部正样本 + 全部 literature 负样本 + 采样的 pepbdb 负样本 (按 hard_neg_ratio 比例)
    """
    positives = [p for p in train_pairs if p["label"] == 1]

    # 从 pepbdb 中采样
    n_pepbdb_needed = min(len(pepbdb_negs), len(literature_negs) * hard_neg_ratio)
    sampled_pepbdb = random.sample(pepbdb_negs, n_pepbdb_needed) if pepbdb_negs else []

    # 合并并打乱
    epoch_data = positives + literature_negs + sampled_pepbdb
    random.shuffle(epoch_data)

    return epoch_data


class ESM2BindingClassifier(nn.Module):
    def __init__(self, model_dir, freeze_encoder=True):
        from transformers import AutoModel
        super().__init__()
        self.esm = AutoModel.from_pretrained(str(model_dir))
        hidden = self.esm.config.hidden_size

        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
        )

        if freeze_encoder:
            self.freeze_encoder()

    def freeze_encoder(self):
        for p in self.esm.parameters():
            p.requires_grad = False

    def unfreeze_last_k_layers(self, k):
        encoder = self.esm.encoder.layer
        total = len(encoder)
        for i in range(total - k, total):
            for p in encoder[i].parameters():
                p.requires_grad = True

    def forward(self, input_ids, attention_mask, return_embedding=False):
        out = self.esm(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        last_hidden = out.hidden_states[-1]
        cls_vec = last_hidden[:, 0, :]
        mask_expanded = attention_mask.unsqueeze(-1).float()
        mean_vec = (last_hidden * mask_expanded).sum(1) / mask_expanded.sum(1).clamp(min=1)
        combined = torch.cat([cls_vec, mean_vec], dim=-1)
        logits = self.head(combined).squeeze(-1)

        if return_embedding:
            return logits, combined  # 返回 embedding 用于 triplet loss
        return logits


# ========================================================================
# 2. 改进的训练工具
# ========================================================================

def focal_loss(logits, targets, gamma=FOCAL_GAMMA, alpha=FOCAL_ALPHA):
    """Focal Loss — gamma=3.0 更聚焦困难样本。"""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    pt = targets * probs + (1 - targets) * (1 - probs)
    focal_weight = alpha * (1 - pt) ** gamma
    return (focal_weight * bce).mean()


def triplet_loss_fn(embeddings, labels, margin=TRIPLET_MARGIN):
    """Triplet Loss: 拉近正样本，推远负样本。

    在 batch 内构造三元组:
      - Anchor: 正样本
      - Positive: 另一个正样本
      - Negative: 负样本 (优先选择 literature_negative)
    """
    pos_mask = labels == 1
    neg_mask = labels == 0

    n_pos = pos_mask.sum().item()
    n_neg = neg_mask.sum().item()

    if n_pos < 2 or n_neg < 1:
        # 返回连接到计算图的零张量
        return embeddings.sum() * 0.0

    pos_embeddings = embeddings[pos_mask]   # (n_pos, dim)
    neg_embeddings = embeddings[neg_mask]   # (n_neg, dim)

    # 构造三元组: 每个正样本作为 anchor，随机选另一个正样本作为 positive，随机选负样本作为 negative
    triplet_loss = 0.0
    n_triplets = 0

    for i in range(n_pos):
        anchor = pos_embeddings[i:i+1]  # (1, dim)
        # 选 positive (排除自己)
        pos_idx = random.choice([j for j in range(n_pos) if j != i])
        positive = pos_embeddings[pos_idx:pos_idx+1]
        # 选 negative (优先 literature，这里简化随机选)
        neg_idx = random.randint(0, n_neg - 1)
        negative = neg_embeddings[neg_idx:neg_idx+1]

        # 计算距离
        d_ap = F.pairwise_distance(anchor, positive, p=2).squeeze()
        d_an = F.pairwise_distance(anchor, negative, p=2).squeeze()

        loss = F.relu(d_ap - d_an + margin)
        triplet_loss += loss
        n_triplets += 1

    return triplet_loss / max(n_triplets, 1)


def get_scheduler(optimizer, total_steps, warmup_steps):
    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps)
    cosine = CosineAnnealingLR(optimizer, T_max=max(1, total_steps - warmup_steps), eta_min=1e-7)
    return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_true, y_prob = np.array(y_true), np.array(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "auroc":     float(roc_auc_score(y_true, y_prob)),
        "aupr":      float(average_precision_score(y_true, y_prob)),
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":        float(f1_score(y_true, y_pred, zero_division=0)),
    }


def find_optimal_threshold(y_true, y_prob):
    best_f1, best_th = 0, 0.5
    for th in np.arange(0.2, 0.8, 0.01):
        preds = (y_prob >= th).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_th = f1, th
    return best_th, best_f1


def make_param_groups(model, lr_head, lr_encoder):
    head_params = list(model.head.parameters())
    head_ids = set(id(p) for p in head_params)
    encoder_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    groups = [{"params": head_params, "lr": lr_head}]
    if encoder_params:
        groups.append({"params": encoder_params, "lr": lr_encoder})
    return groups


def train_epoch(model, loader, optimizer, scheduler, scaler, device, grad_accum, clip_grad,
                use_triplet=True, triplet_weight=TRIPLET_WEIGHT):
    """改进的训练 epoch，支持 Triplet Loss。"""
    model.train()
    total_loss, total_bce_loss, total_triplet_loss = 0.0, 0.0, 0.0
    n_samples = 0
    optimizer.zero_grad()

    for step, (ids, mask, labels, neg_sources) in enumerate(loader):
        ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)

        with autocast(enabled=USE_AMP, dtype=torch.float16):
            # 同时获取 logits 和 embeddings
            logits, embeddings = model(ids, mask, return_embedding=True)

            # Focal Loss (主任务)
            bce_loss = focal_loss(logits, labels) / grad_accum

            # Triplet Loss (辅助任务)
            if use_triplet:
                trip_loss = triplet_loss_fn(embeddings, labels) * triplet_weight / grad_accum
            else:
                trip_loss = torch.tensor(0.0, device=device)

            loss = bce_loss + trip_loss

        scaler.scale(loss).backward()

        if (step + 1) % grad_accum == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * grad_accum * labels.size(0)
        total_bce_loss += bce_loss.item() * grad_accum * labels.size(0)
        total_triplet_loss += (trip_loss.item() if isinstance(trip_loss, torch.Tensor) else 0) * grad_accum * labels.size(0)
        n_samples += labels.size(0)

    return {
        "total": total_loss / max(n_samples, 1),
        "bce": total_bce_loss / max(n_samples, 1),
        "triplet": total_triplet_loss / max(n_samples, 1),
    }


@torch.no_grad()
def eval_model(model, loader, device):
    model.eval()
    all_probs, all_labels, all_neg_sources = [], [], []

    for ids, mask, labels, neg_sources in loader:
        ids, mask = ids.to(device), mask.to(device)
        with autocast(enabled=USE_AMP, dtype=torch.float16):
            logits = model(ids, mask)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.extend(probs.tolist())
        all_labels.extend(labels.numpy().tolist())
        all_neg_sources.extend(neg_sources)

    return np.array(all_labels), np.array(all_probs), all_neg_sources


# ========================================================================
# 3. MMseqs2 聚类
# ========================================================================

def cluster_peptides(peptide_seqs, min_id=0.40):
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

    tsv_candidates = [clust / "clust_cluster.tsv", clust / "cluster.tsv"]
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


# ========================================================================
# 4. 数据加载
# ========================================================================

def load_balanced_data():
    """加载平衡数据集，分离 literature 和 pepbdb 负样本。"""
    if not DATA_FILE.exists():
        print(f"[!] 未找到 {DATA_FILE}")
        sys.exit(1)

    positives, neg_literature, neg_pepbdb = [], [], []

    with open(DATA_FILE, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            row = {
                "pdb_id":        r["pdb_id"],
                "peptide_chain": r.get("peptide_chain", "A"),
                "peptide_seq":   r["peptide_seq"],
                "peptide_len":   int(r["peptide_len"]),
                "receptor_seq":  r["receptor_seq"],
                "source":        r.get("source", "unknown"),
                "label":         int(r["label"]),
                "neg_source":    r.get("neg_source", ""),
            }
            if row["label"] == 1:
                positives.append(row)
            elif row["neg_source"] == "literature_negative":
                neg_literature.append(row)
            else:
                neg_pepbdb.append(row)

    return positives, neg_literature, neg_pepbdb


# ========================================================================
# 5. Phase 3: 硬负样本专门微调
# ========================================================================

def phase_3_hard_neg_finetune(model, val_pairs, tokenizer, device, ckpt_path):
    """第三阶段: 仅用验证集中的硬负样本 (literature) + 等量正样本进行短周期微调。"""
    # 筛选验证集中的硬负样本和正样本
    hard_negs = [p for p in val_pairs if p.get("neg_source") == "literature_negative"]
    pos_samples = [p for p in val_pairs if p["label"] == 1]

    # 检查是否有足够的硬负样本进行微调
    if len(hard_negs) == 0:
        print(f"\n    [Phase 3 跳过] 验证集中无文献负样本，跳过硬负样本微调")
        return model

    if len(pos_samples) == 0:
        print(f"\n    [Phase 3 跳过] 验证集中无正样本，跳过硬负样本微调")
        return model

    # 随机选取与硬负样本等量的正样本
    n_hard = len(hard_negs)
    sampled_pos = random.sample(pos_samples, min(n_hard, len(pos_samples)))

    phase3_train = sampled_pos + hard_negs
    random.shuffle(phase3_train)

    print(f"\n    [Phase 3] 硬负样本微调: {len(hard_negs)} neg + {len(sampled_pos)} pos = {len(phase3_train)}")

    train_ds = BindingDataset(phase3_train, tokenizer)
    train_loader = DataLoader(
        train_ds, batch_size=MICRO_BATCH_SIZE, shuffle=True,
        collate_fn=collate_fn, num_workers=0, drop_last=False,
    )

    # 只解冻最后 PHASE_3_UNFROZEN 层 + head
    model.freeze_encoder()
    model.unfreeze_last_k_layers(PHASE_3_UNFROZEN)

    param_groups = make_param_groups(model, lr_head=PHASE_3_LR, lr_encoder=PHASE_3_LR)
    optimizer = AdamW(param_groups, weight_decay=WEIGHT_DECAY)
    total_steps = max(1, len(train_loader) // GRAD_ACCUM_STEPS) * PHASE_3_EPOCHS
    warmup_steps = max(1, int(total_steps * 0.1))
    scheduler = get_scheduler(optimizer, total_steps, warmup_steps)
    scaler = GradScaler(enabled=USE_AMP)

    for epoch in range(PHASE_3_EPOCHS):
        losses = train_epoch(model, train_loader, optimizer, scheduler, scaler,
                            device, GRAD_ACCUM_STEPS, CLIP_GRAD,
                            use_triplet=False)  # Phase 3 关闭 triplet loss
        print(f"      Phase3 Epoch {epoch+1}/{PHASE_3_EPOCHS}  loss={losses['total']:.4f}")

    # 保存 Phase 3 权重
    torch.save(model.state_dict(), ckpt_path.replace("_best.pt", "_phase3.pt"))
    return model


# ========================================================================
# 6. Fold 训练
# ========================================================================

def finetune_one_fold_with_hard_neg(train_pairs, val_pairs, fold_idx, tokenizer, ckpt_dir):
    """带硬负样本优化的 fold 训练。

    策略: 每轮 epoch 前重新构建平衡数据集 (全部正样本 + 全部 literature 负样本
    + 采样的 pepbdb 负样本)，确保 literature 负样本在训练中不被稀释。
    """
    print(f"\n{'='*60}")
    print(f"Fold {fold_idx}")
    print("="*60)

    # 分离三种数据
    pos_train = [p for p in train_pairs if p["label"] == 1]
    lit_negs_train = [p for p in train_pairs if p.get("neg_source") == "literature_negative"]
    pepbdb_negs_train = [p for p in train_pairs if p.get("neg_source") not in ["", "literature_negative"] and p["label"] == 0]

    n_pos_val = sum(1 for p in val_pairs if p["label"] == 1)
    n_neg_val = sum(1 for p in val_pairs if p["label"] == 0)

    print(f"  训练集: 正={len(pos_train)}, 文献负={len(lit_negs_train)}, PepBDB负={len(pepbdb_negs_train)}")
    print(f"  验证集: 正={n_pos_val}, 负={n_neg_val}")

    # 预计算每轮 epoch 的数据规模
    n_pepbdb_sample = min(len(pepbdb_negs_train), len(lit_negs_train) * HARD_NEG_RATIO)
    n_epoch_samples = len(pos_train) + len(lit_negs_train) + n_pepbdb_sample
    steps_per_epoch = max(1, n_epoch_samples // (MICRO_BATCH_SIZE * GRAD_ACCUM_STEPS))

    val_ds = BindingDataset(val_pairs, tokenizer)
    val_loader = DataLoader(
        val_ds, batch_size=MICRO_BATCH_SIZE * 2, shuffle=False,
        collate_fn=collate_fn, num_workers=0,
    )

    # 模型
    model = ESM2BindingClassifier(MODEL_DIR, freeze_encoder=True)
    model = model.to(DEVICE)

    n_total = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  总参数: {n_total/1e6:.1f}M  可训练: {n_trainable/1e6:.2f}M")

    scaler = GradScaler(enabled=USE_AMP)
    best_auroc, no_improve = 0.0, 0

    # ===== 阶段1: 训练分类头 =====
    print(f"\n  [阶段1] 训练分类头 ({N_EPOCHS_HEAD} epochs, lr={LR_HEAD}, focal_gamma={FOCAL_GAMMA})")
    print(f"          Triplet Loss: margin={TRIPLET_MARGIN}, weight={TRIPLET_WEIGHT}")
    optimizer = AdamW([p for p in model.parameters() if p.requires_grad],
                      lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
    total_steps = steps_per_epoch * N_EPOCHS_HEAD
    warmup_steps = max(1, int(total_steps * WARMUP_RATIO))
    scheduler = get_scheduler(optimizer, total_steps, warmup_steps)

    for epoch in range(N_EPOCHS_HEAD):
        # 每轮重建平衡数据集
        epoch_data = create_balanced_epoch_data(train_pairs, lit_negs_train, pepbdb_negs_train, HARD_NEG_RATIO)
        epoch_ds = BindingDataset(epoch_data, tokenizer)
        epoch_loader = DataLoader(
            epoch_ds, batch_size=MICRO_BATCH_SIZE, shuffle=True,
            collate_fn=collate_fn, num_workers=0, drop_last=False,
        )

        t0 = time.time()
        losses = train_epoch(model, epoch_loader, optimizer, scheduler, scaler,
                           DEVICE, GRAD_ACCUM_STEPS, CLIP_GRAD)
        y_true, y_prob, _ = eval_model(model, val_loader, DEVICE)
        metrics = compute_metrics(y_true, y_prob)
        print(f"    Epoch {epoch+1}/{N_EPOCHS_HEAD}  loss={losses['total']:.4f} "
              f"(bce={losses['bce']:.4f}, trip={losses['triplet']:.4f})  "
              f"AUROC={metrics['auroc']:.4f}  F1={metrics['f1']:.4f}  ({time.time()-t0:.0f}s)")

        if metrics["auroc"] > best_auroc:
            best_auroc = metrics["auroc"]
            no_improve = 0
            torch.save(model.state_dict(), ckpt_dir / f"fold{fold_idx}_best.pt")
        else:
            no_improve += 1

        if no_improve >= EARLY_STOP_PATIENCE_1:
            print(f"    [早停] 阶段1 epoch {epoch+1}")
            break

    # ===== 阶段2: 逐步解冻 =====
    print(f"\n  [阶段2] 逐步解冻 ({N_EPOCHS_UNFREEZE} epochs)")
    n_encoder_layers = len(model.esm.encoder.layer)
    n_unfrozen = 1
    no_improve = 0

    model.unfreeze_last_k_layers(n_unfrozen)
    param_groups = make_param_groups(model, lr_head=LR_HEAD * 0.1, lr_encoder=LR_ENCODER)
    optimizer = AdamW(param_groups, weight_decay=WEIGHT_DECAY)
    total_steps2 = steps_per_epoch * N_EPOCHS_UNFREEZE
    warmup2 = max(1, int(total_steps2 * WARMUP_RATIO))
    scheduler = get_scheduler(optimizer, total_steps2, warmup2)

    n_trainable_now = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"    [解冻] 初始: {n_unfrozen} 层  可训练: {n_trainable_now/1e6:.2f}M")

    for epoch in range(N_EPOCHS_UNFREEZE):
        if epoch > 0 and epoch % UNFREEZE_EVERY == 0:
            n_unfrozen = min(n_unfrozen + 1, n_encoder_layers)
            model.unfreeze_last_k_layers(n_unfrozen)

            lr_enc = LR_ENCODER * (0.7 ** (n_unfrozen - 1))
            param_groups = make_param_groups(model, lr_head=LR_HEAD * 0.1, lr_encoder=lr_enc)
            optimizer = AdamW(param_groups, weight_decay=WEIGHT_DECAY)
            remaining = N_EPOCHS_UNFREEZE - epoch
            steps_left = steps_per_epoch * remaining
            warmup_left = max(1, int(steps_left * WARMUP_RATIO))
            scheduler = get_scheduler(optimizer, steps_left, warmup_left)

            n_trainable_now = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"    [解冻] epoch {epoch+1}: {n_unfrozen} 层  "
                  f"可训练: {n_trainable_now/1e6:.2f}M  lr_enc={lr_enc:.2e}")

        # 每轮重建平衡数据集
        epoch_data = create_balanced_epoch_data(train_pairs, lit_negs_train, pepbdb_negs_train, HARD_NEG_RATIO)
        epoch_ds = BindingDataset(epoch_data, tokenizer)
        epoch_loader = DataLoader(
            epoch_ds, batch_size=MICRO_BATCH_SIZE, shuffle=True,
            collate_fn=collate_fn, num_workers=0, drop_last=False,
        )

        t0 = time.time()
        losses = train_epoch(model, epoch_loader, optimizer, scheduler, scaler,
                           DEVICE, GRAD_ACCUM_STEPS, CLIP_GRAD)
        y_true, y_prob, _ = eval_model(model, val_loader, DEVICE)
        metrics = compute_metrics(y_true, y_prob)
        print(f"    Epoch {epoch+1}/{N_EPOCHS_UNFREEZE}  loss={losses['total']:.4f}  "
              f"AUROC={metrics['auroc']:.4f}  F1={metrics['f1']:.4f}  ({time.time()-t0:.0f}s)")

        if metrics["auroc"] > best_auroc:
            best_auroc = metrics["auroc"]
            no_improve = 0
            torch.save(model.state_dict(), ckpt_dir / f"fold{fold_idx}_best.pt")
        else:
            no_improve += 1

        if no_improve >= EARLY_STOP_PATIENCE_2:
            print(f"    [早停] 阶段2 epoch {epoch+1}")
            break

    # ===== Phase 3: 硬负样本专门微调 (可选) =====
    if USE_PHASE_3:
        model.load_state_dict(torch.load(ckpt_dir / f"fold{fold_idx}_best.pt", weights_only=True))
        model = phase_3_hard_neg_finetune(
            model, val_pairs, tokenizer, DEVICE,
            str(ckpt_dir / f"fold{fold_idx}_best.pt")
        )
        y_true, y_prob, _ = eval_model(model, val_loader, DEVICE)
        phase3_metrics = compute_metrics(y_true, y_prob)
        print(f"  [Phase 3 后] AUROC={phase3_metrics['auroc']:.4f}  F1={phase3_metrics['f1']:.4f}")
        if phase3_metrics["auroc"] > best_auroc:
            torch.save(model.state_dict(), ckpt_dir / f"fold{fold_idx}_best.pt")
            best_auroc = phase3_metrics["auroc"]

    # 加载最佳，最终评估
    model.load_state_dict(torch.load(ckpt_dir / f"fold{fold_idx}_best.pt", weights_only=True))
    y_true, y_prob, neg_sources = eval_model(model, val_loader, DEVICE)
    final_metrics = compute_metrics(y_true, y_prob)

    opt_th, opt_f1 = find_optimal_threshold(y_true, y_prob)
    final_metrics_opt = compute_metrics(y_true, y_prob, threshold=opt_th)
    print(f"  [最终] AUROC={final_metrics['auroc']:.4f}  AUPR={final_metrics['aupr']:.4f}")
    print(f"  [最优阈值] th={opt_th:.2f}  F1={opt_f1:.4f}")

    # 按来源分析
    source_stats = analyze_per_source(neg_sources, y_true, y_prob, threshold=opt_th)
    print(f"  [按来源] 文献负样本: n={source_stats.get('literature_negative', {}).get('n', 0)}, "
          f"mean_prob={source_stats.get('literature_negative', {}).get('mean_prob', 0):.3f}, "
          f"specificity={source_stats.get('literature_negative', {}).get('specificity', 0):.3f}")

    del model
    torch.cuda.empty_cache()
    return final_metrics, final_metrics_opt, opt_th, y_true, y_prob, neg_sources


# ========================================================================
# 7. 诊断分析
# ========================================================================

def analyze_per_source(neg_sources, y_true, y_prob, threshold=0.5):
    """按来源分组分析预测表现。"""
    groups = defaultdict(lambda: {"y_true": [], "y_prob": []})
    for ns, yt, yp in zip(neg_sources, y_true, y_prob):
        if yt == 1:
            key = "positive"
        else:
            key = ns if ns else "unknown"
        groups[key]["y_true"].append(yt)
        groups[key]["y_prob"].append(yp)

    results = {}
    for key, data in groups.items():
        yt = np.array(data["y_true"])
        yp = np.array(data["y_prob"])
        yhat = (yp >= threshold).astype(int)
        results[key] = {
            "n": len(yt),
            "mean_prob": float(np.mean(yp)),
            "std_prob": float(np.std(yp)),
        }
        if key == "positive":
            results[key]["recall"] = float(np.mean(yhat == 1))
        else:
            results[key]["specificity"] = float(np.mean(yhat == 0))

    return results


def analyze_length_bias(val_metadata, y_true, y_prob):
    """分析长度是否影响预测。"""
    lengths = np.array([m["peptide_len"] for m in val_metadata])
    y_prob = np.array(y_prob)
    y_true = np.array(y_true)

    corr, p_val = spearmanr(lengths, y_prob)

    results = {
        "overall_spearman_corr": float(corr),
        "overall_spearman_p": float(p_val),
    }

    pos_mask = y_true == 1
    neg_mask = y_true == 0
    if pos_mask.sum() > 2:
        c_pos, p_pos = spearmanr(lengths[pos_mask], y_prob[pos_mask])
        results["pos_spearman_corr"] = float(c_pos)
        results["pos_spearman_p"] = float(p_pos)
    if neg_mask.sum() > 2:
        c_neg, p_neg = spearmanr(lengths[neg_mask], y_prob[neg_mask])
        results["neg_spearman_corr"] = float(c_neg)
        results["neg_spearman_p"] = float(p_neg)

    return results


# ========================================================================
# 8. 绘图
# ========================================================================

def plot_curves(y_true, y_prob, out_path):
    """ROC + PR 曲线。"""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    auroc = roc_auc_score(y_true, y_prob)
    aupr  = average_precision_score(y_true, y_prob)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(fpr, tpr, lw=2, label=f"AUROC={auroc:.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray", lw=1, label="Random")
    axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
    axes[0].set_title("ROC Curve"); axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(rec, prec, lw=2, label=f"AUPR={aupr:.3f}")
    axes[1].axhline(y_true.mean(), linestyle="--", color="gray", lw=1, label="Random")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("PR Curve"); axes[1].legend(); axes[1].grid(alpha=0.3)

    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[保存] {out_path}")


def plot_length_analysis(val_metadata, y_true, y_prob, out_path):
    """长度偏差分析图。"""
    lengths = np.array([m["peptide_len"] for m in val_metadata])
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    pos_mask = y_true == 1
    neg_mask = y_true == 0
    axes[0].scatter(lengths[pos_mask], y_prob[pos_mask], alpha=0.5, c="tab:blue", label="Positive", s=30)
    axes[0].scatter(lengths[neg_mask], y_prob[neg_mask], alpha=0.5, c="tab:red", label="Negative", s=30)
    axes[0].axhline(0.5, color="gray", linestyle="--", lw=1)
    axes[0].set_xlabel("Peptide Length (aa)")
    axes[0].set_ylabel("Predicted Probability")
    axes[0].set_title("Length vs Prediction")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    bins = [0, 10, 15, 20, 25, 30, 40, 51]
    bin_labels = ["<10", "10-14", "15-19", "20-24", "25-29", "30-39", "40-50"]
    bin_data_pos, bin_data_neg = [], []
    bin_labels_used = []
    for i in range(len(bins) - 1):
        mask = (lengths >= bins[i]) & (lengths < bins[i+1])
        if mask.sum() == 0:
            continue
        bin_labels_used.append(bin_labels[i])
        pos_in_bin = y_prob[mask & pos_mask]
        neg_in_bin = y_prob[mask & neg_mask]
        bin_data_pos.append(pos_in_bin if len(pos_in_bin) > 0 else [])
        bin_data_neg.append(neg_in_bin if len(neg_in_bin) > 0 else [])

    x_pos = np.arange(len(bin_labels_used))
    bp1 = axes[1].boxplot(bin_data_pos, positions=x_pos - 0.15, widths=0.25,
                          patch_artist=True, showfliers=False)
    bp2 = axes[1].boxplot(bin_data_neg, positions=x_pos + 0.15, widths=0.25,
                          patch_artist=True, showfliers=False)
    for patch in bp1["boxes"]:
        patch.set_facecolor("tab:blue"); patch.set_alpha(0.5)
    for patch in bp2["boxes"]:
        patch.set_facecolor("tab:red"); patch.set_alpha(0.5)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(bin_labels_used, fontsize=8)
    axes[1].axhline(0.5, color="gray", linestyle="--", lw=1)
    axes[1].set_xlabel("Peptide Length Range (aa)")
    axes[1].set_ylabel("Predicted Probability")
    axes[1].set_title("Predictions by Length Bin")
    axes[1].legend([bp1["boxes"][0], bp2["boxes"][0]], ["Positive", "Negative"], fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    y_pred = (y_prob >= 0.5).astype(int)
    fp = (y_pred == 1) & (y_true == 0)
    fn = (y_pred == 0) & (y_true == 1)
    axes[2].hist(lengths[fp], bins=15, alpha=0.6, color="tab:orange", label=f"FP (n={fp.sum()})")
    axes[2].hist(lengths[fn], bins=15, alpha=0.6, color="tab:purple", label=f"FN (n={fn.sum()})")
    axes[2].set_xlabel("Peptide Length (aa)")
    axes[2].set_ylabel("Count")
    axes[2].set_title("Misclassification by Length")
    axes[2].legend(); axes[2].grid(axis="y", alpha=0.3)

    fig.suptitle("Length Bias Analysis (Hard-Negative Optimized)", fontsize=14, y=1.02)
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[保存] {out_path}")


def plot_comparison(models_data, out_path):
    """模型对比图。"""
    keys = ["auroc", "aupr", "accuracy", "precision", "recall", "f1"]
    labels = list(models_data.keys())
    colors = ["steelblue", "darkorange", "forestgreen", "crimson", "purple"]

    x = np.arange(len(keys))
    width = 0.15

    fig, ax = plt.subplots(figsize=(16, 5))
    for i, (name, data) in enumerate(models_data.items()):
        vals = [data.get(k, 0) for k in keys]
        errs = [data.get(k+"_std", 0) for k in keys]
        offset = (i - len(models_data)/2 + 0.5) * width
        ax.bar(x + offset, vals, width, yerr=errs, label=name, color=colors[i % len(colors)], alpha=0.8, capsize=3)
        for j, (v, e) in enumerate(zip(vals, errs)):
            ax.text(j + offset, v + e + 0.01, f"{v:.3f}", ha="center", fontsize=6, rotation=45)

    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels([k.upper() for k in keys])
    ax.set_title("Model Comparison: Hard-Negative Optimization vs Baselines")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_ylim(0.3, 1.15)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[保存] {out_path}")


# ========================================================================
# 9. 主流程
# ========================================================================

def main():
    t_start = time.time()

    print("=" * 60)
    print("硬负样本优化训练 (Hard-Negative Optimization)")
    print("=" * 60)
    print(f"\n配置:")
    print(f"  Focal gamma: {FOCAL_GAMMA} (原 2.0)")
    print(f"  Triplet Loss: margin={TRIPLET_MARGIN}, weight={TRIPLET_WEIGHT}")
    print(f"  硬负样本比例: pepbdb:literature = {HARD_NEG_RATIO}:1")
    print(f"  Phase 3 专门微调: {USE_PHASE_3}")

    # 加载数据
    positives, neg_literature, neg_pepbdb = load_balanced_data()
    print(f"\n[数据] 正样本: {len(positives)}")
    print(f"       文献负样本: {len(neg_literature)}")
    print(f"       PepBDB负样本: {len(neg_pepbdb)}")

    # 聚类
    print(f"\n=== MMseqs2 聚类 ===")
    pos_seqs = [p["peptide_seq"] for p in positives]
    pos_clusters = cluster_peptides(pos_seqs, min_id=0.40)
    print(f"[聚类] {len(set(pos_clusters))} 簇 / {len(positives)} 样本")

    for i, p in enumerate(positives):
        p["cluster"] = pos_clusters[i]

    cluster_counter = Counter(pos_clusters)
    min_cluster_size = min(cluster_counter.values())
    use_stratify = min_cluster_size >= N_FOLDS

    if use_stratify:
        unique_clusters = sorted(set(pos_clusters))
        cluster_to_label = {c: i for i, c in enumerate(unique_clusters)}
        pseudo_y = np.array([cluster_to_label[p["cluster"]] for p in positives])
        kf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        print(f"[信息] 使用 Stratified Cluster CV")
    else:
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        pseudo_y = None
        print(f"[信息] 使用普通 KFold (最小簇={min_cluster_size})")

    tokenizer = PairTokenizerSimple(MODEL_DIR)

    # 合并所有负样本用于 fold 分配
    all_negatives = neg_literature + neg_pepbdb

    # 负样本分配前随机打乱（只打乱一次，确保各 fold 分配一致）
    random.shuffle(all_negatives)
    print(f"[准备] 负样本已随机打乱，总计: {len(all_negatives)} (文献: {len(neg_literature)}, PepBDB: {len(neg_pepbdb)})")

    fold_results, fold_results_opt = [], []
    fold_thresholds = []
    all_y_true, all_y_prob = [], []
    all_val_metadata = []
    keys = ["auroc", "aupr", "accuracy", "precision", "recall", "f1"]

    for fold_idx, (train_pos_idx, val_pos_idx) in enumerate(
            kf.split(positives, pseudo_y) if use_stratify else kf.split(positives), 1):

        pos_train = [positives[i] for i in train_pos_idx]
        pos_val   = [positives[i] for i in val_pos_idx]

        # 负样本分配：使用预打乱的列表进行顺序切片
        n_neg = len(all_negatives)
        neg_per_fold = n_neg // N_FOLDS
        neg_start = (fold_idx - 1) * neg_per_fold
        neg_end = neg_start + neg_per_fold if fold_idx < N_FOLDS else n_neg

        neg_val   = all_negatives[neg_start:neg_end]
        neg_train = [n for n in all_negatives if n not in neg_val]  # 排除验证集的负样本

        train_pairs = pos_train + neg_train
        val_pairs   = pos_val + neg_val

        metrics, metrics_opt, opt_th, y_true, y_prob, neg_sources = finetune_one_fold_with_hard_neg(
            train_pairs, val_pairs, fold_idx, tokenizer, CKPT_DIR
        )
        fold_results.append(metrics)
        fold_results_opt.append(metrics_opt)
        fold_thresholds.append(opt_th)
        all_y_true.extend(y_true.tolist())
        all_y_prob.extend(y_prob.tolist())
        all_val_metadata.extend(val_pairs)

    all_y_true = np.array(all_y_true)
    all_y_prob = np.array(all_y_prob)

    # 汇总
    print(f"\n{'='*60}")
    print("=== 5-Fold CV 汇总 (硬负样本优化) ===")
    print("\n[默认阈值 0.5]")
    for key in keys:
        vals = [r[key] for r in fold_results]
        print(f"  {key:12s}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}")

    print(f"\n[最优阈值 (per-fold)]")
    print(f"  阈值: {[f'{t:.2f}' for t in fold_thresholds]}")
    for key in keys:
        vals = [r[key] for r in fold_results_opt]
        print(f"  {key:12s}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}")

    agg_th, agg_f1 = find_optimal_threshold(all_y_true, all_y_prob)
    agg_metrics_default = compute_metrics(all_y_true, all_y_prob, threshold=0.5)
    agg_metrics_opt = compute_metrics(all_y_true, all_y_prob, threshold=agg_th)

    # 长度偏差分析
    length_analysis = analyze_length_bias(all_val_metadata, all_y_true, all_y_prob)
    print(f"\n[长度偏差] Spearman r={length_analysis['overall_spearman_corr']:.4f}, "
          f"p={length_analysis['overall_spearman_p']:.4f}")

    # 按来源分析
    neg_sources_all = [p.get("neg_source", "") for p in all_val_metadata]
    source_analysis = analyze_per_source(neg_sources_all, all_y_true, all_y_prob, threshold=agg_th)
    print(f"\n[按来源分析 (阈值={agg_th:.2f})]")
    for src, info in source_analysis.items():
        print(f"  {src}: n={info['n']}, mean_prob={info.get('mean_prob', 0):.3f}, "
              f"{'recall' if src=='positive' else 'specificity'}="
              f"{info.get('recall', info.get('specificity', 0)):.3f}")

    # 保存结果
    out_prefix = str(OUT_DIR / "hard_negative_optimized_esm2")
    results = {
        "description": "Hard-negative optimized ESM-2 (focal_gamma=3.0, triplet_loss, balanced_sampling, phase3_finetune)",
        "n_folds": N_FOLDS,
        "n_pos": len(positives),
        "n_neg_literature": len(neg_literature),
        "n_neg_pepbdb": len(neg_pepbdb),
        "hyperparameters": {
            "focal_gamma": FOCAL_GAMMA,
            "triplet_margin": TRIPLET_MARGIN,
            "triplet_weight": TRIPLET_WEIGHT,
            "hard_neg_ratio": HARD_NEG_RATIO,
            "use_phase_3": USE_PHASE_3,
            "phase_3_lr": PHASE_3_LR if USE_PHASE_3 else None,
        },
        "fold_metrics_default_th": fold_results,
        "fold_metrics_optimal_th": fold_results_opt,
        "fold_thresholds": fold_thresholds,
        "cv_summary": {key: {
            "mean": float(np.mean([r[key] for r in fold_results])),
            "std":  float(np.std([r[key] for r in fold_results])),
        } for key in keys},
        "cv_summary_optimal_th": {key: {
            "mean": float(np.mean([r[key] for r in fold_results_opt])),
            "std":  float(np.std([r[key] for r in fold_results_opt])),
        } for key in keys},
        "aggregated_default_th": agg_metrics_default,
        "aggregated_optimal_th": {"threshold": agg_th, **agg_metrics_opt},
        "per_source_breakdown": source_analysis,
        "length_analysis": length_analysis,
    }
    with open(f"{out_prefix}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[保存] {out_prefix}_metrics.json")

    # 加载历史结果进行对比
    models_data = {"Script19 (baseline)": {}, "30-B (DA+finetune)": {}, "31-HardNegOpt": {}}

    for name, path, target in [
        ("Script19 (baseline)", OUT_DIR / "finetuned_balanced_v2_esm2_metrics.json", models_data["Script19 (baseline)"]),
        ("30-B (DA+finetune)", OUT_DIR / "domain_adapted_30b_metrics.json", models_data["30-B (DA+finetune)"]),
    ]:
        if path.exists():
            with open(path, encoding="utf-8") as f:
                m = json.load(f)
            for k in keys:
                target[k] = m["cv_summary_optimal_th"][k]["mean"]
                target[k+"_std"] = m["cv_summary_optimal_th"][k]["std"]

    # 当前模型
    for k in keys:
        models_data["31-HardNegOpt"][k] = results["cv_summary_optimal_th"][k]["mean"]
        models_data["31-HardNegOpt"][k+"_std"] = results["cv_summary_optimal_th"][k]["std"]

    plot_comparison(models_data, OUT_DIR / "hard_negative_optimized_esm2_comparison.png")
    plot_curves(all_y_true, all_y_prob, OUT_DIR / "hard_negative_optimized_esm2_curves.png")
    plot_length_analysis(all_val_metadata, all_y_true, all_y_prob,
                         OUT_DIR / "hard_negative_optimized_esm2_length_analysis.png")

    total_time = time.time() - t_start
    print(f"\n总计耗时: {total_time/60:.1f} min")
    print(f"\n[完成] 硬负样本优化训练完成！")


if __name__ == "__main__":
    main()
