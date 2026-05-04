#!/usr/bin/env python3
"""16-train-with-nanobody.py — 训练支持肽 + 纳米抗体的 ESM-2 模型。

特点:
  - 混合输入: 短肽 (<50aa) + 纳米抗体 (~120aa)
  - 统一与 HSA (585aa) 配对
  - 5-fold CV，MMseqs2 聚类划分
  - Gradual Unfreezing 微调策略

输入:
  - hsa_data/dataset/hsa_with_nanobody_negatives.csv

输出:
  - eval_results/finetuned_mixed_esm2_metrics.json
  - models/esm2_650m_finetuned_mixed/ (每 fold 权重)
"""
import csv, json, os, random, subprocess, sys, tempfile, time, shutil
from pathlib import Path
from collections import Counter
from typing import List, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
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

# ========== 配置 ==========
BASE = Path(".")
DATA_FILE = BASE / "hsa_data/dataset/hsa_with_nanobody_negatives.csv"
MODEL_DIR = BASE / "models/esm2_650m"
OUT_DIR = BASE / "eval_results"
CKPT_DIR = BASE / "models/esm2_650m_finetuned_mixed"
MMSEQS_BIN = r"C:\mmseqs\mmseqs.bat"

for d in [OUT_DIR, CKPT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# 超参数
SEED = 42
SEQ_MAX_LEN = 1024  # ESM-2 最大长度 (585 + 150 = 735 < 1024，足够)
HIDDEN_DIM = 1280
LR_HEAD = 1e-2
LR_ENCODER = 5e-6
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
N_EPOCHS_HEAD = 10
N_EPOCHS_UNFREEZE = 20
UNFREEZE_EVERY = 5
MICRO_BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 8
N_FOLDS = 5
EARLY_STOP_PATIENCE = 5
CLIP_GRAD = 1.0
USE_AMP = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[设备] {DEVICE}")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(SEED)


# ========== 1. 数据加载 ==========

def load_data() -> List[Dict]:
    """加载混合数据集。"""
    if not DATA_FILE.exists():
        print(f"[!] 未找到 {DATA_FILE}，请先运行 15-extract-nanobody-negatives.py")
        sys.exit(1)

    rows = []
    with open(DATA_FILE, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "pdb_id": r["pdb_id"],
                "chain_type": r["chain_type"],  # peptide 或 nanobody
                "sequence": r["sequence"],
                "length": int(r["length"]),
                "receptor_seq": r["receptor_seq"],
                "antigen": r["antigen"],
                "label": int(r["label"]),
                "source": r["source"],
            })

    # 分离正负样本
    pos = [r for r in rows if r["label"] == 1]
    neg = [r for r in rows if r["label"] == 0]

    print(f"[数据] 总计: {len(rows)} 条 (正: {len(pos)}, 负: {len(neg)})")
    print(f"       肽正样本: {sum(1 for r in pos if r['chain_type']=='peptide')} 条")
    print(f"       纳米抗体负样本: {sum(1 for r in neg if r['chain_type']=='nanobody')} 条")

    return rows


# ========== 2. MMseqs2 聚类 ==========

def cluster_sequences(sequences: List[str], min_id: float = 0.40) -> List[int]:
    """对序列聚类，用于分层划分。"""
    tmp = Path(tempfile.mkdtemp(prefix="mmseqs_"))
    fasta = tmp / "seqs.fasta"
    db = tmp / "db"
    clust = tmp / "clust"

    with open(fasta, "w", encoding="utf-8") as f:
        for i, seq in enumerate(sequences):
            f.write(f">seq_{i}\n{seq}\n")

    cmd = [MMSEQS_BIN, "easy-cluster", str(fasta), str(db), str(clust),
           "--min-seq-id", str(min_id), "-s", "5", "--cov-mode", "1", "--cluster-mode", "1"]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=60)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        return list(range(len(sequences)))

    tsv_candidates = [clust / "clust_cluster.tsv", clust / "cluster.tsv"]
    cluster_tsv = next((p for p in tsv_candidates if p.exists()), None)
    if not cluster_tsv:
        shutil.rmtree(tmp, ignore_errors=True)
        return list(range(len(sequences)))

    label_map = {}
    with open(cluster_tsv, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            rep = parts[0].replace("seq_", "")
            members = [m.replace("seq_", "") for m in parts[1:]]
            try:
                rep_idx = int(rep)
                for m in members:
                    label_map[int(m)] = rep_idx
            except ValueError:
                pass

    for i in range(len(sequences)):
        label_map.setdefault(i, i)

    shutil.rmtree(tmp, ignore_errors=True)
    return [label_map[i] for i in range(len(sequences))]


# ========== 3. 模型和数据集 ==========

class PairTokenizer:
    """统一 tokenizer。"""

    def __init__(self, model_dir: Path):
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.pad_token = self.tokenizer.pad_token or "<pad>"

    def encode(self, receptor: str, peptide: str, max_len: int = SEQ_MAX_LEN):
        combined = f"{receptor}{self.pad_token}{peptide}"
        enc = self.tokenizer(
            combined, return_tensors="pt", padding="max_length",
            truncation=True, max_length=max_len, add_special_tokens=True,
        )
        return enc["input_ids"].squeeze(0), enc["attention_mask"].squeeze(0)


class BindingDataset(torch.utils.data.Dataset):
    def __init__(self, data: List[Dict], tokenizer: PairTokenizer):
        self.data = data
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        ids, mask = self.tokenizer.encode(item["receptor_seq"], item["sequence"])
        label = float(item["label"])
        return ids, mask, label, item["chain_type"]  # 返回类型用于分析


def collate_fn(batch):
    ids = torch.stack([b[0] for b in batch])
    mask = torch.stack([b[1] for b in batch])
    labels = torch.tensor([b[2] for b in batch], dtype=torch.float32)
    return ids, mask, labels


class ESM2Classifier(nn.Module):
    """ESM-2 + 分类头，支持混合长度输入。"""

    def __init__(self, model_dir: Path, freeze_encoder: bool = True):
        from transformers import AutoModel
        super().__init__()
        self.esm = AutoModel.from_pretrained(str(model_dir))
        hidden = self.esm.config.hidden_size

        # [CLS] + mean-pool concat
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, 1),
        )

        if freeze_encoder:
            self._freeze_encoder()

    def _freeze_encoder(self):
        for p in self.esm.parameters():
            p.requires_grad = False

    def unfreeze_last_k(self, k: int):
        encoder = self.esm.encoder.layer
        total = len(encoder)
        for i in range(total - k, total):
            for p in encoder[i].parameters():
                p.requires_grad = True

    def forward(self, input_ids, attention_mask):
        out = self.esm(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        last_hidden = out.hidden_states[-1]

        cls_vec = last_hidden[:, 0, :]
        mask_exp = attention_mask.unsqueeze(-1).float()
        mean_vec = (last_hidden * mask_exp).sum(1) / mask_exp.sum(1).clamp(min=1)

        combined = torch.cat([cls_vec, mean_vec], dim=-1)
        return self.head(combined).squeeze(-1)


# ========== 4. 训练工具 ==========

def get_scheduler(opt, total_steps, warmup_steps):
    warmup = LinearLR(opt, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps)
    cosine = CosineAnnealingLR(opt, T_max=total_steps - warmup_steps, eta_min=1e-7)
    return SequentialLR(opt, schedulers=[warmup, cosine], milestones=[warmup_steps])


def compute_metrics(y_true, y_prob, th=0.5):
    y_true, y_prob = np.array(y_true), np.array(y_prob)
    y_pred = (y_prob >= th).astype(int)
    return {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "aupr": float(average_precision_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


@torch.no_grad()
def eval_model(model, loader, device):
    model.eval()
    all_probs, all_labels, all_types = [], [], []

    for ids, mask, labels in loader:
        ids, mask = ids.to(device), mask.to(device)
        with autocast(enabled=USE_AMP, dtype=torch.float16):
            logits = model(ids, mask)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.extend(probs.tolist())
        all_labels.extend(labels.numpy().tolist())

    return np.array(all_labels), np.array(all_probs)


def train_epoch(model, loader, opt, scheduler, scaler, device):
    model.train()
    total_loss, n = 0.0, 0
    opt.zero_grad()

    for step, (ids, mask, labels) in enumerate(loader):
        ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)

        with autocast(enabled=USE_AMP, dtype=torch.float16):
            logits = model(ids, mask)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels) / GRAD_ACCUM_STEPS

        scaler.scale(loss).backward()

        if (step + 1) % GRAD_ACCUM_STEPS == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD)
            scaler.step(opt)
            scaler.update()
            scheduler.step()
            opt.zero_grad()

        total_loss += loss.item() * GRAD_ACCUM_STEPS * labels.size(0)
        n += labels.size(0)

    return total_loss / n


# ========== 5. Fold 训练 ==========

def train_fold(train_data, val_data, fold_idx, tokenizer):
    print(f"\n{'='*60}")
    print(f"Fold {fold_idx}  train={len(train_data)}  val={len(val_data)}")

    n_pos_train = sum(1 for d in train_data if d["label"] == 1)
    n_neg_train = sum(1 for d in train_data if d["label"] == 0)
    n_pos_val = sum(1 for d in val_data if d["label"] == 1)
    n_neg_val = sum(1 for d in val_data if d["label"] == 0)
    print(f"  正/负样本: train={n_pos_train}/{n_neg_train}  val={n_pos_val}/{n_neg_val}")

    train_ds = BindingDataset(train_data, tokenizer)
    val_ds = BindingDataset(val_data, tokenizer)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=MICRO_BATCH_SIZE, shuffle=True,
        collate_fn=collate_fn, num_workers=0,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=MICRO_BATCH_SIZE * 2, shuffle=False,
        collate_fn=collate_fn, num_workers=0,
    )

    model = ESM2Classifier(MODEL_DIR, freeze_encoder=True).to(DEVICE)

    n_total = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  总参数: {n_total/1e6:.1f}M  可训练: {n_trainable/1e6:.1f}M")

    scaler = GradScaler(enabled=USE_AMP)
    best_auroc, no_improve = 0.0, 0

    # 阶段1: 仅分类头
    print(f"\n  [阶段1] 训练分类头...")
    opt = AdamW([p for p in model.parameters() if p.requires_grad], lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) // GRAD_ACCUM_STEPS * N_EPOCHS_HEAD
    scheduler = get_scheduler(opt, total_steps, max(1, int(total_steps * WARMUP_RATIO)))

    for epoch in range(N_EPOCHS_HEAD):
        t0 = time.time()
        loss = train_epoch(model, train_loader, opt, scheduler, scaler, DEVICE)
        y_true, y_prob = eval_model(model, val_loader, DEVICE)
        m = compute_metrics(y_true, y_prob)
        print(f"    Epoch {epoch+1}/{N_EPOCHS_HEAD}  loss={loss:.4f}  AUROC={m['auroc']:.4f}  ({time.time()-t0:.0f}s)")

        if m["auroc"] > best_auroc:
            best_auroc = m["auroc"]
            no_improve = 0
            torch.save(model.state_dict(), CKPT_DIR / f"fold{fold_idx}_best.pt")
        else:
            no_improve += 1

        if no_improve >= EARLY_STOP_PATIENCE:
            print(f"    [早停] epoch {epoch+1}")
            break

    # 阶段2: 逐步解冻
    print(f"\n  [阶段2] 逐步解冻...")
    n_layers = len(model.esm.encoder.layer)
    n_unfrozen = 0

    for epoch in range(N_EPOCHS_UNFREEZE):
        if epoch > 0 and epoch % UNFREEZE_EVERY == 0:
            n_unfrozen = min(n_unfrozen + 1, n_layers)
            model.unfreeze_last_k(n_unfrozen)
            opt = AdamW([p for p in model.parameters() if p.requires_grad],
                        lr=LR_ENCODER * (0.5 ** (n_unfrozen - 1)), weight_decay=WEIGHT_DECAY)
            steps2 = len(train_loader) // GRAD_ACCUM_STEPS * (N_EPOCHS_UNFREEZE - epoch)
            scheduler = get_scheduler(opt, steps2, max(1, int(steps2 * WARMUP_RATIO)))
            print(f"    [解冻] epoch {epoch+1} 解冻 {n_unfrozen} 层")

        t0 = time.time()
        loss = train_epoch(model, train_loader, opt, scheduler, scaler, DEVICE)
        y_true, y_prob = eval_model(model, val_loader, DEVICE)
        m = compute_metrics(y_true, y_prob)
        print(f"    Epoch {epoch+1}/{N_EPOCHS_UNFREEZE}  loss={loss:.4f}  AUROC={m['auroc']:.4f}  ({time.time()-t0:.0f}s)")

        if m["auroc"] > best_auroc:
            best_auroc = m["auroc"]
            no_improve = 0
            torch.save(model.state_dict(), CKPT_DIR / f"fold{fold_idx}_best.pt")
        else:
            no_improve += 1

        if no_improve >= EARLY_STOP_PATIENCE:
            print(f"    [早停] epoch {epoch+1}")
            break

    # 最终评估
    model.load_state_dict(torch.load(CKPT_DIR / f"fold{fold_idx}_best.pt", weights_only=True))
    y_true, y_prob = eval_model(model, val_loader, DEVICE)
    final_m = compute_metrics(y_true, y_prob)
    print(f"  [最佳] AUROC={final_m['auroc']:.4f}  AUPR={final_m['aupr']:.4f}")

    np.savez(CKPT_DIR / f"fold{fold_idx}_predictions.npz", y_true=y_true, y_prob=y_prob)

    del model
    torch.cuda.empty_cache()
    return final_m, y_true, y_prob


# ========== 6. 主流程 ==========

def main():
    t_start = time.time()

    # 加载数据
    all_data = load_data()
    pos_data = [d for d in all_data if d["label"] == 1]
    neg_data = [d for d in all_data if d["label"] == 0]

    print(f"\n=== 聚类划分 ===")
    # 仅对正样本聚类（负样本太多，按简单比例分配）
    pos_seqs = [d["sequence"] for d in pos_data]
    pos_clusters = cluster_sequences(pos_seqs, min_id=0.40)

    for i, d in enumerate(pos_data):
        d["cluster"] = pos_clusters[i]

    # 判断是否能用 StratifiedKFold
    cluster_counter = Counter(pos_clusters)
    min_size = min(cluster_counter.values())
    use_stratify = min_size >= N_FOLDS

    if use_stratify:
        unique = sorted(set(pos_clusters))
        c2l = {c: i for i, c in enumerate(unique)}
        pseudo_y = np.array([c2l[d["cluster"]] for d in pos_data])
        kf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        print(f"[信息] Stratified Cluster CV (簇={len(unique)})")
    else:
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        pseudo_y = None
        print(f"[信息] KFold (最小簇={min_size})")

    # Tokenizer
    tokenizer = PairTokenizer(MODEL_DIR)

    # 训练各 fold
    fold_results, all_y_true, all_y_prob = [], [], []

    for fold_idx, (train_pos_idx, val_pos_idx) in enumerate(
            kf.split(pos_data, pseudo_y) if use_stratify else kf.split(pos_data), 1):

        # 划分正样本
        pos_train = [pos_data[i] for i in train_pos_idx]
        pos_val = [pos_data[i] for i in val_pos_idx]

        # 负样本按比例分配
        n_neg = len(neg_data)
        neg_per_fold = n_neg // N_FOLDS
        neg_start = (fold_idx - 1) * neg_per_fold
        neg_end = neg_start + neg_per_fold if fold_idx < N_FOLDS else n_neg

        neg_train = neg_data[:neg_start] + neg_data[neg_end:]
        neg_val = neg_data[neg_start:neg_end]

        # 合并
        train_fold_data = pos_train + neg_train
        val_fold_data = pos_val + neg_val

        # 训练
        metrics, y_true, y_prob = train_fold(train_fold_data, val_fold_data, fold_idx, tokenizer)
        fold_results.append(metrics)
        all_y_true.extend(y_true.tolist())
        all_y_prob.extend(y_prob.tolist())

    # 汇总
    all_y_true = np.array(all_y_true)
    all_y_prob = np.array(all_y_prob)

    print(f"\n{'='*60}")
    print("=== 5-Fold CV 汇总 (肽 + 纳米抗体) ===")
    keys = ["auroc", "aupr", "accuracy", "precision", "recall", "f1"]
    for k in keys:
        vals = [r[k] for r in fold_results]
        print(f"  {k:12s}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")

    agg = compute_metrics(all_y_true, all_y_prob)
    print(f"\n聚合 ({len(all_y_true)} 样本):")
    for k, v in agg.items():
        print(f"  {k:12s}: {v:.4f}")

    # 保存
    results = {
        "description": "ESM-2 fine-tuned on mixed data (peptides + nanobodies)",
        "n_folds": N_FOLDS,
        "n_total": len(all_data),
        "n_pos": len(pos_data),
        "n_neg": len(neg_data),
        "fold_metrics": fold_results,
        "cv_summary": {k: {"mean": float(np.mean([r[k] for r in fold_results])),
                           "std": float(np.std([r[k] for r in fold_results]))} for k in keys},
        "aggregated": agg,
    }
    with open(OUT_DIR / "finetuned_mixed_esm2_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n[保存] {OUT_DIR / 'finetuned_mixed_esm2_metrics.json'}")
    print(f"总计耗时: {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
