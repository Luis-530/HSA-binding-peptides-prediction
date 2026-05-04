#!/usr/bin/env python3
"""14-fetch-hsa-nanobody-pdb.py — 从 PDB 数据库搜索并下载 HSA-纳米抗体复合物结构。

功能:
  1. 使用 PDB Search API 查询 HSA (Human Serum Albumin) 与纳米抗体的复合物
  2. 下载复合物结构文件 (mmCIF 格式，比 PDB 更完整)
  3. 用 BioPython 解析结构，提取纳米抗体序列
  4. 标注结合状态 (结合/未结合，或亲和力数据)

搜索策略:
  - HSA 识别: UniProt P02768 或 PDB 链包含 albumin
  - 纳米抗体识别: 单链抗体 (VHH/single-domain antibody)，通常 ~110-130 aa
  - 复合物类型: 抗体-抗原复合物 (complexes with antibody)

输出:
  - hsa_data/pdb/ 下载的结构文件
  - hsa_data/dataset/hsa_nanobody_from_pdb.csv 提取的序列数据

运行:
  python 14-fetch-hsa-nanobody-pdb.py

依赖:
  - requests (PDB API 查询)
  - biopython (结构解析)
"""
import csv, json, os, re, sys, time, urllib.request
from pathlib import Path
from collections import defaultdict

import requests

from typing import List, Dict

# ========== 路径配置 ==========
BASE       = Path(".")
PDB_DIR    = BASE / "hsa_data" / "pdb" / "nanobody"
DATASET    = BASE / "hsa_data" / "dataset"
OUT_CSV    = DATASET / "hsa_nanobody_from_pdb.csv"
METADATA   = DATASET / "pdb_nanobody_metadata.json"

PDB_DIR.mkdir(parents=True, exist_ok=True)

# ========== HSA 识别 ==========
HSA_UNIPROT = "P02768"
HSA_KEYWORDS = ["albumin", "serum albumin", "hsa", "human serum albumin"]

# HSA 成熟序列 (用于受体序列)
HSA_SEQ = (
    "DAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCPFEDHVKLVNEVTEFAKTCVADESAENCDKS"
    "LHTLFGDKLCTVATLRETYGEMADCCAKQEPERNECFLQHKDDNPNLPRLVRPEVDVMCTAFHD"
    "NEETFLKKYLYEIARRHPYFYAPELLFFAKRYKAAFTECCQAADKAACLLPKLDELRDEGKASS"
    "AKQRLKCASLQKFGERAFKAWAVARLSQRFPKAEFAEVSKLVTDLTKVHTECCHGDLLECADDR"
    "ADLAKYICENQDSISSKLKECCEKPLLEKSHCIAEVENDEMPADLPSLAADFVESKDVCKNYAE"
    "AKDVFLGMFLYEYARRHPDYSVVLLLRLAKTYETTLEKCCAAADPHECYAKVFDEFKPLVEEPQ"
    "NLIKQNCELFEQLGEYKFQNALLVRYTKKVPQVSTPTLVEVSRNLGKVGSKCCKHPEAKRMPCA"
    "EDYLSVVLNQLCVLHEKTPVSDRVTKCCTESLVNRRPCFSALEVDETYVPKEFNAETFTFHADI"
    "CTLSEKERQIKKQTALVELVKHKPKATKEQLKAVMDDFAAFVEKCCKADDKETCFAEEGKKLVA"
    "ASQAALGL"
)

# ========== 1. PDB Search API 查询 ==========

def search_hsa_nanobody_complexes():
    """使用 PDB Search API 搜索 HSA-纳米抗体复合物。

    搜索条件:
      - 包含 HSA (P02768 或 albumin 关键词)
      - 包含抗体/纳米抗体 (immunoglobulin, VHH, single-domain)
      - 结构类型: X-RAY, CRYO-EM 等
    """
    print("[搜索] 查询 PDB 中的 HSA-纳米抗体复合物...")

    # PDB Search API v2 (GraphQL 风格)
    search_url = "https://search.rcsb.org/rcsbsearch/v2/query"

    # 构建查询: HSA + 抗体复合物
    query = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entity_source_organism.taxonomy_lineage.name",
                        "operator": "contains_phrase",
                        "value": "Homo sapiens"
                    }
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "struct_keywords.pdbx_keywords",
                        "operator": "contains_words",
                        "value": "albumin antibody complex"
                    }
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "exptl.method",
                        "operator": "exact_match",
                        "value": "X-RAY DIFFRACTION"
                    }
                }
            ]
        },
        "return_type": "entry",
        "request_options": {
            "paginate": {"start": 0, "rows": 100}
        }
    }

    # 备选查询: 直接搜索已知 HSA-纳米抗体 PDB ID
    # 根据文献，以下 PDB 包含 HSA-纳米抗体复合物:
    known_candidates = [
        "6ENK",  # HSA-nanobody complex (Sudlow site II)
        "6ENJ",  # HSA-nanobody complex
        "6ENI",  # HSA-nanobody complex
        "5IJG",  # HSA-Fab complex (可作为对比)
        "5IJB",  # HSA-Fab complex
        "7ZWP",  # HSA-nanobody (recent)
        "7ZWQ",  # HSA-nanobody
        "7ZWR",  # HSA-nanobody
    ]

    results = []

    # 方法1: 直接查询已知候选
    print(f"[搜索] 检查 {len(known_candidates)} 个已知候选结构...")
    for pdb_id in known_candidates:
        try:
            metadata = fetch_pdb_metadata(pdb_id)
            if metadata and is_hsa_nanobody_complex(metadata):
                results.append({
                    "pdb_id": pdb_id,
                    "method": metadata.get("exptl_method", "unknown"),
                    "resolution": metadata.get("resolution", "unknown"),
                    "title": metadata.get("title", ""),
                })
                print(f"  [命中] {pdb_id}: {metadata.get('title', '')[:60]}...")
            time.sleep(0.2)
        except Exception as e:
            print(f"  [!] {pdb_id}: {e}")

    # 方法2: 通过 RCSB Search API 搜索 (如果 requests 可用)
    try:
        response = requests.post(search_url, json=query, timeout=30)
        if response.status_code == 200:
            data = response.json()
            for result in data.get("result_set", []):
                pdb_id = result.get("identifier", "").upper()
                if pdb_id not in [r["pdb_id"] for r in results]:
                    metadata = fetch_pdb_metadata(pdb_id)
                    if metadata and is_hsa_nanobody_complex(metadata):
                        results.append({
                            "pdb_id": pdb_id,
                            "method": metadata.get("exptl_method", "unknown"),
                            "resolution": metadata.get("resolution", "unknown"),
                            "title": metadata.get("title", ""),
                        })
                        print(f"  [命中] {pdb_id}: {metadata.get('title', '')[:60]}...")
    except Exception as e:
        print(f"  [!] API 搜索失败: {e}")

    print(f"[完成] 找到 {len(results)} 个 HSA-纳米抗体复合物")
    return results


def fetch_pdb_metadata(pdb_id: str) -> dict:
    """获取 PDB 条目的元数据。"""
    url = f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id.lower()}"
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            data = response.json()
            return {
                "title": data.get("struct", {}).get("title", ""),
                "exptl_method": [e.get("method", "") for e in data.get("exptl", [])],
                "resolution": data.get("rcsb_entry_info", {}).get("resolution_combined", None),
            }
    except Exception:
        pass
    return None


def is_hsa_nanobody_complex(metadata: dict) -> bool:
    """判断是否为 HSA-纳米抗体复合物。"""
    title = metadata.get("title", "").lower()
    # 检查是否包含 HSA 相关关键词
    has_hsa = any(kw in title for kw in HSA_KEYWORDS)
    # 检查是否包含抗体相关关键词
    has_antibody = any(kw in title for kw in ["antibody", "nanobody", "vhh", "single-domain", "fab"])
    return has_hsa and has_antibody


# ========== 2. 下载结构文件 ==========

def download_structure(pdb_id: str) -> Path:
    """下载 mmCIF 格式的结构文件。"""
    pdb_id = pdb_id.lower()
    cif_path = PDB_DIR / f"{pdb_id}.cif"

    if cif_path.exists():
        print(f"    [缓存] {pdb_id}.cif 已存在")
        return cif_path

    # mmCIF 下载 URL
    url = f"https://files.rcsb.org/download/{pdb_id}.cif"

    try:
        print(f"    [下载] {pdb_id}.cif...")
        urllib.request.urlretrieve(url, cif_path)
        return cif_path
    except Exception as e:
        print(f"    [!] 下载失败: {e}")
        return None


# ========== 3. 解析结构提取序列 ==========

def parse_structure(cif_path: Path, pdb_id: str) -> List[dict]:
    """解析 mmCIF 文件，提取 HSA 和纳米抗体序列。

    识别策略:
      - HSA: 最长链 (~585 aa) 且序列匹配 HSA 保守 motif
      - 纳米抗体: 单链 (~110-130 aa)，免疫球蛋白折叠
    """
    try:
        from Bio.PDB import MMCIFParser
        from Bio.PDB.PDBIO import PDBIO
        from Bio.SeqUtils import seq1
    except ImportError:
        print("[!] 需要 biopython: pip install biopython")
        return []

    print(f"    [解析] {cif_path.name}...")

    parser = MMCIFParser(QUIET=True)
    try:
        structure = parser.get_structure(pdb_id, str(cif_path))
    except Exception as e:
        print(f"    [!] 解析失败: {e}")
        return []

    # 提取各链序列
    chain_info = []
    for model in structure:
        for chain in model:
            seq = extract_chain_sequence(chain)
            if not seq:
                continue

            chain_id = chain.get_id()
            length = len(seq)

            # 判断链类型
            chain_type = classify_chain(seq, length)

            chain_info.append({
                "chain_id": chain_id,
                "sequence": seq,
                "length": length,
                "type": chain_type,
            })

    # 找出 HSA 链和纳米抗体链
    hsa_chain = None
    nanobody_chains = []

    for info in chain_info:
        if info["type"] == "HSA":
            hsa_chain = info
        elif info["type"] == "NANOBODY":
            nanobody_chains.append(info)

    if not hsa_chain:
        print(f"    [!] 未找到 HSA 链")
        return []

    if not nanobody_chains:
        print(f"    [!] 未找到纳米抗体链")
        return []

    # 构建结果
    results = []
    for nb in nanobody_chains:
        results.append({
            "pdb_id": pdb_id.upper(),
            "receptor_chain": hsa_chain["chain_id"],
            "receptor_seq": hsa_chain["sequence"],
            "receptor_len": hsa_chain["length"],
            "peptide_chain": nb["chain_id"],
            "peptide_seq": nb["sequence"],
            "peptide_len": nb["length"],
            "label": 1,  # 结合
            "source": f"PDB_{pdb_id}",
            "complex_type": "HSA-nanobody",
        })

    print(f"    [完成] HSA链: {hsa_chain['chain_id']}({hsa_chain['length']}aa)  "
          f"纳米抗体链: {len(nanobody_chains)}条")
    return results


def extract_chain_sequence(chain) -> str:
    """从 BioPython Chain 对象提取氨基酸序列。"""
    from Bio.SeqUtils import seq1

    seq = ""
    for residue in chain:
        # 跳过非标准残基和水分子
        hetflag, _, _ = residue.get_id()
        if hetflag.strip() and hetflag != "H_MSE":
            continue

        resname = residue.get_resname().strip().upper()
        # 转换三字母到单字母
        try:
            aa = seq1(resname)
            if aa and aa != "X":
                seq += aa
        except Exception:
            pass

    return seq


def classify_chain(seq: str, length: int) -> str:
    """根据序列特征分类链类型。

    识别规则:
      - HSA: 长度 ~580-590，包含 HSA 保守 motif
      - 纳米抗体: 长度 ~110-130，免疫球蛋白特征
      - 其他: 未知
    """
    # HSA 特征
    if 550 <= length <= 610:
        if any(motif in seq for motif in ["RHPYFYAPELLFFAK", "LVRYTKKVPQVSTPTL"]):
            return "HSA"

    # 纳米抗体特征 (VHH)
    if 100 <= length <= 150:
        # 免疫球蛋白折叠特征: 有两个 Cys 形成二硫键的典型位置
        # 以及相对保守的框架区
        if seq.count("C") >= 2:  # 至少两个半胱氨酸
            return "NANOBODY"

    return "UNKNOWN"


# ========== 4. 主流程 ==========

def main():
    print("=" * 60)
    print("PDB HSA-纳米抗体复合物搜索与下载")
    print("=" * 60)

    # 1. 搜索复合物
    complexes = search_hsa_nanobody_complexes()

    if not complexes:
        print("[!] 未找到 HSA-纳米抗体复合物")
        # 尝试备用: 从已知文献列表直接处理
        print("[尝试] 使用已知 PDB ID 列表...")
        known_list = ["6ENK", "6ENJ", "6ENI"]
        complexes = [{"pdb_id": p} for p in known_list]

    # 2. 下载并解析每个复合物
    all_data = []
    metadata_list = []

    for comp in complexes:
        pdb_id = comp["pdb_id"]
        print(f"\n处理 {pdb_id}...")

        # 下载
        cif_path = download_structure(pdb_id)
        if not cif_path:
            continue

        # 解析
        parsed = parse_structure(cif_path, pdb_id)
        if parsed:
            all_data.extend(parsed)
            metadata_list.append({
                "pdb_id": pdb_id,
                "nanobody_count": len(parsed),
                **comp,
            })

        time.sleep(0.5)

    # 3. 保存结果
    print(f"\n{'='*60}")
    print(f"共提取 {len(all_data)} 条 HSA-纳米抗体配对")

    if all_data:
        fields = [
            "pdb_id", "receptor_chain", "receptor_len", "peptide_chain",
            "peptide_len", "peptide_seq", "receptor_seq", "label", "source", "complex_type"
        ]
        with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for row in all_data:
                w.writerow(row)
        print(f"[保存] {OUT_CSV}")

        # 保存元数据
        with open(METADATA, "w", encoding="utf-8") as f:
            json.dump({
                "search_date": time.strftime("%Y-%m-%d"),
                "total_complexes": len(complexes),
                "total_pairs": len(all_data),
                "complexes": metadata_list,
            }, f, indent=2, ensure_ascii=False)
        print(f"[保存] {METADATA}")

        # 统计
        lens = [d["peptide_len"] for d in all_data]
        print(f"\n纳米抗体长度: min={min(lens)}, max={max(lens)}, avg={sum(lens)/len(lens):.1f}")
    else:
        print("[!] 未提取到有效数据")


if __name__ == "__main__":
    main()
