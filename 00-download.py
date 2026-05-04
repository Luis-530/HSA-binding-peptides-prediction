#!/usr/bin/env python3
"""hsa_data_downloader.py — Download HSA peptide-binding datasets.
Sources: HSADab, PepBDB, Propedia v2.3, RCSB PDB (HSA structures).
特性: 跳过已完成 / .tmp 原子化写入 / 断点续传 / 错误隔离
"""
import requests
from pathlib import Path
from Bio.PDB import PDBList

OUT = Path("hsa_data"); OUT.mkdir(exist_ok=True)

PROPEDIA_BASE = "https://bioinfo.dcc.ufmg.br/propedia2/public/download/"

SOURCES = {
    # 核心数据库
    "hsadab_github":       ("https://github.com/proszxppp/HSADab/archive/refs/heads/main.zip", ".zip"),
    "pepbdb":              ("http://huanglab.phys.hust.edu.cn/pepbdb/db/download/pepbdb-20200318.tgz", ".tgz"),
    # Propedia v2.3 — 必下
    "propedia_sequences":  (PROPEDIA_BASE + "sequences2_3.zip",  ".zip"),  # 38 MB
    "propedia_interfaces": (PROPEDIA_BASE + "interfaces2_3.zip", ".zip"),  # 391 MB
    "propedia_complex":    (PROPEDIA_BASE + "complex2_3.zip",    ".zip"),  # 2.4 GB — 可按需注释
    # 如需完整肽/受体，取消注释以下两行：
    # "propedia_peptides":  (PROPEDIA_BASE + "peptides2_3.zip",  ".zip"),  # 97 MB
    # "propedia_receptors": (PROPEDIA_BASE + "repeceptor2_3.zip",".zip"),  # 1.6 GB
}

HEADERS = {"User-Agent": "Mozilla/5.0 (HSA-data-downloader)"}

def fetch(url: str, dest: Path) -> bool:
    """断点续传 + .tmp 原子化写入 + 跳过已完成。"""
    if dest.exists():
        print(f"[=] 已存在，跳过: {dest.name}")
        return True

    tmp = dest.with_suffix(dest.suffix + ".tmp")
    headers = dict(HEADERS)
    mode = "wb"
    resume_pos = 0
    if tmp.exists():
        resume_pos = tmp.stat().st_size
        headers["Range"] = f"bytes={resume_pos}-"
        mode = "ab"
        print(f"[~] 续传 {tmp.name}（已有 {resume_pos/1e6:.1f} MB）")
    else:
        print(f"[+] 下载 {url}")

    try:
        r = requests.get(url, stream=True, timeout=180,
                         headers=headers, allow_redirects=True)
        if r.status_code == 416:        # 已下完整个文件
            tmp.rename(dest)
            print(f"[✓] 完成: {dest.name}")
            return True
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0)) + resume_pos
        done = resume_pos
        with open(tmp, mode) as f:
            for chunk in r.iter_content(1 << 16):
                if not chunk:
                    continue
                f.write(chunk)
                done += len(chunk)
                if total:
                    pct = done * 100 / total
                    print(f"\r    {done/1e6:8.1f} / {total/1e6:.1f} MB  "
                          f"({pct:5.1f}%)", end="", flush=True)
        print()
        tmp.rename(dest)                # 成功后才去掉 .tmp 后缀
        print(f"[✓] 完成: {dest.name}")
        return True
    except Exception as e:
        print(f"\n[!] 失败: {url}\n    原因: {e}")
        print(f"    部分文件保留在 {tmp.name}，重新运行可续传。")
        return False

def download_archives():
    ok = fail = 0
    for name, (url, ext) in SOURCES.items():
        dest = OUT / f"{name}{ext}"
        if fetch(url, dest):
            ok += 1
        else:
            fail += 1
    print(f"\n压缩包汇总: {ok} 成功 / {fail} 失败")

def download_hsa_pdbs(ids=("1AO6","1BM0","1E78","2BXG","1H9Z","1BJ5","1N5U","1HK1")):
    pdb_dir = OUT / "pdb"; pdb_dir.mkdir(exist_ok=True)
    pdbl = PDBList(verbose=False)
    for pid in ids:
        target = pdb_dir / f"pdb{pid.lower()}.ent"
        if target.exists():
            print(f"[=] PDB 已存在，跳过: {pid}")
            continue
        try:
            print(f"[+] 下载 PDB: {pid}")
            pdbl.retrieve_pdb_file(pid, pdir=str(pdb_dir), file_format="pdb")
        except Exception as e:
            print(f"[!] PDB {pid} 失败: {e}")

if __name__ == "__main__":
    download_archives()
    download_hsa_pdbs()
    print(f"\n全部完成 → {OUT.resolve()}")