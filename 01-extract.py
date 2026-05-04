#!/usr/bin/env python3
"""01-extract.py — 解压 hsa_data/ 下所有压缩包到 hsa_data/extracted/"""
import zipfile, tarfile
from pathlib import Path

OUT = Path("hsa_data")
EXT = OUT / "extracted"; EXT.mkdir(exist_ok=True)

def extract_one(archive: Path):
    target = EXT / archive.stem
    if target.exists():
        print(f"[=] 已解压，跳过: {archive.name}")
        return
    target.mkdir(parents=True, exist_ok=True)
    print(f"[+] 解压 {archive.name} → {target}")
    try:
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as z:
                z.extractall(target)
        elif archive.suffixes[-2:] == [".tar", ".gz"] or archive.suffix in (".tgz", ".gz"):
            with tarfile.open(archive, "r:gz") as t:
                t.extractall(target)
        print(f"[✓] {archive.name}")
    except Exception as e:
        print(f"[!] 失败 {archive.name}: {e}")

if __name__ == "__main__":
    for f in sorted(OUT.glob("*")):
        if f.suffix in (".zip", ".tgz", ".gz") and f.is_file():
            extract_one(f)
    print(f"\n全部完成 → {EXT.resolve()}")