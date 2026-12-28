"""Pack valid sentence MP4 videos into sequential binary shards + index.json.

Eliminates NAS single-directory metadata `open()` bottlenecks (8-9s -> ~1-3ms)
while preserving exact original MP4 bytes for 100% bit-identical decoding.

Usage:
  # Pack all valid videos (~384k files, ~146 GB -> ~75 x 2GB shards)
  python pack_video_shards.py --out /mnt/users_home/cpii.local/yliu/sign_align/video_shards

  # Pack a 50k-sample subset for fast ablations
  python pack_video_shards.py --out /mnt/users_home/cpii.local/yliu/sign_align/video_shards_50k --max-train-samples 50000
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import dataset as data_mod
from dataset import load_valid_sentence_rows, split_sentence_rows


def resolve_video_path(video_filename: str, video_root: Path) -> Path:
    path = Path(video_filename)
    if path.is_absolute():
        return path
    candidate = video_root / path
    if candidate.exists():
        return candidate
    return Path(data_mod.VIDEO_DIR) / path


def collect_video_filenames(args: argparse.Namespace) -> list[str]:
    if args.manifest:
        with open(args.manifest, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    else:
        rows, _ = load_valid_sentence_rows(args.sentence_mappings, args.normal_skeleton)
        if args.max_train_samples:
            train_rows, val_rows = split_sentence_rows(rows, args.val_ratio, args.seed)
            if args.max_train_samples < len(train_rows):
                rng = random.Random(args.seed)
                train_rows = rng.sample(train_rows, args.max_train_samples)
            rows = train_rows + val_rows

    seen: set[str] = set()
    filenames: list[str] = []
    for row in rows:
        vf = row["video_filename"]
        if vf not in seen:
            seen.add(vf)
            filenames.append(vf)
    if args.limit and args.limit < len(filenames):
        filenames = filenames[: args.limit]
    return filenames


def save_index_atomic(out_dir: Path, index: dict[str, list[int]]) -> None:
    idx_path = out_dir / "index.json"
    tmp_path = out_dir / "index.json.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp_path, idx_path)


def pack_shards(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    video_root = Path(args.video_root)
    max_shard_bytes = int(args.shard_gb * (1024 ** 3))

    filenames = collect_video_filenames(args)
    index: dict[str, list[int]] = {}
    next_shard_id = 0
    idx_path = out_dir / "index.json"
    if args.resume and idx_path.exists():
        with open(idx_path, encoding="utf-8") as f:
            index = json.load(f)
        if index:
            next_shard_id = max(v[0] for v in index.values()) + 1
        filenames = [vf for vf in filenames if vf not in index]
        print(f"Resuming: {len(index)} already packed, {len(filenames)} remaining (next shard={next_shard_id})", flush=True)
    else:
        print(f"Packing {len(filenames)} unique videos into {out_dir} (shard_gb={args.shard_gb})", flush=True)

    if not filenames:
        print("Nothing to pack.", flush=True)
        return

    def read_one(vf: str) -> tuple[str, bytes | None]:
        path = resolve_video_path(vf, video_root)
        try:
            return vf, path.read_bytes()
        except OSError:
            return vf, None

    shard_id = next_shard_id
    shard_offset = 0
    shard_fp = open(out_dir / f"shard_{shard_id:04d}.bin", "wb")

    packed = 0
    missing = 0
    total_bytes = 0
    t0 = time.perf_counter()

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i, (vf, raw) in enumerate(pool.map(read_one, filenames, chunksize=8), 1):
                if not raw:
                    missing += 1
                    continue
                size = len(raw)
                if shard_offset > 0 and shard_offset + size > max_shard_bytes:
                    shard_fp.close()
                    shard_id += 1
                    shard_offset = 0
                    shard_fp = open(out_dir / f"shard_{shard_id:04d}.bin", "wb")
                shard_fp.write(raw)
                index[vf] = [shard_id, shard_offset, size]
                shard_offset += size
                packed += 1
                total_bytes += size

                if i % args.log_every == 0 or i == len(filenames):
                    dt = max(1e-6, time.perf_counter() - t0)
                    rate = i / dt
                    mb_s = (total_bytes / (1024 ** 2)) / dt
                    eta = (len(filenames) - i) / max(1e-6, rate)
                    print(
                        f"[{i}/{len(filenames)}] packed={packed} missing={missing} "
                        f"shards={shard_id + 1} size={total_bytes / (1024 ** 3):.2f}GiB "
                        f"rate={rate:.1f} files/s ({mb_s:.1f} MiB/s) eta={eta / 60:.1f}m",
                        flush=True,
                    )
                if args.checkpoint_every and packed % args.checkpoint_every == 0:
                    shard_fp.flush()
                    save_index_atomic(out_dir, index)
    finally:
        shard_fp.close()
        save_index_atomic(out_dir, index)

    dt = max(1e-6, time.perf_counter() - t0)
    print(
        f"Done! total_indexed={len(index)} newly_packed={packed} missing={missing} "
        f"shards={shard_id + 1} elapsed={dt:.1f}s",
        flush=True,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pack MP4 sign videos into indexed binary shards.")
    p.add_argument("--out", required=True, help="Output directory for shard_*.bin and index.json.")
    p.add_argument("--manifest", default=None)
    p.add_argument("--sentence-mappings", default=str(ROOT.parent / "preprocessed_bc"))
    p.add_argument("--normal-skeleton", default=str(ROOT / "normal_skeleton.json"))
    p.add_argument("--video-root", default=str(ROOT.parent))
    p.add_argument("--val-ratio", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train-samples", type=int, default=0, help="Optional train cap (packs train sub + all val).")
    p.add_argument("--limit", type=int, default=0, help="Hard cap on unique videos (for testing).")
    p.add_argument("--shard-gb", type=float, default=2.0, help="Target max size per shard in GiB.")
    p.add_argument("--workers", type=int, default=16, help="Concurrent reader threads.")
    p.add_argument("--log-every", type=int, default=2000)
    p.add_argument("--checkpoint-every", type=int, default=20000)
    p.add_argument("--resume", action="store_true", help="Resume from existing index.json in --out.")
    return p.parse_args(argv)


if __name__ == "__main__":
    pack_shards(parse_args())
