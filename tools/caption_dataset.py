#!/usr/bin/env python3
"""用视觉 LLM 给数据集里的角色图批量写 caption。

数据集结构：`<root>/<Character>/<image>.png`（可再套一层子目录，如 haya/r18/）。
每张图生成三行 Danbooru 风格 caption，与 dataset/10_kurumi 下已有格式一致：

    <trigger>,
    1girl, solo, brown hair, ..., smile,
    white jacket, black shorts, ...

第一行是触发词，第二行是角色固定特征（发型/瞳色/光环/翅膀等），第三行是服装。
触发词按文件夹名映射；未登记的文件夹名会退化为小写并用空格分隔驼峰。

推理走 OpenCode Go（`opencode run -m opencode-go/...`），复用本机已登录的
OpenCode 会话，不需要、也不读取任何 Google / 第三方 API key。

用法：
    python tools/caption_dataset.py --root dataset --only Kaofish
    python tools/caption_dataset.py --root dataset                # 全部缺失的
    python tools/caption_dataset.py --root dataset --force        # 全部重写
    python tools/caption_dataset.py --root dataset --dry-run

已有非空 .txt 默认跳过，不会覆盖手工 caption；`--force` 才会重写。
"""
from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from PIL import Image

DEFAULT_MODELS = [
    "opencode-go/deepseek-v4.1-flash",
]

# 文件夹 -> 触发词。新角色在这里加一行即可。
TRIGGERS = {
    "kaofish": "kaofish",
    "10_kurumi": "kurumi usa",
    "10_usa": "kurumi usa",
    "ayasekou": "ayase kou",
    "ayelet": "ayelet",
    "yukari": "yukari",
    "haya": "haya",
}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MIN_CAPTION_BYTES = 8
REPO_ROOT = Path(__file__).resolve().parents[1]
TMP_DIR = Path(tempfile.gettempdir()) / "opencode"

_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


def trigger_for(folder_name: str) -> str:
    key = folder_name.lower()
    if key in TRIGGERS:
        return TRIGGERS[key]
    # CamelCase -> space separated lowercase; keep digits/underscores readable.
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", folder_name)
    return re.sub(r"\s+", " ", spaced.replace("_", " ")).strip().lower()


def build_prompt(trigger: str) -> str:
    return f"""You are captioning images of the virtual streamer (VTuber) character "{trigger}" for anime LoRA training.

Write the caption in exactly 3 lines of comma-separated lowercase English Danbooru tags:

Line 1: the trigger word alone, exactly: "{trigger},"
Line 2: character identity and appearance tags only — 1girl, solo, hair color/style/length, eye color, distinctive features (halo, wings, animal ears, horns, heterochromia, ahoge, fangs), hair ornaments, plus facial expression and pose if clearly visible. End the line with a comma.
Line 3: outfit and clothing tags only — every visible garment, footwear, legwear and worn accessory, with colors. No trailing comma.

Rules:
- Only Danbooru-style tags, comma-separated. No sentences, no explanation, no markdown, no numbering.
- Do not describe the background, scenery, props, or image quality.
- Do not repeat the trigger word in lines 2 or 3.
- Only include details actually visible in the image; omit uncertain ones.
- The subject is a virtual streamer character: treat hair color, eye color and signature accessories as that character's fixed design.
- Answer directly from the attached image. Do not read files, do not call any tools, and output only the 3 lines."""


def prepare_image(path: Path, max_side: int) -> Path:
    """把图缩到 max_side 以内再交给 opencode，避免超大附件拖慢上传。"""
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        out = TMP_DIR / f"caption_{threading.get_ident()}_{abs(hash(str(path)))}.jpg"
        im.save(out, format="JPEG", quality=92)
    return out


def call_opencode(model: str, prompt: str, image: Path, timeout: int) -> str:
    cmd = [
        "opencode", "run",
        "-m", model,
        "--format", "json",
        "--archived",
        "--file", str(image),
        prompt,
    ]
    proc = subprocess.run(
        cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"opencode exit {proc.returncode}: "
            f"{(proc.stderr or proc.stdout)[-400:]}"
        )
    texts: list[str] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "text":
            part = event.get("part") or {}
            if isinstance(part, dict) and part.get("text"):
                texts.append(str(part["text"]))
    text = "\n".join(texts).strip()
    if not text:
        raise RuntimeError(f"empty text; stdout tail={proc.stdout[-300:]!r}")
    return text


_CJK = re.compile(r"[\u3000-\u9fff\uff00-\uffef]")


def normalize_caption(raw: str, trigger: str) -> str:
    text = raw.strip()
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) != 3:
        raise ValueError(f"expected 3 lines, got {len(lines)}: {text[:300]!r}")
    if _CJK.search("\n".join(lines)):
        raise ValueError("caption contains CJK text")

    def clean_tags(line: str) -> list[str]:
        line = re.sub(r"^\s*(line\s*\d+|\d+)\s*[:.)-]\s*", "", line, flags=re.I)
        tags = []
        for tag in line.split(","):
            tag = tag.strip().strip(".").lower()
            if not tag:
                continue
            tags.append(tag)
        return tags

    body2 = clean_tags(lines[1])
    body3 = clean_tags(lines[2])
    # 去掉模型偶尔在正文里重复的触发词。
    trig_tokens = set(trigger.split())
    body2 = [t for t in body2 if t not in trig_tokens and t != trigger]
    body3 = [t for t in body3 if t not in trig_tokens and t != trigger]
    if not body2 or not body3:
        raise ValueError("empty caption segment")
    return f"{trigger},\n{', '.join(body2)},\n{', '.join(body3)}"


def caption_one(
    path: Path,
    trigger: str,
    models: list[str],
    max_side: int,
    timeout: int,
    retries: int,
) -> tuple[Path, str, str | None]:
    """返回 (image, caption, error)。"""
    prompt = build_prompt(trigger)
    last_err = "unknown"
    tmp_image: Path | None = None
    try:
        tmp_image = prepare_image(path, max_side)
        for model in models:
            for attempt in range(retries):
                try:
                    raw = call_opencode(model, prompt, tmp_image, timeout)
                    caption = normalize_caption(raw, trigger)
                    return path, caption, None
                except ValueError as exc:
                    last_err = f"{model}: invalid output: {exc}"
                except Exception as exc:  # noqa: BLE001 - 进程/网络错误统一重试
                    last_err = f"{model}: {exc}"
                    time.sleep(min(30.0, 2.0 ** attempt) + random.random())
    finally:
        if tmp_image is not None:
            tmp_image.unlink(missing_ok=True)
    return path, "", last_err


def collect_images(root: Path, only: set[str], force: bool) -> tuple[list[tuple[Path, str]], list[Path]]:
    todo: list[tuple[Path, str]] = []
    skipped: list[Path] = []
    for char_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if only and char_dir.name.lower() not in only:
            continue
        trigger = trigger_for(char_dir.name)
        for img in sorted(char_dir.rglob("*")):
            if not img.is_file() or img.suffix.lower() not in IMAGE_EXTS:
                continue
            txt = img.with_suffix(".txt")
            if not force and txt.exists() and txt.stat().st_size >= MIN_CAPTION_BYTES:
                skipped.append(img)
                continue
            todo.append((img, trigger))
    return todo, skipped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="dataset", type=Path)
    ap.add_argument("--only", default="", help="只处理指定角色文件夹，逗号分隔，如 Kaofish,haya")
    ap.add_argument("--force", action="store_true", help="已存在 caption 也重写")
    ap.add_argument("--dry-run", action="store_true", help="只列出将要处理的图")
    ap.add_argument("--model", action="append", default=[], help="可重复；按顺序 fallback")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--retries", type=int, default=2)
    args = ap.parse_args()

    root = args.root.resolve()
    if not root.is_dir():
        print(f"dataset root not found: {root}", file=sys.stderr)
        return 2
    if shutil.which("opencode") is None:
        print("opencode CLI not found on PATH", file=sys.stderr)
        return 2

    only = {s.strip().lower() for s in args.only.split(",") if s.strip()}
    todo, skipped = collect_images(root, only, args.force)
    print(f"images to caption: {len(todo)}  (skipped existing: {len(skipped)})")
    for img, trig in todo:
        print(f"  [{trig}] {img.relative_to(root)}")
    if args.dry_run:
        return 0
    if not todo:
        return 0

    models = args.model or DEFAULT_MODELS
    written = 0
    failed: list[tuple[Path, str]] = []
    done = 0
    total = len(todo)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [
            pool.submit(
                caption_one, img, trig, models,
                args.max_side, args.timeout, args.retries,
            )
            for img, trig in todo
        ]
        for fut in concurrent.futures.as_completed(futures):
            img, caption, err = fut.result()
            done += 1
            if err:
                failed.append((img, err))
                log(f"[{done}/{total}] FAIL {img.name}: {err}")
                continue
            img.with_suffix(".txt").write_text(caption + "\n", encoding="utf-8")
            written += 1
            log(f"[{done}/{total}] ok   {img.parent.name}/{img.name}")

    print(f"\nwritten: {written}, failed: {len(failed)}, skipped: {len(skipped)}")
    for img, err in failed:
        print(f"  FAILED {img}: {err}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
