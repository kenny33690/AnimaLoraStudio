#!/usr/bin/env python
"""B 站录播「大面积立绘」粗筛工具。

思路：立绘在录播里是长驻、大面积、近似静止的前景层。先用极低成本的手段
（投稿清单 / 平台自带 storyboard 雪碧图 / 稀疏抽帧）把候选时间找出来，
再只对候选窗口做全分辨率采集。

子命令：
    list        拉取 UP 主全部投稿元数据 -> studio_data/vod/catalog.json
    probe       按固定间隔（默认 1800s）抓全分辨率帧，验证“有没有信号”
    storyboard  下载 storyboard 雪碧图并切成逐帧缩略图（全片 ~8s 一张）
    analyze     在 storyboard 缩略图上找“长静止段”候选，输出时间线 + 联系表
    sheet       把任意目录的图拼成一张联系表，方便肉眼看

依赖：requests / pillow / numpy / imageio-ffmpeg（venv 已装）

示例：
    venv/bin/python tools/vod_tachie_scan.py list
    venv/bin/python tools/vod_tachie_scan.py probe BV1F5sp6bEUK --interval 1800
    venv/bin/python tools/vod_tachie_scan.py probe BV1F5sp6bEUK --at 42:00
    venv/bin/python tools/vod_tachie_scan.py storyboard BV1F5sp6bEUK --analyze
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import random
import re
import string
import subprocess
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import requests
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "studio_data" / "vod"
CATALOG_PATH = DATA_ROOT / "catalog.json"

DEFAULT_MID = 8065572
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# WBI mixinKeyEncTab，B 站前端固定表
_MIXIN_KEY_ENC_TAB = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35,
    27, 43, 5, 49, 33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13,
    37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4,
    22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52,
]


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def _log(msg: str) -> None:
    print(msg, flush=True)


def _json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _json_read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_hms(text: str) -> int:
    """'42:00' / '1:02:03' / '2520' -> 秒。"""
    text = text.strip()
    if not text:
        raise ValueError("empty time")
    if ":" not in text:
        return int(float(text))
    parts = [float(p) for p in text.split(":")]
    if len(parts) == 2:
        return int(parts[0] * 60 + parts[1])
    if len(parts) == 3:
        return int(parts[0] * 3600 + parts[1] * 60 + parts[2])
    raise ValueError(f"无法解析时间: {text}")


def fmt_hms(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _video_dir(bvid: str) -> Path:
    return DATA_ROOT / bvid


# --------------------------------------------------------------------------- #
# B 站客户端
# --------------------------------------------------------------------------- #
class BiliClient:
    def __init__(self, cookie_file: str | None = None) -> None:
        self.s = requests.Session()
        self.s.headers.update(
            {
                "User-Agent": UA,
                "Referer": "https://www.bilibili.com/",
            }
        )
        self.mid = DEFAULT_MID
        self._wbi: tuple[str, str] | None = None
        if cookie_file:
            self._load_cookies(cookie_file)
        self._bootstrap()

    # ---- 基础 ----
    def _load_cookies(self, path: str) -> None:
        import http.cookiejar

        jar = http.cookiejar.MozillaCookieJar(path)
        jar.load(ignore_discard=True, ignore_expires=True)
        self.s.cookies.update(jar)
        _log(f"[bili] 已加载 cookie: {path}")

    def _bootstrap(self) -> None:
        spi = self.s.get(
            "https://api.bilibili.com/x/frontend/finger/spi", timeout=15
        ).json()
        data = spi.get("data") or {}
        for key, value in (
            ("buvid3", data.get("b_3")),
            ("buvid4", data.get("b_4")),
            ("b_nut", str(int(time.time()))),
        ):
            if value:
                self.s.cookies.set(key, value, domain=".bilibili.com")
        self._wbi = None

    def _wbi_keys(self) -> tuple[str, str]:
        if self._wbi:
            return self._wbi
        nav = self.s.get(
            "https://api.bilibili.com/x/web-interface/nav", timeout=15
        ).json()
        wbi = (nav.get("data") or {}).get("wbi_img") or {}
        img = (wbi.get("img_url") or "").rsplit("/", 1)[-1].split(".")[0]
        sub = (wbi.get("sub_url") or "").rsplit("/", 1)[-1].split(".")[0]
        if not img or not sub:
            raise RuntimeError(f"拿不到 WBI key: {nav}")
        self._wbi = (img, sub)
        return self._wbi

    def _sign(self, params: dict[str, Any]) -> dict[str, str]:
        img, sub = self._wbi_keys()
        raw = img + sub
        mixin = "".join(raw[i] for i in _MIXIN_KEY_ENC_TAB)[:32]
        merged = {k: str(v) for k, v in sorted(dict(params, wts=int(time.time())).items())}
        clean = {
            k: "".join(ch for ch in v if ch not in "!'()*") for k, v in merged.items()
        }
        query = urllib.parse.urlencode(clean)
        merged["w_rid"] = hashlib.md5((query + mixin).encode()).hexdigest()
        return merged

    @staticmethod
    def _dm_params() -> dict[str, str]:
        """B 站风控要求的设备指纹参数（照 yt-dlp 的生成方式）。"""
        def pair(width: int, height: int) -> list[int]:
            rnd = math.floor(114 * random.random())
            return [2 * width + 2 * height + 3 * rnd, 4 * width - height + rnd, rnd]

        def offset(top: int, left: int) -> list[int]:
            rnd = math.floor(514 * random.random())
            return [3 * top + 2 * left + rnd, 4 * top - 4 * left + 2 * rnd, rnd]

        def b64(n_lo: int, n_hi: int) -> str:
            raw = "".join(random.choices(string.printable, k=random.randint(n_lo, n_hi)))
            return base64.b64encode(raw.encode())[:-2].decode()

        return {
            "dm_img_list": "[]",
            "dm_img_str": b64(16, 64),
            "dm_cover_img_str": b64(32, 128),
            "dm_img_inter": json.dumps(
                {
                    "ds": [],
                    "wh": pair(1920, 1080),
                    "of": offset(random.randint(0, 100), 0),
                },
                separators=(",", ":"),
            ),
        }

    def _get(self, url: str, params: dict[str, Any] | None = None,
             wbi: bool = False, retries: int = 6) -> dict[str, Any]:
        last: Exception | None = None
        if "space/wbi/arc/search" in url or "/space/arc/search" in url:
            referer = f"https://space.bilibili.com/{self.mid}/video"
            extra = {
                "Referer": referer,
                "Origin": "https://space.bilibili.com",
                "Accept-Language": "en,zh-CN;q=0.9,zh;q=0.8",
            }
        else:
            extra = {"Referer": "https://www.bilibili.com/"}
        for attempt in range(retries):
            try:
                p = self._sign(params or {}) if wbi else params
                r = self.s.get(url, params=p, headers=extra, timeout=25)
                if r.status_code != 200 or "json" not in r.headers.get("content-type", ""):
                    # 412 / 风控 HTML：退避后重新拿 buvid + WBI key
                    last = RuntimeError(
                        f"HTTP {r.status_code} {r.headers.get('content-type')} "
                        f"{r.text[:120]!r}"
                    )
                    time.sleep(6.0 * (attempt + 1))
                    self._bootstrap()
                    continue
                data = r.json()
                code = data.get("code")
                if code == 0:
                    return data
                if code in (-352, -412, -799, -509):
                    last = RuntimeError(f"code={code} message={data.get('message')}")
                    time.sleep(2.0 * (attempt + 1))
                    if code == -352:
                        self._bootstrap()
                    continue
                raise RuntimeError(f"API {url} code={code} message={data.get('message')}")
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"请求失败: {url}: {last}")

    # ---- 业务 ----
    def space_videos(self, mid: int, ps: int = 50, order: str = "pubdate",
                     limit: int | None = None) -> list[dict[str, Any]]:
        self.mid = mid
        out: list[dict[str, Any]] = []
        pn = 1
        total: int | None = None
        dm = self._dm_params()
        while True:
            params = {
                "keyword": "",
                "mid": mid,
                "order": order,
                "order_avoided": "true",
                "platform": "web",
                "pn": pn,
                "ps": ps,
                "tid": 0,
                "web_location": "333.1387",
                "special_type": "",
                "index": 0,
                **dm,
            }
            data = self._get(
                "https://api.bilibili.com/x/space/wbi/arc/search",
                params,
                wbi=True,
            )
            page = (data.get("data") or {}).get("page") or {}
            total = page.get("count", total)
            vlist = (data.get("data") or {}).get("list", {}).get("vlist") or []
            if not vlist:
                break
            out.extend(vlist)
            _log(f"[list] pn={pn} +{len(vlist)} / {total}")
            if len(vlist) < ps or (total and len(out) >= total):
                break
            pn += 1
            time.sleep(0.35)
        return out[:limit] if limit else out

    def pagelist(self, bvid: str) -> list[dict[str, Any]]:
        data = self._get(
            "https://api.bilibili.com/x/player/pagelist", {"bvid": bvid}
        )
        return data.get("data") or []

    def play_url(self, bvid: str, cid: int, qn: int = 64) -> dict[str, Any]:
        """返回 {url, quality, format, duration}。qn=64 -> 720p（免登录可用）。"""
        params: dict[str, Any] = {"bvid": bvid, "cid": cid, "fnval": 4048, "fourk": 1}
        if qn >= 64:
            # html5 端点免登录给 720p 单文件 mp4，方便 ffmpeg 直接 -ss
            params.update({"qn": qn, "platform": "html5"})
        data = self._get(
            "https://api.bilibili.com/x/player/wbi/playurl", params, wbi=True
        )
        d = data.get("data") or {}
        url = ""
        if d.get("durl"):
            url = d["durl"][0]["url"]
        elif d.get("dash"):
            videos = d["dash"].get("video") or []
            if videos:
                videos = sorted(videos, key=lambda v: v.get("id", 0), reverse=True)
                url = videos[0]["baseUrl"]
        if not url:
            raise RuntimeError(f"playurl 没有可用流: {json.dumps(d)[:400]}")
        return {
            "url": url,
            "quality": d.get("quality"),
            "format": d.get("format"),
            "duration": (d.get("timelength") or 0) / 1000.0,
        }

    def videoshot(self, bvid: str, cid: int) -> dict[str, Any]:
        data = self._get(
            "https://api.bilibili.com/x/player/videoshot",
            {"bvid": bvid, "cid": cid, "index": 1},
        )
        return data.get("data") or {}

    def download(self, url: str, dest: Path, referer: str = "https://www.bilibili.com/") -> Path:
        if url.startswith("//"):
            url = "https:" + url
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with self.s.get(
            url, headers={"Referer": referer}, stream=True, timeout=60
        ) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in r.iter_content(1 << 16):
                    if chunk:
                        f.write(chunk)
        tmp.replace(dest)
        return dest


# --------------------------------------------------------------------------- #
# 抽帧
# --------------------------------------------------------------------------- #
def _ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            "缺少 imageio-ffmpeg。先跑: venv/bin/pip install imageio-ffmpeg"
        ) from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


def grab_frame(url: str, seconds: float, dest: Path, referer: str,
               timeout: int = 180) -> Path:
    """用 ffmpeg 输入 seek 抓单帧；url 支持 B 站 mp4/dash（走 HTTP range）。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = f"Referer: {referer}\r\nUser-Agent: {UA}\r\n"
    cmd = [
        _ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin",
        "-ss", f"{seconds:.3f}", "-headers", headers, "-i", url,
        "-frames:v", "1", "-q:v", "2", "-y", str(dest),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 or not dest.exists() or dest.stat().st_size == 0:
        raise RuntimeError(
            f"抓帧失败 t={seconds}: rc={proc.returncode} {proc.stderr[-300:]}"
        )
    return dest


# --------------------------------------------------------------------------- #
# storyboard
# --------------------------------------------------------------------------- #
def fetch_storyboard(client: BiliClient, bvid: str, cid: int, out_dir: Path,
                     force: bool = False) -> dict[str, Any]:
    timeline_path = out_dir / "timeline.json"
    if timeline_path.exists() and not force:
        _log(f"[storyboard] 已存在: {timeline_path}")
        return _json_read(timeline_path)

    shot = client.videoshot(bvid, cid)
    sprites = shot.get("image") or []
    index = shot.get("index") or []
    x_len = int(shot.get("img_x_len") or 10)
    y_len = int(shot.get("img_y_len") or 10)
    x_size = int(shot.get("img_x_size") or 480)
    y_size = int(shot.get("img_y_size") or 270)
    if not sprites:
        raise RuntimeError(f"{bvid} 没有 storyboard")

    sprite_dir = out_dir / "sprites"
    thumb_dir = out_dir / "thumbs"
    sprite_dir.mkdir(parents=True, exist_ok=True)
    thumb_dir.mkdir(parents=True, exist_ok=True)

    tiles: list[dict[str, Any]] = []
    tile_i = 0
    for page, url in enumerate(sprites):
        sprite_path = client.download(
            url, sprite_dir / f"sprite_{page + 1:04d}.jpg",
            referer=f"https://www.bilibili.com/video/{bvid}",
        )
        with Image.open(sprite_path) as im:
            im = im.convert("RGB")
            for row in range(y_len):
                for col in range(x_len):
                    if tile_i >= len(index):
                        break
                    box = (col * x_size, row * y_size,
                           (col + 1) * x_size, (row + 1) * y_size)
                    tile = im.crop(box)
                    name = f"{tile_i:05d}_{int(index[tile_i]):06d}.jpg"
                    tile.save(thumb_dir / name, quality=88)
                    tiles.append(
                        {"i": tile_i, "t": float(index[tile_i]), "file": name}
                    )
                    tile_i += 1
        _log(f"[storyboard] page {page + 1}/{len(sprites)} -> {tile_i} tiles")
    tiles.sort(key=lambda x: x["t"])
    result = {
        "bvid": bvid,
        "cid": cid,
        "sprite_count": len(sprites),
        "tile_count": len(tiles),
        "index_count": len(index),
        "tiles": tiles,
    }
    _json_write(timeline_path, result)
    return result


def load_tiles(out_dir: Path) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    tl = _json_read(out_dir / "timeline.json")
    thumbs = out_dir / "thumbs"
    rows: list[dict[str, Any]] = []
    g60: list[np.ndarray] = []
    for t in tl["tiles"]:
        img = Image.open(thumbs / t["file"]).convert("L")
        # 160x90 用于差分；60x34 用于更快的中值/边缘
        g = np.asarray(img.resize((160, 90), Image.BILINEAR), dtype=np.float32)
        g60.append(np.asarray(img.resize((60, 34), Image.BILINEAR), dtype=np.float32))
        rows.append(t)
    return rows, g60


# --------------------------------------------------------------------------- #
# analyze：在缩略图时间线上找“长静止段”
# --------------------------------------------------------------------------- #
@dataclass
class Run:
    start_t: float
    end_t: float
    n: int
    mean_diff: float
    edge: float
    novelty: float
    rep_file: str
    rep_t: float
    score: float


def _block_diff(a: np.ndarray, b: np.ndarray, grid=(8, 5)) -> float:
    """返回“稳定块占比”：分块后块内平均绝对差 < 阈值的块比例。"""
    gh, gw = grid
    h, w = a.shape
    bh, bw = h // gh, w // gw
    frac = 0.0
    for gy in range(gh):
        for gx in range(gw):
            sub_a = a[gy * bh:(gy + 1) * bh, gx * bw:(gx + 1) * bw]
            sub_b = b[gy * bh:(gy + 1) * bh, gx * bw:(gx + 1) * bw]
            if float(np.mean(np.abs(sub_a - sub_b))) < 9.0:
                frac += 1.0
    return frac / (gh * gw)


def _edge_density(gray: np.ndarray) -> float:
    gx = np.abs(np.diff(gray, axis=1)).mean()
    gy = np.abs(np.diff(gray, axis=0)).mean()
    return float(gx + gy) / 2.0


def analyze_storyboard(out_dir: Path, min_run: int = 3, min_duration: float = 20.0,
                       stable_frac: float = 0.72) -> list[Run]:
    rows, g60 = load_tiles(out_dir)
    n = len(rows)
    if n < 3:
        return []

    diffs: list[float] = [0.0]
    stables: list[float] = [1.0]
    edges: list[float] = []
    for i in range(n):
        edges.append(_edge_density(g60[i]))
        if i == 0:
            continue
        diffs.append(float(np.mean(np.abs(g60[i] - g60[i - 1]))))
        stables.append(_block_diff(g60[i], g60[i - 1]))

    edge_med = float(np.median(edges)) or 1.0
    runs: list[Run] = []
    i = 1
    while i < n:
        if not (stables[i] >= stable_frac or diffs[i] < 6.0):
            i += 1
            continue
        j = i
        while j + 1 < n and (stables[j + 1] >= stable_frac or diffs[j + 1] < 6.0):
            j += 1
        length = j - i + 1
        dur = rows[j]["t"] - rows[i - 1]["t"]
        if length >= min_run and dur >= min_duration:
            rep = i + (j - i) // 2
            # novelty：与静止段开始前 2 张比，变化越大越像“新东西出现”
            base = max(0, i - 2)
            novelty = float(np.mean(np.abs(g60[rep] - g60[base])))
            edge_ratio = float(np.mean(edges[i:j + 1])) / edge_med
            score = (
                math.log1p(dur / 30.0)
                * max(0.3, min(edge_ratio, 3.0))
                * max(0.3, min(novelty / 12.0, 3.0))
            )
            runs.append(
                Run(
                    start_t=float(rows[i - 1]["t"]),
                    end_t=float(rows[j]["t"]),
                    n=length,
                    mean_diff=float(np.mean(diffs[i:j + 1])),
                    edge=float(np.mean(edges[i:j + 1])),
                    novelty=novelty,
                    rep_file=rows[rep]["file"],
                    rep_t=float(rows[rep]["t"]),
                    score=score,
                )
            )
            i = j + 1
        else:
            i = j + 1
    runs.sort(key=lambda r: r.score, reverse=True)
    return runs


def build_sheet(images: list[Path], dest: Path, cols: int = 5,
                cell=(320, 180), labels: list[str] | None = None) -> Path:
    if not images:
        raise SystemExit("没有可拼的图")
    rows = math.ceil(len(images) / cols)
    cw, ch = cell
    label_h = 18
    sheet = Image.new("RGB", (cols * cw, rows * (ch + label_h)), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    for idx, path in enumerate(images):
        r, c = divmod(idx, cols)
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((cw, ch))
            x = c * cw + (cw - im.width) // 2
            y = r * (ch + label_h) + (ch - im.height) // 2
            sheet.paste(im, (x, y))
        if labels and idx < len(labels):
            draw.text((c * cw + 4, r * (ch + label_h) + ch + 2), labels[idx], fill=(230, 230, 230))
    dest.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dest, quality=90)
    return dest


# --------------------------------------------------------------------------- #
# 命令
# --------------------------------------------------------------------------- #
def cmd_list(args: argparse.Namespace) -> None:
    if CATALOG_PATH.exists() and not args.refresh:
        cat = _json_read(CATALOG_PATH)
        _log(f"[list] 缓存: {CATALOG_PATH} ({cat['count']} 个)")
        _print_catalog_stats(cat)
        return

    client = BiliClient(args.cookie)
    raw = client.space_videos(args.mid, limit=args.limit)
    videos = []
    for v in raw:
        try:
            secs = parse_hms(v.get("length") or "0")
        except Exception:  # noqa: BLE001
            secs = 0
        videos.append(
            {
                "bvid": v.get("bvid"),
                "aid": v.get("aid"),
                "title": v.get("title"),
                "seconds": secs,
                "length": v.get("length"),
                "created": v.get("created"),
                "pic": v.get("pic"),
                "description": v.get("description"),
                "play": v.get("play"),
                "comment": v.get("comment"),
                "typeid": v.get("typeid"),
            }
        )
    cat = {
        "mid": args.mid,
        "fetched_at": time.time(),
        "count": len(videos),
        "videos": videos,
    }
    _json_write(CATALOG_PATH, cat)
    _log(f"[list] 写入 {CATALOG_PATH} ({len(videos)} 个)")
    _print_catalog_stats(cat)


def _print_catalog_stats(cat: dict[str, Any]) -> None:
    videos = cat.get("videos") or []
    total_h = sum(v.get("seconds", 0) for v in videos) / 3600.0
    times = [v["created"] for v in videos if v.get("created")]
    _log(f"  视频数: {len(videos)}")
    _log(f"  总时长: {total_h:.1f} 小时")
    if times:
        lo, hi = min(times), max(times)
        _log(f"  时间范围: {time.strftime('%Y-%m-%d', time.localtime(lo))} ~ "
             f"{time.strftime('%Y-%m-%d', time.localtime(hi))}")
    _log(f"  平均时长: {(total_h * 3600 / max(1, len(videos))) / 60:.0f} 分钟")


def cmd_probe(args: argparse.Namespace) -> None:
    client = BiliClient(args.cookie)
    pages = client.pagelist(args.bvid)
    if not pages:
        raise SystemExit(f"{args.bvid} 没有分P")
    page = pages[args.page - 1] if args.page <= len(pages) else pages[0]
    cid = page["cid"]
    duration = float(page.get("duration") or 0)
    out_dir = _video_dir(args.bvid) / f"p{page['page']}" / "probe"
    out_dir.mkdir(parents=True, exist_ok=True)

    stream = client.play_url(args.bvid, cid, qn=args.qn)
    _log(f"[probe] {args.bvid} p{page['page']} cid={cid} 时长={fmt_hms(duration)} "
         f"quality={stream['quality']} format={stream['format']}")

    if args.at:
        times = [parse_hms(x) for x in args.at.split(",") if x.strip()]
    else:
        times = list(np.arange(0, max(1.0, duration - 1.0), args.interval, dtype=float))
        times = [float(t) for t in times]
    times = [t for t in times if 0 <= t < duration]
    _log(f"[probe] 抽 {len(times)} 帧: {', '.join(fmt_hms(t) for t in times[:12])}"
         + (" ..." if len(times) > 12 else ""))

    ref = f"https://www.bilibili.com/video/{args.bvid}"
    results: list[dict[str, Any]] = []

    def work(t: float) -> dict[str, Any]:
        name = f"{int(round(t)):07d}_{fmt_hms(t).replace(':', '-')}.jpg"
        dest = out_dir / name
        if not dest.exists():
            grab_frame(stream["url"], t, dest, ref)
        return {"t": t, "file": name, "size": dest.stat().st_size}

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(work, t): t for t in times}
        for fut in as_completed(futures):
            t = futures[fut]
            try:
                r = fut.result()
                results.append(r)
                _log(f"  ok {fmt_hms(t)} -> {r['file']} ({r['size'] // 1024} KB)")
            except Exception as exc:  # noqa: BLE001
                _log(f"  FAIL {fmt_hms(t)}: {exc}")
    results.sort(key=lambda x: x["t"])
    _json_write(
        out_dir / "probe.json",
        {"bvid": args.bvid, "cid": cid, "duration": duration,
         "quality": stream["quality"], "interval": args.interval, "frames": results},
    )
    if results:
        build_sheet(
            [out_dir / r["file"] for r in results],
            out_dir / "contact.jpg",
            cols=min(4, len(results)),
            cell=(400, 225),
            labels=[fmt_hms(r["t"]) for r in results],
        )
        _log(f"[probe] 联系表: {out_dir / 'contact.jpg'}")


def cmd_storyboard(args: argparse.Namespace) -> None:
    client = BiliClient(args.cookie)
    pages = client.pagelist(args.bvid)
    if not pages:
        raise SystemExit(f"{args.bvid} 没有分P")
    page = pages[args.page - 1] if args.page <= len(pages) else pages[0]
    out_dir = _video_dir(args.bvid) / f"p{page['page']}" / "storyboard"
    result = fetch_storyboard(client, args.bvid, page["cid"], out_dir, force=args.force)
    _log(f"[storyboard] {result['tile_count']} 张缩略图 -> {out_dir}")
    if args.analyze:
        _analyze_and_report(out_dir, args)


def _analyze_and_report(out_dir: Path, args: argparse.Namespace) -> None:
    runs = analyze_storyboard(out_dir, min_run=args.min_run)
    if getattr(args, "wd14", False):
        runs = _filter_by_tags(out_dir, runs)
    if getattr(args, "head", False):
        runs = _filter_by_head(out_dir, runs)
    _log(f"[analyze] 候选静止段 {len(runs)} 个")
    for r in runs[: args.top]:
        _log(f"  {fmt_hms(r.start_t)} ~ {fmt_hms(r.end_t)} "
             f"({r.end_t - r.start_t:.0f}s, n={r.n}) "
             f"diff={r.mean_diff:.1f} edge={r.edge:.2f} nov={r.novelty:.1f} "
             f"score={r.score:.2f}")
    cand_dir = out_dir / "candidates"
    cand_dir.mkdir(exist_ok=True)
    picked = []
    labels = []
    for idx, r in enumerate(runs[: args.top]):
        src = out_dir / "thumbs" / r.rep_file
        dst = cand_dir / f"{idx:03d}_{int(r.rep_t):06d}.jpg"
        dst.write_bytes(src.read_bytes())
        picked.append(dst)
        labels.append(f"{fmt_hms(r.start_t)}-{fmt_hms(r.end_t)} s={r.score:.1f}")
    if picked:
        sheet = build_sheet(picked, out_dir / "candidates_contact.jpg",
                            cols=4, cell=(480, 270), labels=labels)
        _log(f"[analyze] 候选联系表: {sheet}")
    _json_write(
        out_dir / "candidates.json",
        {"thresholds": {"min_run": args.min_run}, "runs": [asdict(r) for r in runs]},
    )


def cmd_analyze(args: argparse.Namespace) -> None:
    out_dir = Path(args.dir)
    if not (out_dir / "timeline.json").exists():
        raise SystemExit(f"{out_dir} 没有 timeline.json")
    _analyze_and_report(out_dir, args)


def cmd_scan(args: argparse.Namespace) -> None:
    """对一个视频的全部分P跑 storyboard + 静止段分析，跨分P汇总。"""
    client = BiliClient(args.cookie)
    pages = client.pagelist(args.bvid)
    if not pages:
        raise SystemExit(f"{args.bvid} 没有分P")
    if args.pages:
        wanted = set()
        for chunk in args.pages.split(","):
            if "-" in chunk:
                a, b = chunk.split("-", 1)
                wanted.update(range(int(a), int(b) + 1))
            else:
                wanted.add(int(chunk))
        pages = [p for p in pages if p.get("page") in wanted]
    _log(f"[scan] {args.bvid} 共 {len(pages)} 个分P")

    offsets: dict[int, float] = {}
    acc = 0.0
    for p in client.pagelist(args.bvid):
        offsets[p.get("page")] = acc
        acc += float(p.get("duration") or 0)

    all_runs: list[dict[str, Any]] = []
    for p in pages:
        page_no = int(p.get("page") or 1)
        out_dir = _video_dir(args.bvid) / f"p{page_no}" / "storyboard"
        try:
            fetch_storyboard(client, args.bvid, p["cid"], out_dir)
            runs = analyze_storyboard(out_dir, min_run=args.min_run)
            if getattr(args, "head", False):
                runs = _filter_by_head(out_dir, runs)
        except Exception as exc:  # noqa: BLE001
            _log(f"[scan] p{page_no} FAIL: {exc}")
            continue
        off = offsets.get(page_no, 0.0)
        for r in runs:
            all_runs.append(
                {
                    "page": page_no,
                    "offset": off,
                    "start_t": r.start_t,
                    "end_t": r.end_t,
                    "global_start": off + r.start_t,
                    "global_end": off + r.end_t,
                    "n": r.n,
                    "mean_diff": r.mean_diff,
                    "edge": r.edge,
                    "novelty": r.novelty,
                    "score": r.score,
                    "rep_file": r.rep_file,
                    "rep_t": r.rep_t,
                    "dir": str(out_dir),
                }
            )
        _log(f"[scan] p{page_no}: {len(runs)} 段 (累计 {len(all_runs)})")

    all_runs.sort(key=lambda r: r["score"], reverse=True)
    _json_write(_video_dir(args.bvid) / "scan.json", all_runs)
    _log(f"[scan] 候选 {len(all_runs)} 段，Top {min(args.top, len(all_runs))}:")
    picked: list[Path] = []
    labels: list[str] = []
    cand_dir = _video_dir(args.bvid) / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    for idx, r in enumerate(all_runs[: args.top]):
        _log(f"  p{r['page']} {fmt_hms(r['start_t'])}~{fmt_hms(r['end_t'])} "
             f"(全片 {fmt_hms(r['global_start'])}) "
             f"score={r['score']:.2f} diff={r['mean_diff']:.1f} nov={r['novelty']:.1f}")
        src = Path(r["dir"]) / "thumbs" / r["rep_file"]
        dst = cand_dir / f"{idx:03d}_p{r['page']}_{int(r['rep_t']):06d}.jpg"
        if src.exists():
            dst.write_bytes(src.read_bytes())
            picked.append(dst)
            labels.append(f"p{r['page']} {fmt_hms(r['start_t'])}")
    if picked:
        sheet = build_sheet(picked, _video_dir(args.bvid) / "candidates_contact.jpg",
                            cols=4, cell=(480, 270), labels=labels)
        _log(f"[scan] 联系表: {sheet}")



def _white_block_ratio(img: Image.Image, x0: float = 0.40, y0: float = 0.45,
                       block: int = 16, thresh: int = 238) -> float:
    """右下角“纯白块”占比：白底聊天框会很高，插画纹理不会。"""
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    h, w = arr.shape[:2]
    roi = arr[int(h * y0):, int(w * x0):]
    if roi.size == 0:
        return 0.0
    bh = roi.shape[0] // block * block
    bw = roi.shape[1] // block * block
    if bh == 0 or bw == 0:
        return 0.0
    blocks = roi[:bh, :bw].reshape(bh // block, block, bw // block, block, 3)
    white = (blocks > thresh).all(axis=(1, 3, 4))
    return float(white.mean())


def _sharpness(img: Image.Image) -> float:
    g = np.asarray(img.convert("L").resize((640, 360), Image.BILINEAR), dtype=np.float32)
    return float(np.mean(np.abs(np.diff(g, axis=0))) + np.mean(np.abs(np.diff(g, axis=1))))


def cmd_capture(args: argparse.Namespace) -> None:
    client = BiliClient(args.cookie)
    pages = client.pagelist(args.bvid)
    if not pages:
        raise SystemExit(f"{args.bvid} 没有分P")
    page = pages[args.page - 1] if args.page <= len(pages) else pages[0]
    cid = page["cid"]
    duration = float(page.get("duration") or 0)
    start = parse_hms(args.start) if args.start else 0.0
    end = parse_hms(args.end) if args.end else duration
    end = min(end, duration)
    count = max(1, args.count)
    times = list(np.linspace(start, end, count)) if count > 1 else [start]

    out_dir = _video_dir(args.bvid) / f"p{page['page']}" / (
        "capture" if not args.tag else f"capture_{args.tag}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    stream = client.play_url(args.bvid, cid, qn=args.qn)
    _log(f"[capture] {args.bvid} p{page['page']} {fmt_hms(start)}~{fmt_hms(end)} "
         f"抽 {count} 帧 quality={stream['quality']}")
    ref = f"https://www.bilibili.com/video/{args.bvid}"

    def work(t: float) -> dict[str, Any]:
        name = f"{int(round(t)):07d}_{fmt_hms(t).replace(':', '-')}.jpg"
        dest = out_dir / name
        if not dest.exists():
            grab_frame(stream["url"], t, dest, ref)
        return {"t": t, "file": name}

    raw: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(work, float(t)) for t in times]
        for fut in as_completed(futures):
            try:
                raw.append(fut.result())
            except Exception as exc:  # noqa: BLE001
                _log(f"  FAIL: {exc}")
    raw.sort(key=lambda r: r["t"])

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from studio.services.preprocess.head_mask import HeadDetector

    det = HeadDetector()
    rows: list[dict[str, Any]] = []
    for r in raw:
        path = out_dir / r["file"]
        selected = path
        if args.crop:
            box = [float(x) for x in args.crop.split(",")]
            with Image.open(path) as im:
                w, h = im.size
                cropped = im.crop(
                    (int(box[0] * w), int(box[1] * h),
                     int(box[2] * w), int(box[3] * h))
                )
                crop_path = path.with_name(path.stem + "_crop.jpg")
                cropped.save(crop_path, quality=95)
            selected = crop_path
        with Image.open(selected) as im:
            im.load()
            white = _white_block_ratio(im)
            sharp = _sharpness(im)
            (w, h), heads = det.detect(selected, confidence=0.35, iou_threshold=0.7)
        best_head = None
        for d in heads:
            x1, y1, x2, y2 = d["box"]
            bh, bw = (y2 - y1) / h, (x2 - x1) / w
            cx = ((x1 + x2) / 2) / w
            cand = {"bh": bh, "bw": bw, "cx": cx, "conf": float(d["score"])}
            if best_head is None or cand["bh"] > best_head["bh"]:
                best_head = cand
        head_h = best_head["bh"] if best_head else 0.0
        score = head_h * max(0.1, 1.0 - white * 1.8) * (0.3 + min(sharp / 30.0, 2.0))
        rows.append({**r, "selected": selected.name, "white": white, "sharp": sharp,
                     "head": best_head, "score": score})

    rows.sort(key=lambda r: r["score"], reverse=True)
    _json_write(out_dir / "capture.json", rows)
    for r in rows:
        _log(f"  {fmt_hms(r['t'])}  score={r['score']:.2f} "
             f"headH={r['head']['bh'] if r['head'] else 0:.2f} "
             f"white={r['white']:.3f} sharp={r['sharp']:.1f}  {r['selected']}")
    if rows:
        best = rows[0]
        import shutil
        shutil.copyfile(out_dir / best["selected"], out_dir / "best.jpg")
        _log(f"[capture] 最佳: {fmt_hms(best['t'])} -> {out_dir / 'best.jpg'}")
        build_sheet([out_dir / r["selected"] for r in rows], out_dir / "contact.jpg",
                    cols=min(4, len(rows)), cell=(480, 270),
                    labels=[f"{fmt_hms(r['t'])} s={r['score']:.1f} w={r['white']:.2f}"
                            for r in rows])
        _log(f"[capture] 联系表: {out_dir / 'contact.jpg'}")


def cmd_sheet(args: argparse.Namespace) -> None:
    src = Path(args.dir)
    images = sorted(
        p for p in src.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if args.limit:
        images = images[: args.limit]
    dest = Path(args.out) if args.out else src / "sheet.jpg"
    build_sheet(images, dest, cols=args.cols, cell=(args.cell_w, args.cell_h))
    _log(f"[sheet] {len(images)} 张 -> {dest}")


def cmd_search(args: argparse.Namespace) -> None:
    if not CATALOG_PATH.exists():
        raise SystemExit("先跑 list")
    cat = _json_read(CATALOG_PATH)
    videos = cat.get("videos") or []
    keywords = [k for k in (args.title or "").split() if k]
    since = parse_hms(args.since) if args.since else None
    until = parse_hms(args.until) if args.until else None

    def hit(v: dict[str, Any]) -> bool:
        title = v.get("title") or ""
        if keywords and not all(k.lower() in title.lower() for k in keywords):
            return False
        if args.date:
            day = time.strftime("%Y-%m-%d", time.localtime(v.get("created") or 0))
            if day != args.date:
                return False
        if since is not None and (v.get("created") or 0) < since:
            return False
        if until is not None and (v.get("created") or 0) > until:
            return False
        return True

    rows = [v for v in videos if hit(v)]
    rows.sort(key=lambda v: v.get("created") or 0, reverse=True)
    if args.min_minutes:
        rows = [v for v in rows if (v.get("seconds") or 0) >= args.min_minutes * 60]
    _log(f"[search] {len(rows)} 个匹配")
    for v in rows[: args.limit]:
        day = time.strftime("%Y-%m-%d %H:%M", time.localtime(v.get("created") or 0))
        _log(f"  {v['bvid']}  {fmt_hms(v.get('seconds') or 0):>8}  {day}  {v.get('title')}")
    if len(rows) > args.limit:
        _log(f"  ... 还有 {len(rows) - args.limit} 个，调大 --limit")


# --------------------------------------------------------------------------- #
# 元数据索引：搜索接口按 UP 名翻页 -> 分P 名
# --------------------------------------------------------------------------- #
SEARCH_INDEX_PATH = DATA_ROOT / "search_index.json"
META_PATH = DATA_ROOT / "meta.json"
PARTS_DIR = DATA_ROOT / "parts"
SHORTLIST_PATH = DATA_ROOT / "shortlist.json"

# 权重越高越可疑；生日回是主要来源
SHORTLIST_KEYWORDS: dict[str, float] = {
    "生日": 10, "生诞": 10, "生日回": 10,
    "新衣": 6, "新衣服": 6, "新衣装": 6, "换装": 5, "新装": 5, "衣装": 4,
    "新模型": 7, "新皮": 6, "皮套": 5, "新发型": 4,
    "立绘": 6, "模型": 5, "3d": 4, "3D": 4,
    "披露": 6, "发表": 4, "公布": 4, "公开": 3,
    "周年": 5, "纪念": 4, "出道": 4, "半周年": 4, "一周年": 5,
    "万圣": 6, "万圣节": 6, "圣诞": 5, "圣诞节": 5,
    "新年": 4, "元旦": 4, "春节": 4, "情人节": 5, "白色情人节": 5,
    "七夕": 4, "中秋": 3, "夏祭": 4,
    "泳装": 5, "泳衣": 5, "浴衣": 4, "和服": 4, "婚纱": 5,
    "礼服": 3, "制服": 3, "校服": 3, "jk": 2, "女仆": 3, "猫耳": 2, "兔耳": 2,
    "新3d": 6, "3d披露": 7, "模型展示": 5, "发布会": 4, "新曲": 3,
    "鉴赏": 2, "看板": 2, "设定": 2, "翻唱": 1,
}


def _search_uploader(client: BiliClient, mid: int, up_name: str,
                     max_pages: int = 40, delay: float = 0.8) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    page = 1
    while page <= max_pages:
        data = client._get(
            "https://api.bilibili.com/x/web-interface/wbi/search/type",
            {
                "search_type": "video",
                "keyword": up_name,
                "page": page,
                "page_size": 30,
                "order": "pubdate",
            },
            wbi=True,
        )
        d = data.get("data") or {}
        res = d.get("result") or []
        if not res:
            break
        for x in res:
            if x.get("mid") != mid:
                continue
            bvid = x.get("bvid")
            if not bvid:
                continue
            title = re.sub(r"<[^>]+>", "", x.get("title") or "")
            seen[bvid] = {
                "bvid": bvid,
                "title": title,
                "pubdate": x.get("pubdate"),
                "duration": x.get("duration"),
                "author": x.get("author"),
                "play": x.get("play"),
                "description": re.sub(r"<[^>]+>", "", x.get("description") or ""),
            }
        total_pages = int(d.get("numPages") or 0)
        _log(f"[index] page {page}/{total_pages or '?'} +{len(res)} (累计 {len(seen)})")
        if total_pages and page >= total_pages:
            break
        page += 1
        time.sleep(delay)
    rows = sorted(seen.values(), key=lambda v: v.get("pubdate") or 0, reverse=True)
    return rows


def cmd_index(args: argparse.Namespace) -> None:
    if SEARCH_INDEX_PATH.exists() and not args.refresh:
        rows = _json_read(SEARCH_INDEX_PATH)
        _log(f"[index] 缓存: {len(rows)} 条 -> {SEARCH_INDEX_PATH}")
        return
    client = BiliClient(args.cookie)
    rows = _search_uploader(client, args.mid, args.up_name,
                            max_pages=args.max_pages, delay=args.delay)
    _json_write(SEARCH_INDEX_PATH, rows)
    _log(f"[index] 写入 {len(rows)} 条 -> {SEARCH_INDEX_PATH}")


def cmd_parts(args: argparse.Namespace) -> None:
    client = BiliClient(args.cookie)
    for bvid in args.bvid:
        pages = client.pagelist(bvid)
        _log(f"== {bvid}  {len(pages)} 个分P")
        for p in pages:
            _log(f"  p{p.get('page')}  cid={p.get('cid')}  "
                 f"{fmt_hms(p.get('duration') or 0)}  {p.get('part')}")


def _fetch_parts_one(bvid: str, client: BiliClient) -> dict[str, Any]:
    cache = PARTS_DIR / f"{bvid}.json"
    if cache.exists():
        try:
            return _json_read(cache)
        except Exception:  # noqa: BLE001
            pass
    pages = client.pagelist(bvid)
    value = {
        "bvid": bvid,
        "parts": [
            {
                "page": p.get("page"),
                "cid": p.get("cid"),
                "duration": p.get("duration"),
                "part": p.get("part"),
            }
            for p in pages
        ],
    }
    _json_write(cache, value)
    return value


def cmd_metadata(args: argparse.Namespace) -> None:
    if not SEARCH_INDEX_PATH.exists():
        raise SystemExit("先跑 index")
    rows = _json_read(SEARCH_INDEX_PATH)
    if args.limit:
        rows = rows[: args.limit]
    if META_PATH.exists() and not args.refresh:
        meta = {m["bvid"]: m for m in _json_read(META_PATH)}
    else:
        meta = {}
    todo = [r for r in rows if r["bvid"] not in meta or args.refresh]
    _log(f"[meta] 待补分P: {len(todo)} / {len(rows)}")

    tls = threading.local()

    def client() -> BiliClient:
        c = getattr(tls, "client", None)
        if c is None:
            c = BiliClient(args.cookie)
            tls.client = c
        return c

    done = 0

    def work(row: dict[str, Any]) -> dict[str, Any]:
        parts = _fetch_parts_one(row["bvid"], client())
        return {**row, **parts}

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(work, r): r for r in todo}
        for fut in as_completed(futures):
            r = futures[fut]
            try:
                meta[r["bvid"]] = fut.result()
                done += 1
                if done % 25 == 0 or done == len(todo):
                    _log(f"[meta] {done}/{len(todo)}")
                    _json_write(META_PATH, sorted(meta.values(),
                                                  key=lambda v: v.get("pubdate") or 0,
                                                  reverse=True))
            except Exception as exc:  # noqa: BLE001
                _log(f"[meta] FAIL {r['bvid']}: {exc}")
    _json_write(META_PATH, sorted(meta.values(),
                                  key=lambda v: v.get("pubdate") or 0, reverse=True))
    _log(f"[meta] 写入 {len(meta)} 条 -> {META_PATH}")


def _load_tagger():
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from studio.services.tagging.wd14 import WD14Tagger

    tagger = WD14Tagger()
    tagger.prepare()
    return tagger


def _tag_images(images: list[Path], batch_note: str = "") -> dict[str, dict[str, Any]]:
    tagger = _load_tagger()
    out: dict[str, dict[str, Any]] = {}
    for res in tagger.tag(images):
        key = Path(res.get("image") or "").name
        out[key] = {
            "tags": res.get("tags") or [],
            "scores": res.get("raw_scores") or {},
            "error": res.get("error"),
        }
    _log(f"[tag] {len(out)} 张{batch_note}")
    return out


def cmd_tag(args: argparse.Namespace) -> None:
    src = Path(args.dir)
    images = sorted(
        p for p in src.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if args.limit:
        images = images[: args.limit]
    if not images:
        raise SystemExit(f"{src} 里没有图")
    tags = _tag_images(images)
    _json_write(src / "tags.json", tags)
    for name, r in tags.items():
        ts = r["tags"]
        person = [t for t in ts if t in {"1girl", "1boy", "solo", "2girls", "multiple_girls"}]
        body = [t for t in ts if t in {"full_body", "standing", "cowboy_shot", "character"}]
        _log(f"  {name}: person={person} body={body} top={ts[:6]}")


def _filter_by_tags(out_dir: Path, runs: list[Run], min_person: bool = True) -> list[Run]:
    if not runs:
        return runs
    paths = [out_dir / "thumbs" / r.rep_file for r in runs]
    tags = _tag_images(paths, " (立绘语义过滤)")
    kept: list[Run] = []
    for r in runs:
        info = tags.get(Path(r.rep_file).name) or {}
        ts = set(info.get("tags") or [])
        has_person = bool(ts & {"1girl", "1boy", "solo", "2girls", "multiple_girls"})
        has_body = bool(ts & {"full_body", "standing", "cowboy_shot"})
        if min_person and not has_person:
            continue
        if has_body:
            r.score *= 1.3
        kept.append(r)
    kept.sort(key=lambda r: r.score, reverse=True)
    _log(f"[tag] 语义过滤: {len(runs)} -> {len(kept)}")
    return kept


def _filter_by_head(out_dir: Path, runs: list[Run], min_head_ratio: float = 0.15,
                    min_score: float = 0.35) -> list[Run]:
    if not runs:
        return runs
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from studio.services.preprocess.head_mask import HeadDetector

    det = HeadDetector()
    kept: list[Run] = []
    for r in runs:
        path = out_dir / "thumbs" / r.rep_file
        try:
            (w, h), heads = det.detect(path, confidence=min_score, iou_threshold=0.7)
        except Exception:  # noqa: BLE001
            continue
        for d in heads:
            x1, y1, x2, y2 = d["box"]
            bh, bw = (y2 - y1) / h, (x2 - x1) / w
            cx, cy = ((x1 + x2) / 2) / w, ((y1 + y2) / 2) / h
            if max(bh, bw) < min_head_ratio:
                continue
            if not (0.25 <= cx <= 0.75 and cy <= 0.55):
                continue
            r.score *= 1.4
            kept.append(r)
            break
    kept.sort(key=lambda r: r.score, reverse=True)
    _log(f"[head] 大头过滤: {len(runs)} -> {len(kept)}")
    return kept


def cmd_headscan(args: argparse.Namespace) -> None:
    """逐张 storyboard 缩略图跑头检测，找“大头居中”的连续段。"""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from studio.services.preprocess.head_mask import HeadDetector

    client = BiliClient(args.cookie)
    pages = client.pagelist(args.bvid)
    if args.pages:
        wanted: set[int] = set()
        for chunk in args.pages.split(","):
            if "-" in chunk:
                a, b = chunk.split("-", 1)
                wanted.update(range(int(a), int(b) + 1))
            else:
                wanted.add(int(chunk))
        pages = [p for p in pages if p.get("page") in wanted]

    offsets: dict[int, float] = {}
    acc = 0.0
    for p in client.pagelist(args.bvid):
        offsets[p.get("page")] = acc
        acc += float(p.get("duration") or 0)

    det = HeadDetector()
    segments: list[dict[str, Any]] = []
    for p in pages:
        page_no = int(p.get("page") or 1)
        out_dir = _video_dir(args.bvid) / f"p{page_no}" / "storyboard"
        try:
            tl = fetch_storyboard(client, args.bvid, p["cid"], out_dir)
        except Exception as exc:  # noqa: BLE001
            _log(f"[headscan] p{page_no} FAIL: {exc}")
            continue
        rows: list[dict[str, Any]] = []
        hit_flags: list[bool] = []
        for t in tl["tiles"]:
            path = out_dir / "thumbs" / t["file"]
            try:
                (w, h), heads = det.detect(path, confidence=args.min_conf,
                                           iou_threshold=0.7)
            except Exception:  # noqa: BLE001
                hit_flags.append(False)
                continue
            best = None
            for d in heads:
                x1, y1, x2, y2 = d["box"]
                bh, bw = (y2 - y1) / h, (x2 - x1) / w
                cx, cy = ((x1 + x2) / 2) / w, ((y1 + y2) / 2) / h
                if max(bh, bw) < args.min_head:
                    continue
                if not (0.25 <= cx <= 0.75 and cy <= 0.55):
                    continue
                cand = {"bh": bh, "bw": bw, "cx": cx, "cy": cy,
                        "conf": float(d["score"])}
                if best is None or cand["bh"] > best["bh"]:
                    best = cand
            rows.append({"t": t["t"], "file": t["file"], "head": best})
            hit_flags.append(best is not None)

        # 连续命中段（允许中间空 1 张）
        i = 0
        while i < len(rows):
            if not hit_flags[i]:
                i += 1
                continue
            j = i
            gap = 0
            while j + 1 < len(rows):
                if hit_flags[j + 1]:
                    j += 1
                    gap = 0
                elif gap < 1:
                    j += 1
                    gap += 1
                else:
                    break
            seg_rows = [r for r in rows[i:j + 1] if r["head"]]
            if seg_rows and (rows[j]["t"] - rows[i]["t"]) >= args.min_duration:
                best_row = max(seg_rows, key=lambda r: r["head"]["bh"])
                segments.append(
                    {
                        "page": page_no,
                        "offset": offsets.get(page_no, 0.0),
                        "start_t": rows[i]["t"],
                        "end_t": rows[j]["t"],
                        "global_start": offsets.get(page_no, 0.0) + rows[i]["t"],
                        "global_end": offsets.get(page_no, 0.0) + rows[j]["t"],
                        "rep_file": best_row["file"],
                        "rep_t": best_row["t"],
                        "head": best_row["head"],
                        "dir": str(out_dir),
                    }
                )
            i = j + 1
        _log(f"[headscan] p{page_no}: {sum(hit_flags)}/{len(rows)} 命中")

    segments.sort(key=lambda s: s["global_start"])
    _json_write(_video_dir(args.bvid) / "headscan.json", segments)
    _log(f"[headscan] 共 {len(segments)} 段：")
    picked: list[Path] = []
    labels: list[str] = []
    cand_dir = _video_dir(args.bvid) / "head_candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    for idx, s in enumerate(segments[: args.top]):
        _log(f"  p{s['page']} {fmt_hms(s['start_t'])}~{fmt_hms(s['end_t'])} "
             f"(全片 {fmt_hms(s['global_start'])}) headH={s['head']['bh']:.2f}")
        src = Path(s["dir"]) / "thumbs" / s["rep_file"]
        dst = cand_dir / f"{idx:03d}_p{s['page']}_{int(s['rep_t']):06d}.jpg"
        if src.exists():
            dst.write_bytes(src.read_bytes())
            picked.append(dst)
            labels.append(f"p{s['page']} {fmt_hms(s['start_t'])}")
    if picked:
        sheet = build_sheet(picked, _video_dir(args.bvid) / "head_candidates_contact.jpg",
                            cols=4, cell=(480, 270), labels=labels)
        _log(f"[headscan] 联系表: {sheet}")


def cmd_shortlist(args: argparse.Namespace) -> None:
    source = META_PATH if META_PATH.exists() else SEARCH_INDEX_PATH
    if not source.exists():
        raise SystemExit("先跑 index / metadata")
    rows = _json_read(source)
    terms = {k.lower(): v for k, v in SHORTLIST_KEYWORDS.items()}
    if args.keywords:
        terms = {}
        for k in args.keywords.split(","):
            k = k.strip()
            if k:
                terms[k.lower()] = 5.0

    out: list[dict[str, Any]] = []
    for r in rows:
        haystacks: list[tuple[str, str]] = [("title", r.get("title") or "")]
        for p in r.get("parts") or []:
            haystacks.append((f"p{p.get('page')}", p.get("part") or ""))
        matched: list[str] = []
        score = 0.0
        for where, text in haystacks:
            low = text.lower()
            for kw, weight in terms.items():
                if kw in low:
                    matched.append(f"{kw}@{where}")
                    score += weight
        if score <= 0:
            continue
        if score < args.min_score:
            continue
        out.append(
            {
                "bvid": r.get("bvid"),
                "title": r.get("title"),
                "pubdate": r.get("pubdate"),
                "duration": r.get("duration"),
                "parts": r.get("parts") or [],
                "matched": matched,
                "score": score,
            }
        )
    out.sort(key=lambda v: (v["score"], v.get("pubdate") or 0), reverse=True)
    _json_write(SHORTLIST_PATH, out)
    _log(f"[shortlist] {len(out)} 个可疑，写入 {SHORTLIST_PATH}")
    for v in out[: args.limit]:
        day = time.strftime("%Y-%m-%d", time.localtime(v.get("pubdate") or 0))
        _log(f"  {v['score']:>5.1f}  {v['bvid']}  {day}  {v['duration']:>8}  "
             f"{','.join(v['matched'])[:70]}")
        for p in v["parts"]:
            part = p.get("part") or ""
            if any(k.split("@")[0] in part.lower() for k in v["matched"]):
                _log(f"          p{p.get('page')} {part}")




# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="B 站录播立绘粗筛")
    p.add_argument("--cookie", help="Netscape cookies.txt（需要 1080p 时用）")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("list", help="拉取 UP 主全部投稿")
    sp.add_argument("--mid", type=int, default=DEFAULT_MID)
    sp.add_argument("--limit", type=int, default=0)
    sp.add_argument("--refresh", action="store_true")
    sp.set_defaults(func=cmd_list)

    sp = sub.add_parser("probe", help="按间隔抓全分辨率帧")
    sp.add_argument("bvid")
    sp.add_argument("--page", type=int, default=1)
    sp.add_argument("--interval", type=float, default=1800.0)
    sp.add_argument("--at", help="逗号分隔的时间点，如 42:00,1:02:03")
    sp.add_argument("--qn", type=int, default=64, help="64=720p, 32=480p")
    sp.add_argument("--jobs", type=int, default=4)
    sp.set_defaults(func=cmd_probe)

    sp = sub.add_parser("storyboard", help="下载并切分 storyboard")
    sp.add_argument("bvid")
    sp.add_argument("--page", type=int, default=1)
    sp.add_argument("--force", action="store_true")
    sp.add_argument("--analyze", action="store_true")
    sp.add_argument("--wd14", action="store_true", help="用 WD14 过滤出人物候选")
    sp.add_argument("--min-run", type=int, default=3)
    sp.add_argument("--top", type=int, default=40)
    sp.set_defaults(func=cmd_storyboard)

    sp = sub.add_parser("analyze", help="分析已有 storyboard")
    sp.add_argument("dir")
    sp.add_argument("--wd14", action="store_true", help="用 WD14 过滤出人物候选")
    sp.add_argument("--head", action="store_true", help="用大头检测过滤")
    sp.add_argument("--min-run", type=int, default=3)
    sp.add_argument("--top", type=int, default=40)
    sp.set_defaults(func=cmd_analyze)

    sp = sub.add_parser("scan", help="全部分P跑 storyboard + 汇总候选")
    sp.add_argument("bvid")
    sp.add_argument("--pages", help="如 1-18 或 1,3,5")
    sp.add_argument("--head", action="store_true", help="用大头检测过滤")
    sp.add_argument("--min-run", type=int, default=3)
    sp.add_argument("--top", type=int, default=60)
    sp.set_defaults(func=cmd_scan)

    sp = sub.add_parser("headscan", help="逐缩略图找大头居中段（不依赖全屏静止）")
    sp.add_argument("bvid")
    sp.add_argument("--pages", help="如 1-18 或 1,3,5")
    sp.add_argument("--min-head", type=float, default=0.18)
    sp.add_argument("--min-conf", type=float, default=0.35)
    sp.add_argument("--min-duration", type=float, default=60.0)
    sp.add_argument("--top", type=int, default=60)
    sp.set_defaults(func=cmd_headscan)

    sp = sub.add_parser("capture", help="在时间段内多帧抓取并自动挑最佳")
    sp.add_argument("bvid")
    sp.add_argument("--page", type=int, default=1)
    sp.add_argument("--start")
    sp.add_argument("--end")
    sp.add_argument("--count", type=int, default=12)
    sp.add_argument("--tag", help="同一分P多个作品时用来分目录")
    sp.add_argument("--crop", help="归一化裁剪 x1,y1,x2,y2，如 0,0,0.75,1")
    sp.add_argument("--qn", type=int, default=64)
    sp.add_argument("--jobs", type=int, default=4)
    sp.set_defaults(func=cmd_capture)

    sp = sub.add_parser("tag", help="对目录跑 WD14 并写 tags.json")
    sp.add_argument("dir")
    sp.add_argument("--limit", type=int, default=0)
    sp.set_defaults(func=cmd_tag)

    sp = sub.add_parser("sheet", help="目录拼联系表")
    sp.add_argument("dir")
    sp.add_argument("--out")
    sp.add_argument("--cols", type=int, default=5)
    sp.add_argument("--cell-w", type=int, default=320)
    sp.add_argument("--cell-h", type=int, default=180)
    sp.add_argument("--limit", type=int, default=0)
    sp.set_defaults(func=cmd_sheet)

    sp = sub.add_parser("index", help="用站内搜索按 UP 名拉投稿索引")
    sp.add_argument("--mid", type=int, default=DEFAULT_MID)
    sp.add_argument("--up-name", default="烤鱼观察日记")
    sp.add_argument("--max-pages", type=int, default=40)
    sp.add_argument("--delay", type=float, default=0.8)
    sp.add_argument("--refresh", action="store_true")
    sp.set_defaults(func=cmd_index)

    sp = sub.add_parser("parts", help="看某个视频的分P标题")
    sp.add_argument("bvid", nargs="+")
    sp.set_defaults(func=cmd_parts)

    sp = sub.add_parser("metadata", help="给索引补分P名")
    sp.add_argument("--limit", type=int, default=0)
    sp.add_argument("--jobs", type=int, default=4)
    sp.add_argument("--refresh", action="store_true")
    sp.set_defaults(func=cmd_metadata)

    sp = sub.add_parser("shortlist", help="按标题/分P名关键词打分")
    sp.add_argument("--keywords", help="逗号分隔，覆盖默认关键词表")
    sp.add_argument("--min-score", type=float, default=2.0)
    sp.add_argument("--limit", type=int, default=60)
    sp.set_defaults(func=cmd_shortlist)
    return p


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
