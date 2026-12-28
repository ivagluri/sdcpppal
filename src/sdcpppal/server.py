"""
sdcpppal - your pal stable-diffusion.cpp

An MCP server that wraps sd-server's native /sdcpp/v1/* async job API
for local diffusion image generation.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import logging
import os
import re
import shlex
import shutil
import time
import tomllib
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from fastmcp import Context, FastMCP
from fastmcp.tools import ToolResult
from mcp.types import ImageContent, TextContent, ToolAnnotations
from PIL import Image, ImageOps

from sdcpppal import __version__

load_dotenv()

READONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False)

logger = logging.getLogger("sdcpppal")

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_SDCPP_HOST = "http://localhost:1234"
DEFAULT_POLL_INTERVAL = 0.5  # seconds
DEFAULT_POLL_TIMEOUT = 600.0  # 10 minutes
# Read-only tools normally answer instantly, but may wait for an on-demand
# sd-server start (start_command), so their MCP timeout covers that.
READONLY_TOOL_TIMEOUT = 200.0

MAX_INPUT_IMAGE_SIZE = 20 * 1024 * 1024  # 20 MB per input image

# Inline previews returned as MCP image content alongside the saved files.
DEFAULT_INLINE_MAX_SIDE = 1024  # px; previews are never upscaled
INLINE_JPEG_QUALITY = 85

# Video. One pixel budget (~0.41 MP); a first/last frame sets its own shape
# within it (_size_like). Sides are multiples of 32. Length is
# capped because longer clips run a 16 GB card out of memory.
VIDEO_SIZES = {"landscape": (864, 480), "portrait": (480, 864), "square": (640, 640)}
DEFAULT_VIDEO_SECONDS = 5.0
MIN_VIDEO_SECONDS = 5.0
DEFAULT_VIDEO_MAX_SECONDS = 13.0
DEFAULT_VIDEO_WAIT = 600.0  # seconds a video tool blocks before handing back a job id
MAX_VIDEO_WAIT = 780.0
VIDEO_POLL_INTERVAL = 1.0

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}

# Fields under sample_params (and nested guidance) that MUST be omitted when
# the caller did not pass them — per api.md "Optional Field Semantics".
_UNSET_SAMPLER_FIELDS = {"scheduler", "sample_method", "eta", "flow_shift"}
_UNSET_GUIDANCE_FIELDS = {"img_cfg"}


# ─────────────────────────────────────────────────────────────────────────────
# Path sandboxing (input files)
# ─────────────────────────────────────────────────────────────────────────────

_project_root: Path | None = None
# Extra folders input images may be read from (config `input_dirs`). The
# default output dir is always allowed too, so a generated image can be edited.
_input_dirs: list[Path] = []
# Folders this process has written images to: always readable, so an image
# saved to e.g. ~/Desktop can be fed straight back in for editing.
_written_dirs: set[Path] = set()


def _allowed_input_roots() -> list[Path]:
    roots = [_project_root] + list(_input_dirs) + sorted(_written_dirs)
    if _default_output_dir is not None:
        roots.append(_default_output_dir)
    return [r.resolve() for r in roots if r is not None]


def _within(path: Path, roots: list[Path]) -> bool:
    return any(path == r or path.is_relative_to(r) for r in roots)


def _validate_path(path: str) -> Path:
    """Ensure `path` stays inside an allowed root. Blocks .. and symlink escapes.

    Allowed roots: the project root (CWD), the default output dir, and any
    configured `input_dirs`. Relative paths resolve against the project root.
    """
    global _project_root
    if _project_root is None:
        _project_root = Path.cwd().resolve()
    roots = _allowed_input_roots()

    target = Path(os.path.expandvars(os.path.expanduser(path)))
    original = target if target.is_absolute() else _project_root / target
    resolved = original.resolve()

    if not _within(resolved, roots):
        allowed = ", ".join(str(r) for r in roots)
        raise ValueError(
            f"Path '{path}' is outside the folders input images may come from ({allowed}). "
            "Add its folder to input_dirs in ~/.config/sdcpppal/config.toml."
        )

    if original.is_symlink():
        link_target = original.readlink()
        if link_target.is_absolute() and not _within(link_target.resolve(), roots):
            raise ValueError(f"Path '{path}' is a symlink pointing outside the allowed folders")

    return resolved


# ─────────────────────────────────────────────────────────────────────────────
# Output directory resolution
# ─────────────────────────────────────────────────────────────────────────────


def _xdg_default_output_dir() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return Path(base) / "sdcpppal" / "outputs"


_default_output_dir: Path | None = None


def _configured_default_output() -> Path:
    assert _default_output_dir is not None, "server not initialized"
    return _default_output_dir


def resolve_output_dir(requested: str | None) -> Path:
    """Resolve an output directory for writing images.

    - None → configured default (XDG-based)
    - absolute path → used as-is
    - relative path → resolved under the current workspace (CWD), so MCPs
      sharing a workspace can share generated files

    The directory is created if it does not exist.
    """
    if requested is None:
        out = _configured_default_output()
    else:
        p = Path(os.path.expandvars(os.path.expanduser(requested)))
        if p.is_absolute():
            out = p.resolve()
        else:
            root = _project_root or Path.cwd().resolve()
            out = (root / p).resolve()
    out.mkdir(parents=True, exist_ok=True)
    _written_dirs.add(out)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Input image resolution
# ─────────────────────────────────────────────────────────────────────────────

_DATA_URL_RE = re.compile(r"^data:image/[a-zA-Z0-9.+-]+;base64,(?P<data>.+)$", re.DOTALL)
# A loose heuristic: a string that looks like a valid base64 payload.
_BASE64_RE = re.compile(r"^[A-Za-z0-9+/\s]+={0,2}$")


def _resolve_input_image(value: str) -> str:
    """Normalize an image input to a raw base64 string.

    Accepts:
      - a file path (sandboxed to project root, max MAX_INPUT_IMAGE_SIZE)
      - a data URL `data:image/...;base64,<b64>`
      - a raw base64 string

    Returns a raw base64 string (what /sdcpp/v1 accepts).
    """
    if not isinstance(value, str) or not value:
        raise ValueError("image input must be a non-empty string")

    m = _DATA_URL_RE.match(value)
    if m:
        return m.group("data").strip()

    # Heuristic: looks like a path (has a slash, starts with . or /, or has an
    # image extension). Try to treat as path first.
    looks_like_path = (
        "/" in value
        or value.startswith((".", "~", "$"))
        or Path(value).suffix.lower() in IMAGE_EXTS
    )
    if looks_like_path:
        p = _validate_path(value)
        if not p.exists():
            raise ValueError(f"Image '{value}' does not exist")
        if not p.is_file():
            raise ValueError(f"Image '{value}' is not a regular file")
        if p.stat().st_size > MAX_INPUT_IMAGE_SIZE:
            raise ValueError(
                f"Image '{value}' exceeds {MAX_INPUT_IMAGE_SIZE // (1024 * 1024)}MB limit"
            )
        return base64.standard_b64encode(p.read_bytes()).decode("ascii")

    if _BASE64_RE.match(value.replace("\n", "").replace("\r", "")):
        return value.strip()

    raise ValueError(
        f"Could not interpret image input (not a path, data URL, or base64): {value[:40]}..."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Request body construction
# ─────────────────────────────────────────────────────────────────────────────


def _compact(d: dict[str, Any]) -> dict[str, Any]:
    """Drop keys whose value is None."""
    return {k: v for k, v in d.items() if v is not None}


def _build_request_body(
    *,
    prompt: str,
    negative_prompt: str = "",
    width: int | None = None,
    height: int | None = None,
    steps: int | None = None,
    cfg: float | None = None,
    distilled_guidance: float | None = None,
    seed: int | None = None,
    batch_count: int | None = None,
    clip_skip: int | None = None,
    strength: float | None = None,
    sampler: str | None = None,
    scheduler: str | None = None,
    init_image_b64: str | None = None,
    mask_image_b64: str | None = None,
    control_image_b64: str | None = None,
    ref_images_b64: list[str] | None = None,
    control_strength: float | None = None,
    lora: list[dict[str, Any]] | None = None,
    output_format: str = "png",
    output_compression: int | None = None,
) -> dict[str, Any]:
    """Construct a /sdcpp/v1/img_gen request body.

    Omits optional fields the caller didn't explicitly provide, so the server
    applies its own defaults (per api.md "Optional Field Semantics").
    """
    guidance: dict[str, Any] = {}
    if cfg is not None:
        guidance["txt_cfg"] = cfg
    if distilled_guidance is not None:
        guidance["distilled_guidance"] = distilled_guidance

    sample_params: dict[str, Any] = {}
    if sampler is not None:
        sample_params["sample_method"] = sampler
    if scheduler is not None:
        sample_params["scheduler"] = scheduler
    if steps is not None:
        sample_params["sample_steps"] = steps
    if guidance:
        sample_params["guidance"] = guidance

    body: dict[str, Any] = {
        "prompt": prompt,
        "negative_prompt": negative_prompt or "",
        "output_format": output_format,
    }
    if width is not None:
        body["width"] = width
    if height is not None:
        body["height"] = height
    if seed is not None:
        body["seed"] = seed
    if batch_count is not None:
        body["batch_count"] = batch_count
    if clip_skip is not None:
        body["clip_skip"] = clip_skip
    if strength is not None:
        body["strength"] = strength
    if control_strength is not None:
        body["control_strength"] = control_strength
    if output_compression is not None:
        body["output_compression"] = output_compression
    if sample_params:
        body["sample_params"] = sample_params
    if init_image_b64:
        body["init_image"] = init_image_b64
    if mask_image_b64:
        body["mask_image"] = mask_image_b64
    if control_image_b64:
        body["control_image"] = control_image_b64
    if ref_images_b64:
        body["ref_images"] = ref_images_b64
    if lora:
        body["lora"] = lora
    return body


# ─────────────────────────────────────────────────────────────────────────────
# Output writing
# ─────────────────────────────────────────────────────────────────────────────

_SAFE_SLUG_RE = re.compile(r"[^a-zA-Z0-9_.-]+")


def _prompt_summary(prompt: str) -> str:
    """Readable text for file names and alt text, also for JSON prompts."""
    if prompt.lstrip().startswith("{"):
        try:
            summary = json.loads(prompt).get("high_level_description")
        except ValueError:
            summary = None
        if isinstance(summary, str) and summary.strip():
            return summary
    return prompt


def _slugify(text: str, max_len: int = 40) -> str:
    slug = _SAFE_SLUG_RE.sub("_", text.strip().lower()).strip("_.")
    return (slug[:max_len] or "img").rstrip("_.")


def _write_images(
    images: list[dict[str, Any]],
    output_dir: Path,
    output_format: str,
    prefix: str,
) -> list[Path]:
    """Write b64 images to disk. Returns the list of paths written (in order).

    Filename: {prefix}_{timestamp_ms}_{index:02d}.{ext}
    """
    ext = output_format.lower().lstrip(".")
    if ext == "jpeg":
        ext = "jpg"
    ts = int(time.time() * 1000)
    written: list[Path] = []
    for img in images:
        idx = int(img.get("index", len(written)))
        b64 = img.get("b64_json")
        if not b64:
            continue
        name = f"{prefix}_{ts}_{idx:02d}.{ext}"
        path = output_dir / name
        # Avoid collision (parallel calls within the same ms).
        n = 1
        while path.exists():
            path = output_dir / f"{prefix}_{ts}_{idx:02d}_{n}.{ext}"
            n += 1
        path.write_bytes(base64.standard_b64decode(b64))
        written.append(path)
    return written


def _markdown_alt(text: str, max_len: int = 80) -> str:
    """Single-line markdown alt text with brackets removed."""
    alt = re.sub(r"[\[\]\n\r]+", " ", text).strip()
    alt = re.sub(r"\s+", " ", alt)
    return (alt[: max_len - 1] + "…") if len(alt) > max_len else (alt or "generated image")


def _display_reminder(lines: list[str], status_line: str = "") -> str:
    text = (
        "IMPORTANT: the user has NOT seen these images. The image content in "
        "this result is visible only to you. In your reply, show each image "
        "you are presenting by including its markdown line exactly as given "
        "(keep the angle brackets around the path):\n" + "\n".join(lines)
    )
    if status_line:
        text += f"\nBelow the image(s), add this status line exactly as given:\n{status_line}"
    return text


def _job_duration_seconds(job: dict[str, Any]) -> float | None:
    """Wall time of a finished job, in seconds.

    Newer sd-server builds report `progress.elapsed_ms` and epoch-millisecond
    `started`/`completed`; older ones used epoch seconds. Values above 1e11
    can't be epoch seconds (that's year 5138), so treat them as ms.
    """
    elapsed_ms = (job.get("progress") or {}).get("elapsed_ms")
    if isinstance(elapsed_ms, (int, float)):
        return round(elapsed_ms / 1000.0, 3)
    started, completed = job.get("started"), job.get("completed")
    if not (started and completed):
        return None
    delta = float(completed) - float(started)
    if float(completed) > 1e11:
        delta /= 1000.0
    return round(delta, 3)


def _inline_preview(data: bytes, max_side: int) -> tuple[str, str]:
    """Return (base64, mime) for an inline preview of an encoded image.

    Downscales so the longest side is at most `max_side` and re-encodes as
    JPEG to keep the payload small. If the image can't be decoded, the
    original bytes are passed through with a mime type guessed from magic.
    """
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            if max(im.size) > max_side > 0:
                im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            if im.mode not in ("RGB", "L"):
                bg = Image.new("RGB", im.size, (255, 255, 255))
                rgba = im.convert("RGBA")
                bg.paste(rgba, mask=rgba.getchannel("A"))
                im = bg
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=INLINE_JPEG_QUALITY, optimize=True)
            return base64.standard_b64encode(buf.getvalue()).decode(), "image/jpeg"
    except Exception as e:  # pragma: no cover - defensive fallback
        logger.warning("inline preview failed, passing original through: %s", e)
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            mime = "image/png"
        elif data[:3] == b"\xff\xd8\xff":
            mime = "image/jpeg"
        elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            mime = "image/webp"
        else:
            mime = "application/octet-stream"
        return base64.standard_b64encode(data).decode(), mime


# ─────────────────────────────────────────────────────────────────────────────
# Model presets ("load one model and you're done")
# ─────────────────────────────────────────────────────────────────────────────
#
# Current sd-server builds pick a model per request via a "recipe" (model
# family) plus a slot→file map (diffusion model, text encoder, VAE, ...).
# Recipe slots only name a file *category*, so which text encoder / VAE goes
# with which diffusion model can't be derived safely from filenames. Instead
# sdcpppal builds presets from three sources, later ones winning:
#   1. combinations learned from sd-server whenever it reports a configured
#      model (e.g. one loaded in its web UI). These fill gaps for families
#      without a rule, but whatever was loaded is not necessarily right;
#   2. built-in family rules taken from sd.cpp's per-model docs (_FAMILY_RULES),
#      offered only when every required file is on the server;
#   3. presets pinned in config.toml under [models.NAME] (explicit choice).
# Presets are named after the main model file's stem. Callers only see names.

_PRIMARY_SLOTS = ("diffusion_model", "checkpoint", "model")

_config_models: dict[str, dict[str, Any]] = {}
_default_model: str | None = None


# Built-in family rules, from stable-diffusion.cpp's docs/models/*.md: which
# text encoder / VAE / tokenizer each recipe needs. Each slot maps to a regex
# matched (case-insensitively) against /sdcpp/v1/model-files ids within the
# given category. A preset is offered only when every listed slot matches a
# file the server actually has. Learned and config.toml presets win.
_DM = "diffusion_models"
_FAMILY_RULES: list[dict[str, Any]] = [
    {"recipe": "anima", "main": (_DM, r"anima"),
     "slots": {"llm": ("text_encoders", r"qwen_?3[-_.]?0\.?6b|qwen_3_06b"),
               "vae": ("vae", r"qwen_image_vae")}},
    {"recipe": "z-image-turbo", "main": (_DM, r"z[-_]?image[-_]?turbo"),
     "slots": {"llm": ("text_encoders", r"qwen_?3[-_]?4b(?!.*vl)"),
               "vae": ("vae", r"(^|/)(flux1?[-_]?)?ae\.(safetensors|sft)$")}},
    {"recipe": "z-image", "main": (_DM, r"z[-_]?image(?![-_]?(turbo|l2p))"),
     "slots": {"llm": ("text_encoders", r"qwen_?3[-_]?4b(?!.*vl)"),
               "vae": ("vae", r"(^|/)(flux1?[-_]?)?ae\.(safetensors|sft)$")}},
    {"recipe": "moss-image-base", "main": (_DM, r"moss[-_]?image[-_]?base"),
     "slots": {"llm": ("text_encoders", r"qwen_?3\.?5[-_]?9b"),
               "tokenizer": ("tokenizers", r"moss|qwen_?3\.?5"),
               "vae": ("vae", r"flux[-_.]?2")}},
    {"recipe": "moss-image-sft", "main": (_DM, r"moss[-_]?image[-_]?sft"),
     "slots": {"llm": ("text_encoders", r"qwen_?3\.?5[-_]?9b"),
               "tokenizer": ("tokenizers", r"moss|qwen_?3\.?5"),
               "vae": ("vae", r"flux[-_.]?2")}},
    {"recipe": "krea2-turbo", "main": (_DM, r"krea[-_]?2[-_]?turbo"),
     "slots": {"llm": ("text_encoders", r"qwen_?3[-_]?vl[-_]?4b"),
               "vae": ("vae", r"wan[-_]?2\.?1[-_]?vae")}},
    {"recipe": "krea2-raw", "main": (_DM, r"krea[-_]?2(?![-_]?turbo)"),
     "slots": {"llm": ("text_encoders", r"qwen_?3[-_]?vl[-_]?4b"),
               "vae": ("vae", r"wan[-_]?2\.?1[-_]?vae")}},
    {"recipe": "qwen-image-21-turbo", "main": (_DM, r"qwen[-_]?image[-_]?2\.?1[-_]?turbo"),
     "slots": {"llm": ("text_encoders", r"qwen_?3[-_]?vl[-_]?8b"),
               "vae": ("vae", r"qwen[-_]?image[-_]?2\.?1[-_]?vae")}},
    {"recipe": "qwen-image-21", "main": (_DM, r"qwen[-_]?image[-_]?2\.?1(?![-_]?turbo)"),
     "slots": {"llm": ("text_encoders", r"qwen_?3[-_]?vl[-_]?8b"),
               "vae": ("vae", r"qwen[-_]?image[-_]?2\.?1[-_]?vae")}},
    {"recipe": "qwen-image", "main": (_DM, r"qwen[-_]?image(?![-_]?(2\.?1|edit|layered))"),
     "slots": {"llm": ("text_encoders", r"qwen_?2\.?5[-_]?vl[-_]?7b"),
               "vae": ("vae", r"qwen_image_vae")}},
    {"recipe": "flux3-klein", "main": (_DM, r"flux[-_.]?3.*klein(?!.*base)"),
     "slots": {"llm": ("text_encoders", r"qwen_?3[-_]?vl[-_]?4b"),
               "vae": ("vae", r"flux[-_.]?2")}},
    {"recipe": "flux3-klein-base", "main": (_DM, r"flux[-_.]?3.*klein.*base"),
     "slots": {"llm": ("text_encoders", r"qwen_?3[-_]?vl[-_]?4b"),
               "vae": ("vae", r"flux[-_.]?2")}},
    {"recipe": "ideogram4-6", "main": (_DM, r"ideogram[-_.]?v?4[-_.]6"),
     "slots": {"llm": ("text_encoders", r"qwen_?3[-_]?vl[-_]?8b"),
               "vae": ("vae", r"flux[-_.]?2")}},
    # Video. The 4B encoder needs a connector that maps it onto the 32B one
    # MiniMax-H3 was trained with; the 32B encoder needs none.
    {"recipe": "hyperflow-h3-flash-fl2va", "main": (_DM, r"fl2va.*hyperflow|hyperflow.*fl2va"),
     "slots": {"llm": ("text_encoders", r"qwen_?3[-_]?vl[-_]?4b"),
               "embeddings_connectors": ("text_encoders", r"mmh3-4b-clipproj|p-h3-image_text_connector"),
               "vae": ("vae", r"minimax_h3_video_vae"),
               "audio_vae": ("vae", r"minimax_h3_audio_vae")}},
    {"recipe": "hyperflow-h3-flash-fl2va", "main": (_DM, r"fl2va.*hyperflow|hyperflow.*fl2va"),
     "slots": {"llm": ("text_encoders", r"qwen_?3[-_]?vl[-_]?32b.*minimax"),
               "vae": ("vae", r"minimax_h3_video_vae"),
               "audio_vae": ("vae", r"minimax_h3_audio_vae")}},
    # Bundled checkpoint (no separate encoder/VAE). U1.6 has U1.5's exact
    # architecture and runs under the same recipe.
    {"recipe": "sensenova-u15", "main": ("checkpoints", r"sensenova[-_.]?u1[-_.]?[56]"),
     "main_slot": "model", "slots": {}},
    {"recipe": "sd1-checkpoint", "main": ("checkpoints", r"v1[-_.]?[45]|sd[-_]?1[-_.]?[45]?|sd15"),
     "main_slot": "model", "slots": {}},
]


def _detect_presets(files: list[dict[str, Any]], recipes: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Presets for families whose required files are all present (see _FAMILY_RULES)."""
    by_cat: dict[str, list[str]] = {}
    for f in files:
        fid = f.get("id")
        if isinstance(fid, str):
            by_cat.setdefault(f.get("category") or fid.split("/", 1)[0], []).append(fid)
    for ids in by_cat.values():
        ids.sort()

    def find(cat: str, pattern: str) -> list[str]:
        rx = re.compile(pattern, re.IGNORECASE)
        return [i for i in by_cat.get(cat, []) if rx.search(i)]

    found: dict[str, dict[str, Any]] = {}
    for rule in _FAMILY_RULES:
        if rule["recipe"] not in recipes:
            continue
        slots: dict[str, str] = {}
        for slot, (cat, pattern) in rule["slots"].items():
            hits = find(cat, pattern)
            if not hits:
                break
            slots[slot] = hits[0]
        else:
            for main in find(*rule["main"]):
                name = Path(main).stem
                if name not in found:
                    found[name] = {
                        "recipe": rule["recipe"],
                        "models": {rule.get("main_slot", "diffusion_model"): main, **slots},
                    }
    return found


def _presets_path() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return Path(base) / "sdcpppal" / "models.json"


def _load_learned() -> dict[str, dict[str, Any]]:
    try:
        data = json.loads(_presets_path().read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_learned(presets: dict[str, dict[str, Any]]) -> None:
    path = _presets_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(presets, indent=2, sort_keys=True))
    tmp.replace(path)


def _preset_name(models: dict[str, str]) -> str | None:
    for slot in _PRIMARY_SLOTS:
        if models.get(slot):
            return Path(models[slot]).stem
    return None


def _learn_from_status(status: dict[str, Any]) -> str | None:
    """Remember the configured model in a /models/status snapshot.

    Returns the preset name of the currently loaded model, or None when
    nothing usable is loaded.
    """
    if status.get("state") != "configured":
        return None
    recipe = status.get("recipe")
    models = status.get("models") or {}
    if not isinstance(recipe, str) or not recipe or recipe.startswith("@") or not models:
        return None
    name = _preset_name(models)
    if not name:
        return None
    learned = _load_learned()
    prev = learned.get(name) or {}
    if prev.get("recipe") != recipe or prev.get("models") != models:
        learned[name] = {
            "recipe": recipe,
            "models": dict(models),
            "learned_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        try:
            _save_learned(learned)
        except OSError as e:
            logger.warning("could not save learned model %s: %s", name, e)
    return name


async def _model_catalog() -> dict[str, Any]:
    """Usable presets, filtered to what sd-server can actually load right now.

    Returns {"current": name|None, "current_models": {slot: file},
    "presets": {name: {recipe, models, recipe_info}}}.
    """
    status = await _get_json("/sdcpp/v1/models/status")
    current = _learn_from_status(status)
    current_models = dict(status.get("models") or {}) if current else {}
    files_resp, recipes_resp = await asyncio.gather(
        _get_json("/sdcpp/v1/model-files"), _get_json("/sdcpp/v1/recipes")
    )
    files = files_resp.get("files") or []
    have = {f.get("id") for f in files}
    recipes = {r.get("id"): r for r in recipes_resp.get("recipes") or []}
    presets: dict[str, dict[str, Any]] = {}
    candidates = {**_load_learned(), **_detect_presets(files, recipes), **_config_models}
    for name, p in candidates.items():
        recipe = recipes.get(p.get("recipe"))
        models = p.get("models") or {}
        if not recipe or not models or not all(v in have for v in models.values()):
            continue
        if own := p.get("defaults"):
            base = dict(recipe.get("defaults") or {})
            if "steps" in own:
                base.pop("custom_sigmas", None)  # a schedule for another step count
            recipe = {**recipe, "defaults": {**base, **own}, "stock_defaults": recipe.get("defaults")}
        presets[name] = {"recipe": p["recipe"], "models": dict(models), "recipe_info": recipe}
    return {"current": current, "current_models": current_models, "presets": presets}


def _is_video(preset: dict[str, Any]) -> bool:
    """Video recipes declare a default frame count (sd-server requires it of them)."""
    return bool((preset["recipe_info"].get("defaults") or {}).get("video_frames"))


def _only(catalog: dict[str, Any], *, video: bool) -> dict[str, Any]:
    """The catalog limited to video presets, or to image presets."""
    return {**catalog, "presets": {n: p for n, p in catalog["presets"].items() if _is_video(p) == video}}


async def _find_model(query: str, *, video: bool) -> tuple[str | None, dict[str, Any], str | None]:
    """Resolve a model name among video or image presets: (name, catalog, error).

    sd-server scans its folders at startup, so when the name is unknown it is
    asked to rescan once before giving up.
    """
    catalog = await _model_catalog()
    name, err = _resolve_model_name(query, _only(catalog, video=video))
    if name is None and _resolve_model_name(query, _only(catalog, video=not video))[0]:
        kind, tool = ("an image", "generate_image") if video else ("a video", "generate_video")
        return None, catalog, f"'{query}' is {kind} model; use {tool} for it. " + _model_names_hint(
            _only(catalog, video=video)
        )
    if name is None and err and err.startswith("unknown model") and await _rescan_models():
        catalog = await _model_catalog()
        name, err = _resolve_model_name(query, _only(catalog, video=video))
    return name, catalog, err


async def _rescan_models() -> bool:
    try:
        await _post_json("/sdcpp/v1/models/refresh", {})
        return True
    except (httpx.HTTPError, ValueError):
        return False  # older server


# A video leaves its model loaded, and sd-server can't make images with it. The
# image model it replaced is remembered on disk (the client may restart us).


def _last_image_model_path() -> Path:
    return _presets_path().with_name("last_image_model")


def _remember_image_model(name: str) -> None:
    try:
        path = _last_image_model_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    except OSError as e:
        logger.warning("could not save the last image model: %s", e)


async def _image_model_to_restore() -> tuple[str | None, str | None]:
    """(image model to switch back to, error) when a video model is loaded, else (None, None)."""
    status = await _get_json("/sdcpp/v1/models/status")
    if status.get("state") != "configured" or not _VIDEO_RECIPE_RE.search(status.get("recipe") or ""):
        return None, None
    catalog = _only(await _model_catalog(), video=False)
    try:
        last = _last_image_model_path().read_text().strip()
    except OSError:
        last = ""
    for name in (last, _default_model):
        if name and name in catalog["presets"]:
            return name, None
    return None, (
        "sd-server has a video model loaded, which can't make images. Call generate_image "
        "again with model=<name>. " + _model_names_hint(catalog)
    )


# Cheap test on the loaded recipe id, so ordinary image requests don't need the
# whole catalog. minimax-h3-image is an image recipe.
_VIDEO_RECIPE_RE = re.compile(
    r"^(hyperflow|hunyuan-video|lingbot-video|ltx|wan2|minimax-h3-(fl2va|ref2va))"
)


def _is_loaded(name: str, catalog: dict[str, Any]) -> bool:
    """True when `name` is loaded with exactly the preset's files."""
    preset = catalog["presets"].get(name)
    return (
        preset is not None
        and name == catalog["current"]
        and preset["models"] == catalog.get("current_models")
    )


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _resolve_model_name(query: str, catalog: dict[str, Any]) -> tuple[str | None, str | None]:
    """Map a casual model reference ("z image", "krea", "Anima") to a preset name.

    Exact names win; otherwise the query is matched against each preset's
    name, family and recipe id with case, spaces and punctuation ignored.
    Returns (name, None) or (None, error message).
    """
    presets = catalog["presets"]
    if query in presets:
        return query, None
    q = _norm(query)
    if not q:
        return None, f"empty model name. {_model_names_hint(catalog)}"

    def keys(name: str) -> list[str]:
        p = presets[name]
        return [_norm(name), _norm(p["recipe_info"].get("name") or ""), _norm(p["recipe"])]

    exact = [n for n in presets if q in keys(n)]
    if len(exact) == 1:
        return exact[0], None
    hits = exact or [n for n in presets if any(q in k for k in keys(n) if k)]
    if len(hits) == 1:
        return hits[0], None
    if not hits:
        return None, f"unknown model '{query}'. {_model_names_hint(catalog)}"
    return None, (
        f"'{query}' matches several models: {', '.join(sorted(hits))}. "
        "Ask the user which one, or pass the exact name."
    )


# Recipes whose models take ref_images as an edit instruction ("make her
# shirt pink"), per sd.cpp's docs/models/*.md. sd-server doesn't advertise
# this per recipe, so it's matched on the recipe id. Krea 2 edits only via its
# separate krea2-*-edit recipes, which the plain Krea presets don't load.
_EDIT_RECIPE_RE = re.compile(r"^(flux2|flux3|qwen-image-2|ideogram4-6)|edit|kontext")

# How to write prompts for models trained on a structured format, shown to the
# caller by list_models / get_current_model. Ideogram: docs/prompting.md in
# github.com/ideogram-oss/ideogram4.6.
_PROMPT_FORMATS = {
    "ideogram4-6": (
        "Plain text works, but for new images, above all posters, text or a "
        "specific layout, pass `prompt` as a JSON string with exactly these keys "
        'in this order: {"high_level_description": "1-2 sentences", '
        '"style_description": {"aesthetics": "...", "lighting": "...", '
        '"medium": "graphic_design", "art_style": "...", '
        '"color_palette": ["#16264C"]}, "compositional_deconstruction": '
        '{"background": "...", "elements": [{"type": "obj", "bbox": [70,110,545,890], '
        '"desc": "..."}, {"type": "text", "bbox": [110,170,450,830], '
        '"text": "exact words\\nwith line breaks", "desc": "font, colour, alignment"}]}}. '
        "bbox is [y_min, x_min, y_max, x_max] on a 0-1000 grid from the top left, "
        "whatever the image size; it places the element precisely. Put each piece "
        "of text in its own element, break long quotes into short lines with \\n, "
        "and describe a panel behind text as an obj with a larger bbox. For photos "
        'use "photo": "camera/lens" right after lighting, then "medium": '
        '"photograph", and no art_style. Hex colours are uppercase. For edits with '
        "ref_images, just describe the change in plain text."
    ),
}


def _can_edit(recipe: str) -> bool:
    return bool(_EDIT_RECIPE_RE.search(recipe or ""))


def _describe_preset(name: str, p: dict[str, Any], current: str | None) -> dict[str, Any]:
    info = p["recipe_info"]
    d = info.get("defaults") or {}
    out: dict[str, Any] = {
        "name": name,
        "family": info.get("name") or p["recipe"],
        "kind": "image",
        "loaded": False,
        "edits": _can_edit(p["recipe"]),
    }
    if _is_video(p):
        # Size and steps are fixed by generate_video, so they're not listed.
        out.update(kind="video", max_seconds=_video_max_seconds)
        out.pop("edits")
        return out
    if d.get("width") and d.get("height"):
        out["default_size"] = f"{d['width']}x{d['height']}"
    if d.get("steps"):
        out["default_steps"] = d["steps"]
    if fmt := _PROMPT_FORMATS.get(p["recipe"]):
        out["prompt_format"] = fmt
    if own := (_config_models.get(name) or {}).get("lora"):
        out["default_lora"] = [e["path"] for e in own]
    if name == _default_model:
        out["default"] = True
    return out


def _apply_recipe_defaults(body: dict[str, Any], defaults: dict[str, Any]) -> None:
    """Fill fields the caller left out from the target recipe's own defaults.

    Used only when a request switches models. These values come from
    sd-server's recipe catalog (what its web UI applies on selection), so
    this is not the "guessed fallback" that api.md's Optional Field
    Semantics forbid. Explicit caller values always win.
    """
    sp = body.setdefault("sample_params", {})
    g = sp.setdefault("guidance", {})
    for key, target, field in (
        ("cfg_scale", g, "txt_cfg"),
        ("img_cfg_scale", g, "img_cfg"),
        ("distilled_guidance", g, "distilled_guidance"),
        ("steps", sp, "sample_steps"),
        ("sampling_method", sp, "sample_method"),
        ("scheduler", sp, "scheduler"),
        ("flow_shift", sp, "flow_shift"),
        ("custom_sigmas", sp, "custom_sigmas"),
        ("width", body, "width"),
        ("height", body, "height"),
        ("strength", body, "strength"),
    ):
        if key in defaults and defaults[key] is not None and field not in target:
            target[field] = defaults[key]
    if not g:
        sp.pop("guidance")
    if not sp:
        body.pop("sample_params")


async def _apply_preset_loras(body: dict[str, Any], loras: list[dict[str, Any]]) -> None:
    """Attach a preset's own LoRAs (used when the caller didn't pass `lora`).

    Presets name LoRAs by file name; sd-server wants the path id it lists in
    /capabilities. Raises ValueError when the server doesn't have the file.
    """
    listed = (await _get_json("/sdcpp/v1/capabilities")).get("loras") or []
    mine = []
    for entry in loras:
        want = entry["path"]
        path = next(
            (x["path"] for x in listed
             if x.get("path") and want in (x["path"], x.get("display_path"), x.get("name"))),
            None,
        )
        if path is None:
            raise ValueError(f"sd-server doesn't have LoRA '{want}', which this model's preset needs")
        mine.append({**entry, "path": path})
    body["lora"] = mine


async def _apply_loaded_preset(body: dict[str, Any], lora: list[dict[str, Any]] | None) -> None:
    """Apply a config preset's defaults and LoRAs when its model is already loaded.

    sd-server keeps the weights between requests but not these, so they go
    with every request, including ones that don't name a model. A `lora` from
    the caller replaces the preset's; an empty list means none, and then the
    preset's defaults (tuned for its LoRA) don't apply either.
    """
    if lora == [] or not any(p.get("lora") or p.get("defaults") for p in _config_models.values()):
        return
    status = await _get_json("/sdcpp/v1/models/status")
    name = _learn_from_status(status)
    preset = _config_models.get(name) if name else None
    if not preset or preset["models"] != status.get("models"):
        return
    _apply_recipe_defaults(body, preset.get("defaults") or {})
    if preset.get("lora") and lora is None:
        await _apply_preset_loras(body, preset["lora"])


def _model_names_hint(catalog: dict[str, Any]) -> str:
    names = sorted(catalog["presets"])
    if not names:
        return (
            "sdcpppal doesn't know any models yet. Ask the user to load a model "
            "once in the sd-server web UI; sdcpppal remembers it after that."
        )
    return "Available models: " + ", ".join(names) + "."


# ─────────────────────────────────────────────────────────────────────────────
# HTTP client
# ─────────────────────────────────────────────────────────────────────────────

_sdcpp_host: str = os.environ.get("SDCPP_HOST") or DEFAULT_SDCPP_HOST
_inline_default: bool = True
_inline_max_side: int = DEFAULT_INLINE_MAX_SIDE
_client: httpx.AsyncClient | None = None
_client_lock = asyncio.Lock()


async def get_client() -> httpx.AsyncClient:
    global _client
    if _client is not None:
        return _client
    async with _client_lock:
        if _client is None:
            _client = httpx.AsyncClient(
                base_url=_sdcpp_host,
                timeout=httpx.Timeout(30.0, connect=5.0),
            )
        return _client


def _error_code(response: httpx.Response) -> str | None:
    try:
        data = response.json()
    except ValueError:
        return None
    return data.get("code") if isinstance(data, dict) else None


# ── Optional on-demand start ─────────────────────────────────────────────────
# With `start_command` configured (e.g. ["ssh", "gpu-host", "~/start-sd-server.sh"]),
# a request that can't even connect to sd-server runs the command once, waits
# until sd-server answers, and retries. Exit status 3 from the command means
# "can't start right now" (e.g. the GPU is busy) and is reported as such.

_start_command: list[str] | None = None
_start_timeout: float = 150.0
_start_lock = asyncio.Lock()

_CONNECT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout)


async def _answers() -> bool:
    client = await get_client()
    try:
        r = await client.get("/sdcpp/v1/capabilities", timeout=3.0)
        return r.status_code == 200
    except httpx.RequestError:
        return False


async def _ensure_started(cause: Exception) -> None:
    """Start sd-server with the configured command; raise ConnectError if that fails."""
    if not _start_command:
        raise cause
    async with _start_lock:
        if await _answers():  # a concurrent call already started it
            return
        logger.info("sd-server not reachable; running start command: %s", _start_command)
        try:
            proc = await asyncio.create_subprocess_exec(
                *_start_command,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
        except OSError as e:
            raise httpx.ConnectError(f"sd-server is not running and the start command could not run: {e}")
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=_start_timeout)
        except asyncio.TimeoutError:
            proc.kill()
            raise httpx.ConnectError(
                f"sd-server is not running and the start command did not finish within {_start_timeout:.0f}s"
            )
        msg = out.decode(errors="replace").strip()[-400:]
        if proc.returncode == 3:
            raise httpx.ConnectError(f"sd-server is not running and can't be started right now: {msg}")
        if proc.returncode != 0:
            raise httpx.ConnectError(
                f"sd-server is not running and the start command failed (exit {proc.returncode}): {msg}"
            )
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            if await _answers():
                logger.info("sd-server started")
                return
            await asyncio.sleep(1.0)
        raise httpx.ConnectError("the start command succeeded but sd-server is still not answering")


async def _request(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
    client = await get_client()
    try:
        r = await client.request(method, path, **kwargs)
    except _CONNECT_ERRORS as e:
        await _ensure_started(e)
        r = await client.request(method, path, **kwargs)
    r.raise_for_status()
    return r.json()


async def _get_json(path: str) -> dict[str, Any]:
    return await _request("GET", path)


async def _post_json(path: str, body: dict[str, Any]) -> dict[str, Any]:
    return await _request("POST", path, json=body)


# ─────────────────────────────────────────────────────────────────────────────
# Job polling
# ─────────────────────────────────────────────────────────────────────────────


class _RunStats:
    """Timings gathered from the `progress` object while a job is polled.

    sd-server only reports the current stage, so per-stage times have to be
    collected along the way. They're approximate: each can be short by up to
    one poll interval, and stages shorter than that can be missed.
    """

    def __init__(self) -> None:
        self._stages: dict[tuple[str, str, int], int] = {}
        # sampling pass -> [(completed steps, stage_elapsed_ms), ...]
        self._steps: dict[tuple[str, int], list[tuple[int, int]]] = {}

    def observe(self, job: dict[str, Any]) -> None:
        p = job.get("progress") or {}
        stage, elapsed = p.get("stage"), p.get("stage_elapsed_ms")
        if not stage or stage in ("queued", "waiting") or not isinstance(elapsed, (int, float)):
            return
        detail, npass = p.get("detail") or "", p.get("pass") or 0
        key = (stage, detail, npass)
        self._stages[key] = max(self._stages.get(key, 0), elapsed)
        done = p.get("completed")
        if stage == "sampling" and isinstance(done, int) and done >= 1:
            seen = self._steps.setdefault((detail, npass), [])
            if not seen or done > seen[-1][0]:
                seen.append((done, elapsed))

    def stage_seconds(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for (stage, _, _), ms in self._stages.items():
            out[stage] = out.get(stage, 0.0) + ms / 1000.0
        return {k: round(v, 2) for k, v in out.items()}

    def seconds_per_step(self) -> float | None:
        """Mean step time, leaving out the first step (weight loading, warmup).

        None when fewer than two steps were timed, e.g. on very short runs.
        """
        steps = sum(seen[-1][0] - seen[0][0] for seen in self._steps.values())
        ms = sum(seen[-1][1] - seen[0][1] for seen in self._steps.values())
        return round(ms / 1000.0 / steps, 3) if steps >= 2 and ms > 0 else None


def _used_settings(generation_info: Any) -> dict[str, Any]:
    """Settings sd-server actually ran, from an image's `generation_info`.

    That's the executed DGL program, whose leading `var { ... }` block holds
    one resolved `name = literal` per line. Returns {} for older servers or
    any other shape.
    """
    if not isinstance(generation_info, str):
        return {}
    block = re.search(r"^var \{\n(.*?)^\}", generation_info, re.MULTILINE | re.DOTALL)
    if not block:
        return {}
    wanted = {"cfg_scale": "cfg", "steps": "steps", "width": "width", "height": "height",
              "method": "sampler", "scheduler": "scheduler", "seed": "seed", "model_path": "model_path"}
    out: dict[str, Any] = {}
    for name, value in re.findall(r"^    (\w+) = (.+)$", block.group(1), re.MULTILINE):
        if name in wanted:
            try:
                out[wanted[name]] = json.loads(value)
            except ValueError:
                continue
    return out


def _status_line(model: str | None, used: dict[str, Any], stats: dict[str, Any],
                 total: float | None, switched: bool) -> str:
    """One-line summary of a run. Leaves out whatever the server didn't report."""
    parts: list[str] = []
    if used.get("model_path"):
        model = Path(str(used["model_path"]).replace("\\", "/")).stem
    if model:
        parts.append(model + (" (just loaded)" if switched else ""))
    if used.get("width") and used.get("height"):
        parts.append(f"{used['width']}x{used['height']}")
    if used.get("steps") is not None:
        parts.append(f"{used['steps']} steps")
    cfg = used.get("cfg")
    if isinstance(cfg, (int, float)):
        # Anything but 1 also evaluates the negative prompt on every step.
        parts.append(f"CFG {cfg:g}" + ("" if cfg == 1 else " (2 passes per step)"))
    if stats.get("seconds_per_step") is not None:
        parts.append(f"~{stats['seconds_per_step']:.2f} s/step")
    if (sampling := stats["stage_seconds"].get("sampling")) is not None:
        parts.append(f"sampling ~{sampling:.1f}s")
    if total is not None:
        parts.append(f"total {total:.1f}s")
    return " · ".join(parts)


async def _poll_job(
    job_id: str,
    timeout: float,
    ctx: Context | None,
    poll_interval: float = DEFAULT_POLL_INTERVAL,
    stats: _RunStats | None = None,
) -> dict[str, Any]:
    """Poll /sdcpp/v1/jobs/{id} until terminal state or timeout.

    Returns the final job dict. Raises TimeoutError if timeout is exceeded.
    """
    deadline = time.monotonic() + timeout
    terminal = {"completed", "failed", "cancelled"}
    last_status: str | None = None
    start = time.monotonic()
    while True:
        try:
            job = await _get_json(f"/sdcpp/v1/jobs/{job_id}")
        except httpx.HTTPStatusError as e:
            if e.response.status_code in (404, 410):
                raise RuntimeError(f"Job {job_id} no longer available: HTTP {e.response.status_code}")
            raise

        if stats is not None:
            stats.observe(job)

        status = job.get("status")
        if status != last_status and ctx is not None:
            try:
                elapsed = time.monotonic() - start
                await ctx.info(f"job {job_id}: {status} ({elapsed:.1f}s)")
            except Exception:
                pass
            last_status = status

        # Return before any progress notification on the terminal cycle.
        # A progress notification racing the tool return seems to arrive at
        # the MCP client after the progressToken is released; strict clients
        # (observed: Claude Code 2.1.111) seem to drop the stdio transport
        # on unknown tokens, killing this process.
        if status in terminal:
            return job

        if ctx is not None:
            try:
                elapsed = time.monotonic() - start
                # No true progress fraction from the API — report elapsed vs timeout
                await ctx.report_progress(min(elapsed, timeout), timeout)
            except Exception:
                pass

        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Job {job_id} did not reach a terminal state within {timeout:.0f}s "
                f"(last status: {status})"
            )

        await asyncio.sleep(poll_interval)


# ─────────────────────────────────────────────────────────────────────────────
# Server
# ─────────────────────────────────────────────────────────────────────────────

DISPLAY_RULE = (
    "The user CANNOT see generated images until you show them. Image content "
    "in a generate_image result is visible only to you, not to the user. "
    "After generating, you MUST show every image you are presenting in your "
    "reply as a markdown image with its absolute path in angle brackets, "
    "exactly like: ![short description](</absolute/path/to/image.png>). "
    "Never only mention a path, and never assume an image already appeared."
)
OUTPUT_DIR_RULE = (
    "Pass output_dir as an ABSOLUTE path inside the user's workspace (for "
    "example <workspace>/Attachments) when the user should be able to keep or "
    "open the file. A relative output_dir resolves against this server's own "
    "working directory, which is usually NOT your workspace."
)

mcp = FastMCP("sdcpppal", instructions=DISPLAY_RULE + "\n\n" + OUTPUT_DIR_RULE)


@mcp.tool(timeout=DEFAULT_POLL_TIMEOUT + READONLY_TOOL_TIMEOUT)
async def generate_image(
    prompt: str,
    negative_prompt: str = "",
    width: int | None = None,
    height: int | None = None,
    steps: int | None = None,
    cfg: float | None = None,
    distilled_guidance: float | None = None,
    seed: int = -1,
    batch_count: int = 1,
    sampler: str | None = None,
    scheduler: str | None = None,
    clip_skip: int | None = None,
    strength: float | None = None,
    init_image: str | None = None,
    mask_image: str | None = None,
    control_image: str | None = None,
    ref_images: list[str] | None = None,
    control_strength: float | None = None,
    lora: list[dict[str, Any]] | None = None,
    output_dir: str | None = None,
    filename_prefix: str | None = None,
    output_format: str = "png",
    output_compression: int | None = None,
    timeout: float = DEFAULT_POLL_TIMEOUT,
    inline: bool | None = None,
    model: str | None = None,
    ctx: Context | None = None,
) -> ToolResult | dict[str, Any]:
    """Generate image(s) from a prompt via stable-diffusion.cpp.

    REQUIRED AFTER EVERY CALL: the user cannot see the result until you show
    it. The image content this tool returns is visible only to you. Show each
    image you present in your reply as a markdown image with its absolute
    path in angle brackets: ![short description](</absolute/path/to/image.png>).
    The result includes these markdown lines ready to paste.

    Pass output_dir as an ABSOLUTE path inside the user's workspace when they
    should keep or open the file; relative paths resolve against this
    server's working directory, which is usually not your workspace.

    EDITING AN EXISTING IMAGE ("add a hat", "make the shirt red", "change
    the background"): pass the image in ref_images, NOT init_image, and
    describe the change in prompt. Leave strength, width and height unset so
    the output keeps the source's framing. This needs a model with
    `edits: true` (see get_current_model / list_models); if the loaded one
    can't edit, pass model= with one that can. init_image is only for a
    loose redraw "in the spirit of" an image; it repaints the whole frame
    and loses faces, text and details.

    Submits a job to the running sd-server, polls until completion, writes
    images to disk, and returns the absolute paths plus a JPEG preview of
    each image (longest side capped) so you can check what you made.

    Args:
        prompt: The text prompt to generate from. Required. If the model has
                a `prompt_format` in list_models() / get_current_model(),
                follow it (e.g. Ideogram places text with bounding boxes).
        negative_prompt: Things to avoid in the image.
        width, height: Image dimensions. Omit to use the model's default (usually 512 or 1024).
        steps: Sampling steps. Omit to use the server default.
        cfg: Classifier-free guidance scale (txt_cfg). Omit for server default.
        distilled_guidance: Distilled guidance (for FLUX-family models).
        seed: RNG seed; -1 = random.
        batch_count: How many images to generate in one job.
        sampler: Sampler name (e.g. "euler_a", "dpm++2m"). See list_samplers().
        scheduler: Scheduler name (e.g. "karras", "discrete"). See list_schedulers().
        clip_skip: CLIP skip layer count (-1 = model default).
        strength: img2img/inpaint denoising strength (0.0-1.0) when init_image is set.
        init_image: NOT for edits (use ref_images). Loose img2img redraw:
                    the whole image is repainted at `strength`. ABSOLUTE file path OR base64
                    string OR data URL (data:image/...;base64,...). Paths may
                    be in the server's default output dir (so you can rework
                    an image you just generated) or the configured input
                    folders.
        mask_image: Mask image for inpainting. Same accepted forms as init_image.
        control_image: ControlNet conditioning image.
        ref_images: Reference images for instruction-based editing and
                    composition ("make her hair red", "put this character in
                    that scene"): pass the image path(s) here and describe the
                    change in prompt. Needs a model with `edits: true` in
                    list_models(); switch to one if the loaded model can't
                    edit. Same accepted forms as init_image.
        control_strength: ControlNet strength (default 0.9 server-side).
        lora: List of {path, multiplier, is_high_noise} dicts. Paths are
            forwarded to sd-server verbatim (not sandboxed to CWD like
            image inputs) — sd-server's own filesystem access governs
            what's loadable. Use the `path` from list_loras(). Omit to use
            the model's `default_lora` (see list_models()), if it has one.
            Passing a list REPLACES that default: include it yourself to
            combine it with another LoRA, and set `steps` to suit (e.g. 4
            for a "4step" LoRA). Pass [] for no LoRA at all.
        output_dir: Where to write images. Use an ABSOLUTE path inside the
                    user's workspace when they should keep or open the file.
                    If None → server default (~/.local/share/sdcpppal/outputs).
                    Relative paths resolve against this server's working
                    directory, which is usually NOT your workspace.
        filename_prefix: Filename stem. Defaults to a slug of the prompt.
        output_format: "png", "jpeg", or "webp".
        output_compression: 0-100 for jpeg/webp.
        timeout: Max seconds to wait for the job to complete.
        model: Model from list_models(): its exact name, or a loose reference
               like "z image", "krea" or "anima" when that fits exactly one
               model. Omit to use whatever sd-server has loaded (the normal
               case). Naming a different model makes
               sd-server swap weights, which is slow: only do it when the
               user asks for that model, or when nothing is loaded.
        inline: Return the images inline as image content (default: on,
                configurable via `inline_images` in config.toml). Set False
                to get only the file paths.

    Returns a dict with `paths`, `count`, `job_id`, `status`, `model`, timing,
    and the submitted prompt/seed/dimensions for reproducibility.
    """
    if not prompt or not prompt.strip():
        return {"error": "prompt cannot be empty"}

    # Resolve input images
    def _maybe_resolve(v: str | None) -> str | None:
        return _resolve_input_image(v) if v else None

    try:
        init_b64 = _maybe_resolve(init_image)
        mask_b64 = _maybe_resolve(mask_image)
        control_b64 = _maybe_resolve(control_image)
        refs_b64 = [_resolve_input_image(r) for r in (ref_images or [])]
    except ValueError as e:
        return {"error": f"input image error: {e}"}

    body = _build_request_body(
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        steps=steps,
        cfg=cfg,
        distilled_guidance=distilled_guidance,
        seed=seed,
        batch_count=batch_count,
        clip_skip=clip_skip,
        strength=strength,
        sampler=sampler,
        scheduler=scheduler,
        init_image_b64=init_b64,
        mask_image_b64=mask_b64,
        control_image_b64=control_b64,
        ref_images_b64=refs_b64 or None,
        control_strength=control_strength,
        lora=lora,
        output_format=output_format,
        output_compression=output_compression,
    )

    # Resolve output dir eagerly so errors surface before spending GPU time
    try:
        out_dir = resolve_output_dir(output_dir)
    except OSError as e:
        return {"error": f"cannot prepare output dir: {e}"}

    switched_to: str | None = None

    resolved_model: str | None = None

    async def _select(query: str, catalog: dict[str, Any]) -> str | None:
        """Attach a model switch to body. Returns an error string or None."""
        nonlocal switched_to, resolved_model
        name, err = _resolve_model_name(query, _only(catalog, video=False))
        if err:
            return err
        assert name is not None
        resolved_model = name
        preset = catalog["presets"][name]
        if not _is_loaded(name, catalog):
            body["model"] = {"recipe": preset["recipe"], "models": preset["models"]}
            info = preset["recipe_info"]
            stock = info.get("stock_defaults") if lora == [] else None
            _apply_recipe_defaults(body, stock or info.get("defaults") or {})
            switched_to = name
        own = _config_models.get(name) or {}
        if lora != []:
            _apply_recipe_defaults(body, own.get("defaults") or {})
        if own.get("lora") and lora is None:
            try:
                await _apply_preset_loras(body, own["lora"])
            except (httpx.HTTPError, ValueError) as e:
                return f"cannot use model '{name}': {e}"
        return None

    if not model:
        try:
            model, err = await _image_model_to_restore()
        except httpx.RequestError as e:
            return {"error": f"cannot reach sd-server at {_sdcpp_host}: {e}"}
        except (httpx.HTTPError, ValueError):
            err = None  # older server without model status
        if err:
            return {"error": err}
    if model:
        try:
            _, catalog, err = await _find_model(model, video=False)
        except (httpx.HTTPError, ValueError) as e:
            return {"error": f"cannot read sd-server model catalog: {e}"}
        if err := err or await _select(model, catalog):
            return {"error": err}
    else:
        try:
            await _apply_loaded_preset(body, lora)
        except httpx.HTTPError as e:
            return {"error": f"cannot reach sd-server at {_sdcpp_host}: {e}"}
        except ValueError as e:
            return {"error": str(e)}

    # Submit (once more with the configured default model if none is loaded)
    submit: dict[str, Any] | None = None
    for attempt in (1, 2):
        try:
            submit = await _post_json("/sdcpp/v1/img_gen", body)
            break
        except httpx.HTTPStatusError as e:
            detail = e.response.text[:500]
            if _error_code(e.response) == "model_not_loaded" and "model" not in body:
                try:
                    catalog = await _model_catalog()
                except (httpx.HTTPError, ValueError):
                    catalog = {"current": None, "presets": {}}
                catalog = _only(catalog, video=False)
                if attempt == 1 and _default_model and _default_model in catalog["presets"]:
                    if ctx is not None:
                        try:
                            await ctx.info(f"no model loaded; loading default model {_default_model}")
                        except Exception:
                            pass
                    if err := await _select(_default_model, catalog):
                        return {"error": err}
                    continue
                return {
                    "error": (
                        "No model is loaded on sd-server. Call generate_image again "
                        "with model=<name>, or ask the user to load one in the "
                        "sd-server web UI. " + _model_names_hint(catalog)
                    ),
                    "error_code": "model_not_loaded",
                    "models": sorted(catalog["presets"]),
                }
            return {"error": f"submit failed (HTTP {e.response.status_code}): {detail}"}
        except httpx.RequestError as e:
            return {"error": f"cannot reach sd-server at {_sdcpp_host}: {e}"}
    assert submit is not None

    job_id = submit.get("id")
    if not job_id:
        return {"error": f"submission response missing id: {submit}"}

    if ctx is not None:
        try:
            await ctx.info(f"submitted job {job_id}")
        except Exception:
            pass

    # Poll
    try:
        run_stats = _RunStats()
        job = await _poll_job(job_id, timeout=timeout, ctx=ctx, stats=run_stats)
    except TimeoutError as e:
        return {"error": str(e), "job_id": job_id}
    except httpx.RequestError as e:
        return {"error": f"polling failed: {e}", "job_id": job_id}

    status = job.get("status")
    if status != "completed":
        err = job.get("error") or {}
        return {
            "error": err.get("message") or f"job {status}",
            "error_code": err.get("code"),
            "status": status,
            "job_id": job_id,
        }

    result = job.get("result") or {}
    images = result.get("images") or []
    if not images:
        return {"error": "completed job returned no images", "job_id": job_id}

    prefix = filename_prefix or _slugify(_prompt_summary(prompt))
    actual_format = result.get("output_format") or output_format
    paths = _write_images(images, out_dir, actual_format, prefix)

    duration = _job_duration_seconds(job)
    used = _used_settings(images[0].get("generation_info"))
    timing = {
        "seconds_per_step": run_stats.seconds_per_step(),
        "stage_seconds": run_stats.stage_seconds(),
    }

    meta = {
        "model": switched_to or resolved_model or model,
        "paths": [str(p) for p in paths],
        "count": len(paths),
        "job_id": job_id,
        "status": status,
        "output_dir": str(out_dir),
        "output_format": actual_format,
        "prompt": prompt,
        "seed": seed,
        "dimensions": (
            {"width": width, "height": height} if (width or height) else None
        ),
        "duration_seconds": duration,
        "used": used,
        "timing": timing,
        "status_line": _status_line(
            switched_to or resolved_model or model, used, timing, duration, bool(switched_to)
        ),
    }

    if inline is None:
        inline = _inline_default
    alt = _markdown_alt(filename_prefix or _prompt_summary(prompt))
    meta["display_markdown"] = [f"![{alt}](<{p}>)" for p in paths]
    content: list[TextContent | ImageContent] = [
        TextContent(type="text", text=json.dumps(meta)),
        TextContent(type="text", text=_display_reminder(meta["display_markdown"], meta["status_line"])),
    ]
    if inline:
        for p in paths:
            data, mime = _inline_preview(p.read_bytes(), _inline_max_side)
            content.append(ImageContent(type="image", data=data, mimeType=mime))
    meta["inline"] = bool(inline)
    return ToolResult(content=content, structured_content=meta)


# ─────────────────────────────────────────────────────────────────────────────
# Video
# ─────────────────────────────────────────────────────────────────────────────

_video_max_seconds: float = DEFAULT_VIDEO_MAX_SECONDS

# Video jobs submitted by this process, oldest first: what's needed to save the
# clip later, plus the finished result so asking twice doesn't save it twice.
_video_jobs: dict[str, dict[str, Any]] = {}

VIDEO_DISPLAY_RULE = (
    "The user CANNOT see the video until you link it. Put this line in your "
    "reply exactly as written:"
)


def _video_frames(seconds: float, recipe: dict[str, Any]) -> tuple[int, int]:
    """(frame count, fps) for a clip length, on the frame grid the model needs."""
    c = recipe.get("video_constraints") or {}
    fps = int(c.get("fixed_fps") or (recipe.get("defaults") or {}).get("fps") or 24)
    step, offset = int(c.get("frame_step") or 1), int(c.get("frame_offset") or 0)
    n = max(0, round((seconds * fps - offset) / step))
    return max(offset + n * step, int(c.get("min_frames") or 1)), fps


def _load_frame(value: str) -> Image.Image:
    """An input image, turned upright (phone photos store rotation as metadata)."""
    try:
        img = Image.open(io.BytesIO(base64.b64decode(_resolve_input_image(value))))
        return ImageOps.exif_transpose(img).convert("RGB")
    except OSError as e:
        raise ValueError(f"cannot read image: {e}") from e


def _size_like(width: int, height: int) -> tuple[int, int]:
    """The video size closest to an image's proportions, within the VIDEO_SIZES pixel budget.

    Sides are multiples of 32 from 480 to 864, so anything wider than 1.8:1 is cropped.
    """
    budget = max(w * h for w, h in VIDEO_SIZES.values())
    sides = range(480, 864 + 1, 32)
    sizes = [(w, h) for w in sides for h in sides if 0.92 * budget <= w * h <= budget]

    def mismatch(size: tuple[int, int]) -> float:
        r = (width / height) / (size[0] / size[1])
        return max(r, 1 / r)

    return min(sizes, key=mismatch)


def _encode_frame(img: Image.Image, size: tuple[int, int]) -> str:
    buf = io.BytesIO()
    ImageOps.fit(img, size, Image.Resampling.LANCZOS).save(buf, "PNG")
    return base64.standard_b64encode(buf.getvalue()).decode()


async def _video_format() -> str:
    """mp4 when the server can write it (it needs FFmpeg), else its first choice."""
    formats = ((await _get_json("/sdcpp/v1/capabilities")).get("output_formats_by_mode") or {}).get("vid_gen") or []
    return "mp4" if "mp4" in formats or not formats else str(formats[0])


async def _contact_sheet(path: Path, frame_count: int) -> tuple[str, str] | None:
    """Six frames of the clip in one JPEG, or None without ffmpeg.

    Lets a vision model check its work; MCP has no video content type.
    """
    ffmpeg = shutil.which("ffmpeg") or shutil.which("ffmpeg", path="/opt/homebrew/bin:/usr/local/bin")
    if not ffmpeg:
        return None
    every = max(1, (frame_count - 1) // 5)
    try:
        proc = await asyncio.create_subprocess_exec(
            ffmpeg, "-v", "error", "-i", str(path),
            "-vf", f"select='not(mod(n,{every}))',scale=512:512:force_original_aspect_ratio=decrease,tile=3x2",
            "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-",
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=30)
        except asyncio.TimeoutError:
            proc.kill()
            return None
    except OSError:
        return None
    if proc.returncode != 0 or not out:
        logger.warning("ffmpeg preview failed: %s", err.decode(errors="replace")[-300:])
        return None
    return _inline_preview(out, max(_inline_max_side, 1024))


def _video_result(meta: dict[str, Any], sheet: tuple[str, str] | None) -> ToolResult:
    content: list[TextContent | ImageContent] = [
        TextContent(type="text", text=json.dumps(meta)),
        TextContent(type="text", text=(
            f"{VIDEO_DISPLAY_RULE}\n{meta['display_markdown']}\n"
            f"Below the video, add this status line exactly as given:\n{meta['status_line']}"
        )),
    ]
    if sheet:
        content.append(TextContent(type="text", text="Frames from the clip, in order (only you can see this):"))
        content.append(ImageContent(type="image", data=sheet[0], mimeType=sheet[1]))
    return ToolResult(content=content, structured_content=meta)


async def _finish_video(job_id: str, wait: float, ctx: Context | None) -> ToolResult | dict[str, Any]:
    """Wait for a video job and save the clip, or hand back the job id when time runs out."""
    info = _video_jobs.setdefault(job_id, {})
    if done := info.get("result"):
        return _video_result(*done)
    stats = info.setdefault("stats", _RunStats())
    try:
        job = await _poll_job(
            job_id, timeout=min(max(wait, 0.0), MAX_VIDEO_WAIT), ctx=ctx,
            poll_interval=VIDEO_POLL_INTERVAL, stats=stats,
        )
    except TimeoutError:
        return {
            "status": "running", "job_id": job_id,
            "next": "The video is still rendering. Call check_video with this job_id to wait for it and save it.",
        }
    except (httpx.HTTPError, RuntimeError) as e:
        return {"error": f"polling failed: {e}", "job_id": job_id}

    status = job.get("status")
    if status != "completed":
        err = job.get("error") or {}
        out = {"error": err.get("message") or f"job {status}", "error_code": err.get("code"),
               "status": status, "job_id": job_id}
        if "compute failed" in out["error"] or "memory" in out["error"]:
            out["hint"] = (
                "sd-server most likely ran out of GPU memory. Try a shorter clip; "
                "restarting sd-server can also free memory it holds on to."
            )
        return out

    result = job.get("result") or {}
    if not result.get("b64_json"):
        return {"error": "completed job returned no video", "job_id": job_id}
    # `info` is empty when another process (or an earlier run) submitted the job.
    prompt = info.get("prompt") or ""
    prefix = info.get("prefix") or "video"
    fmt = result.get("output_format") or "mp4"
    try:
        out_dir = info.get("out_dir") or resolve_output_dir(None)
        (path,) = _write_images([result], out_dir, fmt, prefix)
    except (OSError, ValueError) as e:
        return {"error": f"cannot save the video: {e}", "job_id": job_id}

    frames, fps = int(result.get("frame_count") or 0), result.get("fps") or 24
    seconds = round(frames / fps, 1)
    used = _used_settings(result.get("generation_info"))
    timing = {"seconds_per_step": stats.seconds_per_step(), "stage_seconds": stats.stage_seconds()}
    duration = _job_duration_seconds(job)
    line = _status_line(info.get("model"), used, timing, duration, bool(info.get("switched")))
    meta = {
        "status": status, "path": str(path), "job_id": job_id, "model": info.get("model"),
        "seconds": seconds, "frames": frames, "fps": fps, "prompt": prompt,
        "duration_seconds": duration, "used": used, "timing": timing,
        "status_line": f"{seconds:g}s video · {line}",
        "display_markdown": f"[{_markdown_alt(info.get('title') or 'video')}](<{path}>)",
    }
    sheet = await _contact_sheet(path, frames) if info.get("inline", _inline_default) else None
    info["result"] = (meta, sheet)
    return _video_result(meta, sheet)


@mcp.tool(timeout=MAX_VIDEO_WAIT + READONLY_TOOL_TIMEOUT)
async def generate_video(
    prompt: str,
    seconds: float = DEFAULT_VIDEO_SECONDS,
    first_frame: str | None = None,
    last_frame: str | None = None,
    orientation: str | None = None,
    seed: int = -1,
    model: str | None = None,
    output_dir: str | None = None,
    filename_prefix: str | None = None,
    inline: bool | None = None,
    wait: float = DEFAULT_VIDEO_WAIT,
    ctx: Context | None = None,
) -> ToolResult | dict[str, Any]:
    """Generate a short video with sound from a prompt, optionally animating an image.

    SLOW: expect minutes, growing with length (about 20 s of rendering per
    second of video on a mid-range GPU). Only call it when the user asks for a
    video, and make one clip at a time. Keep the default length unless they
    ask for more.

    REQUIRED AFTER EVERY CALL: the user cannot see the video until you link
    it. Put the result's `display_markdown` line in your reply.

    If the result says "status": "running", the clip isn't lost: call
    check_video with its job_id. Do NOT call generate_video again.

    Args:
        prompt: Describe the scene, the motion, the camera and the sound, in
                plain sentences ("... The camera slowly pushes in. Rain and
                distant traffic."). When animating an image, describe what
                happens next rather than what the image shows.
        seconds: Clip length, 5 up to the model's `max_seconds` in
                 list_models() (13 by default). Rounded to what the model
                 supports.
        first_frame: Image the video starts from ("animate this picture").
                     ABSOLUTE file path, base64 or data URL; an image you just
                     generated works.
        last_frame: Image the video ends on. Can be used with or without
                    first_frame.
        orientation: "landscape" (864x480), "portrait" (480x864) or "square"
                     (640x640). OMIT it with a first or last frame: the
                     video then keeps that image's own proportions. Setting it
                     center-crops the image. Without frames the default is
                     landscape.
        seed: RNG seed; -1 = random.
        model: A model with kind "video" from list_models(). Omit unless the
               user asks for a specific one.
        output_dir: Where to save the video. Use an ABSOLUTE path inside the
                    user's workspace when they should keep or open the file.
        filename_prefix: Filename stem. Defaults to a slug of the prompt.
        inline: Also return a few frames for you to check (default: on, when
                ffmpeg is installed).
        wait: Seconds to wait before returning a job_id instead of the video
              (max 780). 0 returns at once.

    Returns `path`, `seconds`, `status_line` and `display_markdown`.
    """
    if not prompt or not prompt.strip():
        return {"error": "prompt cannot be empty"}
    if not MIN_VIDEO_SECONDS <= seconds <= _video_max_seconds:
        return {"error": f"seconds must be between {MIN_VIDEO_SECONDS:g} and {_video_max_seconds:g}"}
    if orientation is not None and orientation not in VIDEO_SIZES:
        return {"error": f"orientation must be one of: {', '.join(VIDEO_SIZES)}"}
    try:
        first = _load_frame(first_frame) if first_frame else None
        last = _load_frame(last_frame) if last_frame else None
    except ValueError as e:
        return {"error": f"input image error: {e}"}
    try:
        out_dir = resolve_output_dir(output_dir)
    except OSError as e:
        return {"error": f"cannot prepare output dir: {e}"}

    try:
        if model:
            name, catalog, err = await _find_model(model, video=True)
            if err or name is None:
                return {"error": err}
        else:
            catalog = await _model_catalog()
            names = sorted(_only(catalog, video=True)["presets"])
            if not names and await _rescan_models():
                catalog = await _model_catalog()
                names = sorted(_only(catalog, video=True)["presets"])
            if not names:
                return {"error": "sd-server has no video model that sdcpppal can use. "
                                 "HyperFlow H3 Flash FL2VA is detected automatically; load any other "
                                 "one once in the sd-server web UI."}
            name = catalog["current"] if catalog["current"] in names else names[0]
        fmt = await _video_format()
    except httpx.RequestError as e:
        return {"error": f"cannot reach sd-server at {_sdcpp_host}: {e}"}
    except (httpx.HTTPError, ValueError) as e:
        return {"error": f"cannot read sd-server model catalog: {e}"}

    preset = catalog["presets"][name]
    recipe = preset["recipe_info"]
    guide = first or last
    size = _size_like(*guide.size) if guide and not orientation else VIDEO_SIZES[orientation or "landscape"]
    frames, fps = _video_frames(seconds, recipe)
    body: dict[str, Any] = {
        "prompt": prompt, "negative_prompt": "", "seed": seed,
        "width": size[0], "height": size[1],
        "video_frames": frames, "fps": fps, "output_format": fmt,
    }
    if first:
        body["init_image"] = _encode_frame(first, size)
    if last:
        body["end_image"] = _encode_frame(last, size)
    # Always sent: these models only work with their recipe's own step schedule.
    _apply_recipe_defaults(body, recipe.get("defaults") or {})
    switched = not _is_loaded(name, catalog)
    if switched:
        body["model"] = {"recipe": preset["recipe"], "models": preset["models"]}
    current = catalog["presets"].get(catalog["current"] or "")
    if current and not _is_video(current):
        _remember_image_model(catalog["current"])

    try:
        submit = await _post_json("/sdcpp/v1/vid_gen", body)
    except httpx.HTTPStatusError as e:
        return {"error": f"submit failed (HTTP {e.response.status_code}): {e.response.text[:500]}"}
    except httpx.RequestError as e:
        return {"error": f"cannot reach sd-server at {_sdcpp_host}: {e}"}
    job_id = submit.get("id")
    if not job_id:
        return {"error": f"submission response missing id: {submit}"}
    _video_jobs[job_id] = {
        "prompt": prompt, "title": filename_prefix or _prompt_summary(prompt),
        "prefix": filename_prefix or _slugify(_prompt_summary(prompt)), "out_dir": out_dir,
        "model": name, "switched": switched, "inline": _inline_default if inline is None else inline,
    }
    return await _finish_video(job_id, wait, ctx)


def _latest_video_job(job_id: str | None) -> str | None:
    return job_id or next(reversed(_video_jobs), None)


@mcp.tool(timeout=MAX_VIDEO_WAIT + READONLY_TOOL_TIMEOUT)
async def check_video(
    job_id: str | None = None, wait: float = DEFAULT_VIDEO_WAIT, ctx: Context | None = None
) -> ToolResult | dict[str, Any]:
    """Collect a video that generate_video left rendering: waits for it, saves it, returns its path.

    Args:
        job_id: From generate_video. Omit for the most recent video, e.g. when
                the generate_video call itself timed out.
        wait: Seconds to wait for it (max 780). 0 only checks.
    """
    job_id = _latest_video_job(job_id)
    if not job_id:
        return {"error": "no video has been started in this session; pass a job_id"}
    return await _finish_video(job_id, wait, ctx)


@mcp.tool
async def cancel_video(job_id: str | None = None) -> dict[str, Any]:
    """Stop a video that is queued or rendering. Only when the user asks to.

    Args:
        job_id: From generate_video. Omit for the most recent video.
    """
    job_id = _latest_video_job(job_id)
    if not job_id:
        return {"error": "no video has been started in this session; pass a job_id"}
    try:
        r = await _post_json(f"/sdcpp/v1/jobs/{job_id}/cancel", {})
    except httpx.HTTPStatusError as e:
        return {"error": f"cancel failed (HTTP {e.response.status_code}): {e.response.text[:300]}", "job_id": job_id}
    except httpx.RequestError as e:
        return {"error": f"cannot reach sd-server at {_sdcpp_host}: {e}", "job_id": job_id}
    # A running job stops at its next checkpoint, so it may still say "generating".
    return {"job_id": job_id, "status": r.get("status"), "cancel_requested": True}


@mcp.tool(annotations=READONLY, timeout=READONLY_TOOL_TIMEOUT)
async def get_capabilities() -> dict[str, Any]:
    """Return the server's /sdcpp/v1/capabilities — model, defaults, samplers, schedulers, loras, limits, features."""
    try:
        return await _get_json("/sdcpp/v1/capabilities")
    except httpx.RequestError as e:
        return {"error": f"cannot reach sd-server at {_sdcpp_host}: {e}"}
    except httpx.HTTPStatusError as e:
        return {"error": f"HTTP {e.response.status_code}: {e.response.text[:200]}"}


@mcp.tool(annotations=READONLY, timeout=READONLY_TOOL_TIMEOUT)
async def get_current_model() -> dict[str, Any]:
    """Return the model currently loaded in sd-server (and its name for generate_image's model=).

    `edits: true` means it can edit an existing image from an instruction via
    generate_image's ref_images. With `edits: false`, pick an edit-capable
    model from list_models() for edits.
    """
    caps = await get_capabilities()
    if "error" in caps:
        return caps
    info = caps.get("model")
    try:
        status = await _get_json("/sdcpp/v1/models/status")
    except (httpx.HTTPError, ValueError):
        status = {}
    name = _learn_from_status(status)
    if not info:
        return {"loaded": False, "error": "no model is loaded on sd-server"}
    recipe = status.get("recipe") if isinstance(status, dict) else None
    out = {**info, "loaded": True, "preset": name}
    if recipe and _VIDEO_RECIPE_RE.search(recipe):
        out["kind"] = "video"
    elif recipe:
        out["kind"] = "image"
        out["edits"] = _can_edit(recipe)
        if fmt := _PROMPT_FORMATS.get(recipe):
            out["prompt_format"] = fmt
    return out


@mcp.tool(annotations=READONLY, timeout=READONLY_TOOL_TIMEOUT)
async def list_models() -> dict[str, Any]:
    """List the image and video models you can generate with, by name.

    `kind` says which tool a model is for: "image" → generate_image,
    "video" → generate_video.
    Pass a name as generate_image's `model` only when the user asks for that
    model or when nothing is loaded; otherwise omit `model` and the loaded
    one is used. Only models whose files exist on the server are listed.
    `edits: true` marks models that can edit an image from an instruction
    (pass it in generate_image's ref_images); the others only make new images
    or do loose img2img via init_image.
    """
    try:
        catalog = await _model_catalog()
    except httpx.RequestError as e:
        return {"error": f"cannot reach sd-server at {_sdcpp_host}: {e}"}
    except httpx.HTTPStatusError as e:
        return {"error": f"HTTP {e.response.status_code}: {e.response.text[:200]}"}
    models = []
    for n, p in sorted(catalog["presets"].items()):
        d = _describe_preset(n, p, catalog["current"])
        d["loaded"] = _is_loaded(n, catalog)
        models.append(d)
    loaded = next((m["name"] for m in models if m["loaded"]), None)
    out: dict[str, Any] = {"loaded": loaded, "models": models}
    if catalog["current"] and not loaded:
        out["note"] = (
            f"sd-server has '{catalog['current']}' loaded with files that differ from "
            "the listed preset; naming a model switches to the listed files."
        )
    if not models:
        out["hint"] = _model_names_hint(catalog)
    return out


@mcp.tool(annotations=READONLY, timeout=READONLY_TOOL_TIMEOUT)
async def list_loras() -> dict[str, Any]:
    """List LoRAs available to the current model (names and paths)."""
    caps = await get_capabilities()
    if "error" in caps:
        return caps
    loras = caps.get("loras") or []
    return {"count": len(loras), "loras": loras}


@mcp.tool(annotations=READONLY, timeout=READONLY_TOOL_TIMEOUT)
async def list_samplers() -> dict[str, Any]:
    """List sampler names supported by the current model."""
    caps = await get_capabilities()
    if "error" in caps:
        return caps
    s = caps.get("samplers") or []
    return {"count": len(s), "samplers": s}


@mcp.tool(annotations=READONLY, timeout=READONLY_TOOL_TIMEOUT)
async def list_schedulers() -> dict[str, Any]:
    """List scheduler names supported by the current model."""
    caps = await get_capabilities()
    if "error" in caps:
        return caps
    s = caps.get("schedulers") or []
    return {"count": len(s), "schedulers": s}


# ─────────────────────────────────────────────────────────────────────────────
# MCP resources
# ─────────────────────────────────────────────────────────────────────────────


@mcp.resource("resource://server/info")
def server_info() -> dict[str, Any]:
    return {
        "name": "sdcpppal",
        "version": __version__,
        "description": "your pal stable-diffusion.cpp - MCP wrapper for sd-server's native /sdcpp/v1 API",
        "sdcpp_host": _sdcpp_host,
        "default_output_dir": str(_default_output_dir) if _default_output_dir else None,
        "features": [
            "generate_image", "img2img", "inpaint", "control_net",
            "ref_images", "lora", "capabilities_discovery", "inline_images",
            "model_presets", "generate_video",
        ],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Config file
# ─────────────────────────────────────────────────────────────────────────────


def _parse_config_preset(p: Any) -> dict[str, Any] | None:
    """A [models.NAME] table as a preset, or None when it's unusable."""
    if not (isinstance(p, dict) and p.get("recipe") and isinstance(p.get("models"), dict)):
        return None
    preset: dict[str, Any] = {
        "recipe": str(p["recipe"]),
        "models": {str(k): str(v) for k, v in p["models"].items()},
    }
    if isinstance(p.get("defaults"), dict):
        preset["defaults"] = dict(p["defaults"])
    loras = [{"path": x} if isinstance(x, str) else dict(x) for x in p.get("lora") or []]
    if loras:
        preset["lora"] = [{"multiplier": 1.0, **x} for x in loras if x.get("path")]
    return preset


def _load_config() -> dict:
    config_home = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    config_path = Path(config_home) / "sdcpppal" / "config.toml"
    if not config_path.is_file():
        logger.debug("No config file at %s", config_path)
        return {}
    try:
        with open(config_path, "rb") as f:
            return tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        logger.warning("Invalid TOML in %s: %s", config_path, e)
        return {}


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────


def main() -> None:
    global _project_root, _sdcpp_host, _default_output_dir
    global _inline_default, _inline_max_side, _default_model, _config_models
    global _start_command, _start_timeout, _input_dirs, _video_max_seconds

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(description="sdcpppal - your pal stable-diffusion.cpp")
    parser.add_argument(
        "--sdcpp-host",
        default=None,
        help=f"sd-server base URL (default from SDCPP_HOST env or {DEFAULT_SDCPP_HOST})",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Default output dir (default: $XDG_DATA_HOME/sdcpppal/outputs)",
    )
    parser.add_argument(
        "--no-inline",
        action="store_true",
        help="Don't return generated images inline by default (paths only)",
    )
    parser.add_argument(
        "--inline-max-side",
        type=int,
        default=None,
        help=f"Longest side in px of inline previews (default {DEFAULT_INLINE_MAX_SIDE})",
    )
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    if args.debug:
        logging.getLogger("sdcpppal").setLevel(logging.DEBUG)

    config = _load_config()

    if args.sdcpp_host:
        _sdcpp_host = args.sdcpp_host
    elif config.get("sdcpp_host"):
        _sdcpp_host = str(config["sdcpp_host"])

    if args.output_dir:
        _default_output_dir = Path(os.path.expandvars(os.path.expanduser(args.output_dir))).resolve()
    elif config.get("output_dir"):
        _default_output_dir = Path(
            os.path.expandvars(os.path.expanduser(str(config["output_dir"])))
        ).resolve()
    else:
        _default_output_dir = _xdg_default_output_dir()

    _default_output_dir.mkdir(parents=True, exist_ok=True)

    if args.no_inline:
        _inline_default = False
    elif "inline_images" in config:
        _inline_default = bool(config["inline_images"])
    if config.get("start_command"):
        sc = config["start_command"]
        _start_command = shlex.split(sc) if isinstance(sc, str) else [str(x) for x in sc]
    if config.get("start_timeout"):
        _start_timeout = float(config["start_timeout"])

    if config.get("video_max_seconds"):
        _video_max_seconds = float(config["video_max_seconds"])

    if config.get("default_model"):
        _default_model = str(config["default_model"])
    for name, p in (config.get("models") or {}).items():
        if preset := _parse_config_preset(p):
            _config_models[str(name)] = preset
        else:
            logger.warning("ignoring [models.%s]: needs recipe and a models table", name)

    if args.inline_max_side is not None:
        _inline_max_side = args.inline_max_side
    elif config.get("inline_max_side"):
        _inline_max_side = int(config["inline_max_side"])
    _project_root = Path.cwd().resolve()
    _input_dirs = [
        Path(os.path.expandvars(os.path.expanduser(str(d)))).resolve()
        for d in (config.get("input_dirs") or [])
    ]

    logger.info("sd-server host: %s", _sdcpp_host)
    logger.info("default output dir: %s", _default_output_dir)
    if _input_dirs:
        logger.info("extra input dirs: %s", ", ".join(map(str, _input_dirs)))
    logger.info("project root (sandbox): %s", _project_root)
    if _start_command:
        logger.info("on-demand start command: %s", _start_command)

    mcp.run()


if __name__ == "__main__":
    main()
