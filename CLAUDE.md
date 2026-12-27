# Development Guide

Internal documentation for sdcpppal development.

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                 MCP Client                          │
│    (Claude Code, Gemini CLI, Cursor, etc.)          │
└─────────────────────┬───────────────────────────────┘
                      │ MCP Protocol
                      ▼
┌─────────────────────────────────────────────────────┐
│                sdcpppal Server                      │
│                                                     │
│  ┌──────────────────┐  ┌──────────────────────┐    │
│  │ generate_image   │  │ get_capabilities     │    │
│  │ generate_video   │  │ list_samplers        │    │
│  │ check/cancel_video│ │                      │    │
│  └────────┬─────────┘  │                      │    │
│           │            │ list_schedulers      │    │
│           │            │ list_loras           │    │
│           │            │ get_current_model    │    │
│           │            └──────────┬───────────┘    │
│           ▼                       ▼                 │
│  ┌──────────────────────────────────────┐          │
│  │    Input resolution + sandboxing      │          │
│  │    Output dir resolution (XDG|CWD)    │          │
│  │    Request body construction          │          │
│  │    Async job polling                  │          │
│  │    PNG/JPEG/WEBP file writing         │          │
│  └──────────────────┬───────────────────┘          │
│                     │ httpx                         │
└─────────────────────┼───────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────┐
│         sd-server (stable-diffusion.cpp)            │
│                                                     │
│  POST /sdcpp/v1/img_gen    → 202 + job_id           │
│  POST /sdcpp/v1/vid_gen    → 202 + job_id           │
│  GET  /sdcpp/v1/jobs/{id}  → status snapshot        │
│  GET  /sdcpp/v1/capabilities                        │
└─────────────────────────────────────────────────────┘
```

## Project Structure

```
sdcpppal/
├── src/sdcpppal/
│   ├── __init__.py       # Package metadata (__version__)
│   └── server.py         # MCP server + all logic
├── tests/
│   ├── test_server.py         # Unit tests (no sd-server)
│   ├── test_video.py          # Unit tests for the video tools
│   └── test_connectivity.py   # Manual: live sd-server smoke test
└── pyproject.toml
```

## Key Design Decisions

### Native /sdcpp/v1, not compat shims

sd-server exposes three API families: `/v1/*` (OpenAI-style), `/sdapi/v1/*` (A1111-style), and `/sdcpp/v1/*` (native async). sdcpppal targets **only the native family** — the pal-family principle: wrapping the vendor's native API preserves features (structured LoRA, native sample params, image-edit fields) that compat layers would round-trip-lossy.

### External sd-server lifecycle

sdcpppal does **not** spawn or manage `sd-server`. It points at a running instance via `SDCPP_HOST` and can switch models through the API (see below), but never starts, stops or configures the server itself. Same pattern as ollapal → ollama.

### Model selection: named presets, never recipes

Current sd-server builds hold one model at a time but can switch per request: `img_gen` accepts `"model": {"recipe": <id>, "models": {<slot>: <file id>}}` (what the web UI sends; advertised as `generation_model_selection`). sd-server may also start with nothing loaded, and then `img_gen` returns `503 {"code": "model_not_loaded"}`.

Recipes and slots are too much for an LLM, so sdcpppal exposes plain **preset names** (the main model file's stem) via `list_models()` and `generate_image(model=...)`. `model` also takes loose references ("z image", "krea", "anima"), matched against name, family and recipe id ignoring case and punctuation, when exactly one preset fits (`_resolve_model_name`). Presets come from, later winning:

1. Learned: whenever `/sdcpp/v1/models/status` reports `state: configured`, the recipe and files are saved to `$XDG_DATA_HOME/sdcpppal/models.json`. This fills gaps for families without a rule, but whatever was loaded isn't necessarily right (e.g. Krea 2 once loaded with the Qwen Image VAE), so it ranks lowest.
2. `_FAMILY_RULES`: per-family regexes for the diffusion model, text encoder, VAE and tokenizer, taken from sd.cpp's `docs/models/*.md`. A family is offered only when every required file is in `/sdcpp/v1/model-files` and the recipe is in `/sdcpp/v1/recipes`. Add a rule when adding support for a new family.
3. `config.toml` `[models.NAME]` tables (explicit user choice).

A `[models.NAME]` table may also carry `lora` (file names as listed by `list_loras`) and `defaults` (same keys as a recipe's `defaults`), for models that need a few-step LoRA. sd-server keeps weights between requests but not these, so `generate_image` sends them on every request while that model is loaded, even when `model` is omitted (`_apply_loaded_preset`). Name the table after the main file's stem so it replaces the auto-detected preset. These are only defaults: a `lora` list from the caller replaces the preset's, and `lora=[]` means the plain model with the recipe's stock settings. `list_models` shows the preset's LoRA as `default_lora`.

SenseNova U1.6 runs under sd.cpp's `sensenova-u15` recipe (identical architecture). sd-server's `img_gen` rejects its LoRAs ("no diffusion or text-encoder targets") because the check wants a `model.diffusion_model.` prefix that SenseNova names don't have. Workaround: a copy of the official Python-format LoRA with an extra all-zero 1x1 `conv_in.lora_down.weight`/`conv_in.lora_up.weight` pair, which passes the check and is otherwise ignored.

Each listed model carries `edits: true/false` (`_can_edit`, matched on the recipe id per sd.cpp's docs: Flux.2/3, Qwen Image 2.x, Ideogram 4.6, `*-edit`, Kontext) so the LLM knows where `ref_images` instruction edits work; `get_current_model` carries the same flag for the loaded model. Models tend to treat "edit this photo" as img2img, so the `generate_image` description has an EDITING rule up top (ref_images, not init_image; leave strength/size unset). Plain Krea 2 presets are `false`: Krea edits need the separate `krea2-*-edit` recipe.

Models trained on a structured prompt carry a `prompt_format` note (`_PROMPT_FORMATS`, by recipe id) in `list_models` and `get_current_model`. Ideogram 4.6 has one: JSON captions with a `bbox` per element, passed as the plain `prompt` string.

A preset counts as loaded only when the server's files match it exactly (`_is_loaded`), so naming a model that's loaded with different files switches it to the preset's files.

Switching reloads weights (seconds, not milliseconds), so the descriptions tell the model to omit `model` unless the user asks for one or nothing is loaded. On a switch, fields the caller left out are filled from the target recipe's `defaults` (`_apply_recipe_defaults`), mirroring the web UI. That's the one exception to the omit-unset-fields rule below: those values come from the server, not from sdcpppal. If nothing is loaded and `default_model` is configured, `generate_image` retries once with it; otherwise the error names the available presets.

### Output policy: files on disk + inline previews, XDG default, workspace opt-in

`generate_image` always writes the full-resolution images to disk and returns their paths (JSON text + `structuredContent`). By default it also returns each image as MCP `ImageContent`: a JPEG preview (longest side ≤ `inline_max_side`, default 1024, never upscaled, alpha flattened onto white) so chat UIs can render it and vision models can see it. Turn it off per call with `inline=false`, or globally with `inline_images = false` / `--no-inline`.

Many clients (e.g. DeepSeek Harness) show tool-result images only to the model, not the user. So the tool description, the server `instructions`, and a second text block in every result tell the model it MUST show images in its reply as `![alt](</abs/path.png>)`; the result's `display_markdown` field carries those lines ready to paste. Models also tend to pass a relative `output_dir` meaning "my workspace", but it resolves against the server's CWD (in dsh: the profile dir), so the description asks for absolute paths.

- `output_dir=None` → `$XDG_DATA_HOME/sdcpppal/outputs` (default)
- `output_dir="./generated"` (relative) → resolved under CWD so other workspace-scoped MCPs can read the output
- `output_dir="/abs/path"` → used as-is

### Input images: path OR base64 OR data URL

`_resolve_input_image` normalizes to raw base64 (what `/sdcpp/v1` accepts):

- path → sandboxed via `_validate_path`, read, base64-encoded
- `data:image/*;base64,<...>` → strips the prefix
- bare base64 → passed through

### Path sandboxing

`_validate_path` (adapted from ollapal) restricts **input image** file paths to an allow-list of roots: the current working directory, the default output dir and every folder the process has written images to (`_written_dirs`, so a generated image can be edited next), and any `input_dirs` from `config.toml`. MCP clients like dsh run the server with CWD set to their profile dir, so without `input_dirs` the user's own files are out of reach.

- expands `~` / `$VARS`, resolves relative paths under CWD
- rejects paths that land outside every root after resolution (the error names `input_dirs`)
- rejects symlinks whose absolute target is outside every root

Applies to `init_image`, `mask_image`, `control_image`, and each element of `ref_images`. Does **not** apply to `lora[].path` — LoRA paths are forwarded to `sd-server` verbatim because the common case is a shared model store (e.g. `/tank/ml/models/loras/...`) living outside any workspace. Access to a given LoRA is governed by what the `sd-server` process can read on its own filesystem; sdcpppal is a passthrough on this field by design. If you want tighter control, configure `sd-server` itself (directory flags, filesystem perms, container mounts) rather than expecting sdcpppal to gate it.

### Optional sampler field semantics

Per `examples/server/api.md` "Optional Field Semantics":

> If a user has not explicitly provided one of these fields, the client should omit it instead of injecting a guessed fallback:
> - `sample_params.scheduler`
> - `sample_params.sample_method`
> - `sample_params.eta`
> - `sample_params.flow_shift`
> - `sample_params.guidance.img_cfg`

`_build_request_body` follows this rule — it only adds a field when the caller passed a non-`None` value. `test_unset_sampler_fields_omitted` and `test_img_cfg_not_synthesized` enforce this.

### On-demand start (`start_command`)

Optional and off by default. When a request can't even *connect* to sd-server (`ConnectError`/`ConnectTimeout`), `_request` runs `start_command` once (serialized by `_start_lock`), waits for `/sdcpp/v1/capabilities` to answer, then retries. Exit 3 from the command means "can't start right now" and is reported as such; any other failure surfaces as "cannot reach sd-server: ...". Read errors, timeouts during a job, and HTTP errors never trigger a start. Read-only tools use `READONLY_TOOL_TIMEOUT` (200 s) so a cold start fits. Pair it with sd-server's `--weight-residency-ttl` so idle weights unload while the server stays up.

### Async job polling

`_poll_job` pulls `/sdcpp/v1/jobs/{id}` every 500ms (default). Terminal states: `completed | failed | cancelled`. It reports status transitions via `ctx.info` and elapsed-vs-timeout via `ctx.report_progress`. Newer sd-server builds expose a `progress` object (`completed`/`total`/`stage`/`elapsed_ms`) and epoch-**ms** `started`/`completed` timestamps; `_job_duration_seconds` handles both old and new.

### Status line: what actually ran, and how fast

Each `generate_image` result has a `status_line` (also in the display reminder, so the model shows it), backed by two fields:

- `used`: CFG, steps, size, sampler etc. parsed by `_used_settings` from the first image's `generation_info` (the executed DGL program's `var { ... }` block). These are the resolved values, so a server default such as CFG 7.0 shows up even when the request left it out.
- `timing`: collected by `_RunStats` from `progress` on each poll, because the server only reports the current stage. `seconds_per_step` leaves out the first step (loading/warmup); it's approximate, and `null` when a run is too short to time.

Older servers lack these fields; the status line then just gets shorter.

### Video: `generate_video`, `check_video`, `cancel_video`

Deliberately few knobs: prompt, first/last frame, seconds, orientation. Size is one pixel budget (~0.41 MP) so memory use and the length cap barely depend on shape: `VIDEO_SIZES` (864x480, 480x864, 640x640) for `orientation`, or `_size_like`, which matches the first/last frame's proportions when `orientation` is omitted, and steps, sigmas and fps come from the recipe. Those are sent on every request (`_apply_recipe_defaults`), because distilled video models only work with their own schedule.

- **Length:** `_video_frames` rounds to the nearest point on the recipe's `video_constraints` grid (17n+5 for MiniMax-H3). The 13 s default cap (`video_max_seconds`) is measured on a 5060 Ti 16GB: 15.1 s fit on a fresh sd-server but ran out of memory on one that had been up for two days, 14.4 s fit on that one.
- **Frames:** turned upright per EXIF and center-cropped here, so the shape sent always matches the image sent.
- **Waiting:** `generate_video` blocks up to `wait` seconds, then returns `status: running` and a `job_id`. `_video_jobs` keeps what `check_video` needs to save the clip; it's in memory, so a job from an earlier process is saved with default names. If the client gave up on the call and never saw the id, `check_video()` without one takes the latest job.
- **Previews:** MCP has no video content type. The result carries a markdown link (`display_markdown`) and, when ffmpeg is found, a contact sheet of six frames.
- **Image vs video models:** a preset is video when its recipe has `defaults.video_frames`; `list_models` shows this as `kind`, and each tool only resolves names of its own kind. A video leaves its model loaded, so `generate_video` saves the image model it replaced (`last_image_model` next to `models.json`) and `generate_image` switches back to it when `model` is omitted (`_image_model_to_restore`).
- **New files:** sd-server scans its folders at startup only. An unknown model name triggers one `POST /sdcpp/v1/models/refresh` before failing.

Not covered: Ref2V, control video, video LoRAs, and joining clips (sd.cpp's `minimax-h3-av-continuation.dgl` template does that through `/sdcpp/v1/dgl/jobs`).

### No cancel tool for images

`generate_image` is a blocking MCP call, so there's no separate client to issue a cancel from. Current sd-server builds can cancel a running job (`features.cancel_generating`), older ones only a queued one.

### Safety Limits

| Constant | Value | Purpose |
|----------|-------|---------|
| `MAX_INPUT_IMAGE_SIZE` | 20 MB | Caps file-path input images |
| `DEFAULT_POLL_TIMEOUT` | 600 s | Max wait for a job to reach terminal state |
| `DEFAULT_POLL_INTERVAL` | 500 ms | Time between `/jobs/{id}` pulls |

### FastMCP 3.x

- Built against `fastmcp>=3.0.1`. Uses `timeout=` and `annotations=ToolAnnotations(...)` on `@mcp.tool`.
- `ctx.report_progress`, `ctx.info` are **async** — always `await`.
- Tools return `dict[str, Any]` (paths + meta) rather than `str`.

## Testing

```bash
# Install dev dependencies
uv sync --all-extras

# Unit tests (no sd-server needed)
uv run pytest tests/test_server.py tests/test_video.py -v

# Live smoke test (requires running sd-server)
uv run python tests/test_connectivity.py
```

Unit tests cover: path sandboxing (incl. symlink escape), output-dir resolution (XDG default / relative→CWD / absolute), input-image resolution (path / base64 / data URL / traversal blocked / missing / garbage rejected), request body assembly (optional-field omission rule, guidance nesting, LoRA passthrough, img_cfg not synthesized), slug safety, image file writing (indexed names, jpeg→jpg, collision suffix), and job polling (completed / failed / timeout) with mocked HTTP.

`test_connectivity.py` honors `SDCPP_HOST` and generates a tiny 256×256 image with low steps, verifying the returned path exists and is a non-empty file.

## Installing sdcpppal cleanly (uv tool)

sdcpppal runs as a `uv tool` — `uv sync` does **not** update what your MCP client invokes.

**To deploy changes:**
1. Bump version in `pyproject.toml` AND `src/sdcpppal/__init__.py`
2. `uv cache clean --force sdcpppal`
3. `uv tool install --force /home/atobey/src/sdcpppal`
4. Verify: `grep <your_change> ~/.local/share/uv/tools/sdcpppal/lib/python3.*/site-packages/sdcpppal/server.py`
5. `/mcp` in Claude Code to reconnect

Without the version bump, uv may serve a stale cached wheel even with `--force`.

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `SDCPP_HOST` | No | sd-server base URL (default `http://localhost:1234`) |
| `XDG_DATA_HOME` | No | Determines default output dir (default `~/.local/share`) |

## Configuration: `~/.config/sdcpppal/config.toml`

```toml
sdcpp_host = "http://localhost:1234"
output_dir = "~/Pictures/sdcpppal"
inline_images = true     # return previews as MCP image content
inline_max_side = 1024   # px, longest side of the preview
default_model = "z_image_turbo_int8_convrot"   # loaded when sd-server has none
start_command = ["ssh", "gpu-host", "~/start-sd-server.sh"]   # run when sd-server isn't reachable
start_timeout = 150      # seconds to wait for start_command
video_max_seconds = 13   # longest clip generate_video accepts
input_dirs = ["~/Pictures", "~/Documents/vault"]   # extra folders input images may come from

[models.my-anima]        # optional: pin a preset by hand
recipe = "anima"
models = { diffusion_model = "diffusion_models/Anthroblend-anima.safetensors", llm = "text_encoders/qwen3-0.6b-q8.gguf", vae = "vae/qwen_image_vae.safetensors" }

[models."SenseNova-U1.6-8B-MoT-Q4_0"]   # a preset with its own LoRA and defaults
recipe = "sensenova-u15"
models = { model = "checkpoints/SenseNova-U1.6-8B-MoT-Q4_0.gguf" }
lora = ["SenseNova-U1.6-8step-sdcpp.safetensors"]
defaults = { steps = 8, cfg_scale = 1, width = 2048, height = 2048 }
```

CLI flags override config file values:

| Option | Description |
|--------|-------------|
| `--sdcpp-host URL` | Override `SDCPP_HOST` env |
| `--output-dir DIR` | Default output directory |
| `--no-inline` | Paths only by default (no inline previews) |
| `--inline-max-side PX` | Longest side of inline previews |
| `--debug` | Debug logging |

## sd-server capabilities gotchas

- `sd-server` holds one model at a time; switching via `img_gen`'s `model` field reloads weights.
- Job snapshots use epoch-ms timestamps on current builds.
- `features.cancel_generating` is `true` on current builds; older ones can only cancel queued jobs.
- LoRA: `<lora:...>` prompt tags are intentionally unsupported — use the `lora` array.
- Model-specific sampler/scheduler lists: always discover via `/sdcpp/v1/capabilities` rather than shipping a static list.
