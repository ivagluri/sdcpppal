"""Unit tests for sdcpppal — no sd-server required."""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path

import pytest

from sdcpppal import server as S


# ─────────────────────────────────────────────────────────────────────────────
# Path sandboxing
# ─────────────────────────────────────────────────────────────────────────────


class TestValidatePath:
    def setup_method(self, method):
        S._project_root = None
        S._default_output_dir = None
        S._input_dirs = []
        S._written_dirs.clear()

    def teardown_method(self, method):
        S._input_dirs = []
        S._written_dirs.clear()

    def test_folder_written_to_is_allowed(self, tmp_path, monkeypatch):
        cwd = tmp_path / "cwd"
        desk = tmp_path / "Desktop"
        cwd.mkdir()
        monkeypatch.chdir(cwd)
        out = S.resolve_output_dir(str(desk))
        (out / "corgi.png").write_bytes(b"x")
        assert S._validate_path(str(desk / "corgi.png")) == (desk / "corgi.png").resolve()

    def test_inside_cwd_relative(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "a.png").write_bytes(b"x")
        p = S._validate_path("a.png")
        assert p == (tmp_path / "a.png").resolve()

    def test_traversal_dotdot_blocked(self, tmp_path, monkeypatch):
        sub = tmp_path / "sub"
        sub.mkdir()
        monkeypatch.chdir(sub)
        with pytest.raises(ValueError, match="outside the folders"):
            S._validate_path("../secret.png")

    def test_absolute_outside_blocked(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        with pytest.raises(ValueError, match="outside the folders"):
            S._validate_path("/etc/passwd")

    def test_symlink_to_absolute_outside_blocked(self, tmp_path, monkeypatch):
        outside = tmp_path.parent / "outside.png"
        outside.write_bytes(b"x")
        try:
            monkeypatch.chdir(tmp_path)
            link = tmp_path / "link.png"
            link.symlink_to(outside)
            with pytest.raises(ValueError):
                S._validate_path("link.png")
        finally:
            outside.unlink(missing_ok=True)

    def test_configured_input_dir_allowed(self, tmp_path, monkeypatch):
        cwd = tmp_path / "cwd"
        vault = tmp_path / "vault"
        cwd.mkdir()
        vault.mkdir()
        (vault / "rex.png").write_bytes(b"x")
        monkeypatch.chdir(cwd)
        with pytest.raises(ValueError, match="input_dirs"):
            S._validate_path(str(vault / "rex.png"))
        S._input_dirs = [vault.resolve()]
        assert S._validate_path(str(vault / "rex.png")) == (vault / "rex.png").resolve()

    def test_default_output_dir_allowed(self, tmp_path, monkeypatch):
        cwd = tmp_path / "cwd"
        outputs = tmp_path / "outputs"
        cwd.mkdir()
        outputs.mkdir()
        (outputs / "made.png").write_bytes(b"x")
        monkeypatch.chdir(cwd)
        S._default_output_dir = outputs
        assert S._validate_path(str(outputs / "made.png")) == (outputs / "made.png").resolve()

    def test_tilde_expanded(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        (tmp_path / "pics").mkdir()
        (tmp_path / "pics" / "a.png").write_bytes(b"x")
        monkeypatch.chdir(tmp_path / "pics")
        assert S._validate_path("~/pics/a.png") == (tmp_path / "pics" / "a.png").resolve()

    def test_sibling_prefix_not_allowed(self, tmp_path, monkeypatch):
        (tmp_path / "vault").mkdir()
        (tmp_path / "vault-evil").mkdir()
        (tmp_path / "vault-evil" / "x.png").write_bytes(b"x")
        monkeypatch.chdir(tmp_path / "vault")
        with pytest.raises(ValueError):
            S._validate_path(str(tmp_path / "vault-evil" / "x.png"))


# ─────────────────────────────────────────────────────────────────────────────
# Output directory resolution
# ─────────────────────────────────────────────────────────────────────────────


class TestResolveOutputDir:
    def setup_method(self, method):
        S._project_root = None
        S._default_output_dir = None

    def test_none_returns_configured_default(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        configured = tmp_path / "xdg_home"
        S._default_output_dir = configured
        out = S.resolve_output_dir(None)
        assert out == configured.resolve()
        assert out.is_dir()

    def test_relative_resolves_under_workspace(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        S._default_output_dir = tmp_path / "xdg"
        out = S.resolve_output_dir("./generated")
        assert out == (tmp_path / "generated").resolve()
        assert out.is_dir()

    def test_absolute_used_as_is(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        S._default_output_dir = tmp_path / "xdg"
        target = tmp_path / "absolute_here"
        out = S.resolve_output_dir(str(target))
        assert out == target.resolve()
        assert out.is_dir()

    def test_xdg_default_honors_env(self, monkeypatch, tmp_path):
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        out = S._xdg_default_output_dir()
        assert out == tmp_path / "sdcpppal" / "outputs"


# ─────────────────────────────────────────────────────────────────────────────
# Input image resolution
# ─────────────────────────────────────────────────────────────────────────────


# 1x1 PNG
_TINY_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4"
    "890000000d49444154789c636001000000050001d3a6e8b80000000049454e44ae426082"
)


class TestResolveInputImage:
    def setup_method(self, method):
        S._project_root = None

    def test_path_to_image(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "pic.png").write_bytes(_TINY_PNG)
        out = S._resolve_input_image("pic.png")
        assert base64.standard_b64decode(out) == _TINY_PNG

    def test_data_url(self):
        b64 = base64.standard_b64encode(_TINY_PNG).decode("ascii")
        url = f"data:image/png;base64,{b64}"
        assert S._resolve_input_image(url) == b64

    def test_raw_base64_passthrough(self):
        b64 = base64.standard_b64encode(_TINY_PNG).decode("ascii")
        assert S._resolve_input_image(b64) == b64

    def test_path_traversal_blocked(self, tmp_path, monkeypatch):
        sub = tmp_path / "sub"
        sub.mkdir()
        monkeypatch.chdir(sub)
        with pytest.raises(ValueError):
            S._resolve_input_image("../outside.png")

    def test_missing_file(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        with pytest.raises(ValueError, match="does not exist"):
            S._resolve_input_image("nope.png")

    def test_garbage_rejected(self):
        with pytest.raises(ValueError):
            S._resolve_input_image("!@#$%not-base64-not-a-path")

    def test_empty_rejected(self):
        with pytest.raises(ValueError):
            S._resolve_input_image("")


# ─────────────────────────────────────────────────────────────────────────────
# Request body construction
# ─────────────────────────────────────────────────────────────────────────────


class TestBuildRequestBody:
    def test_minimal(self):
        body = S._build_request_body(prompt="a cat")
        assert body["prompt"] == "a cat"
        assert body["negative_prompt"] == ""
        assert body["output_format"] == "png"
        # Optional fields must NOT be present
        assert "sample_params" not in body
        assert "width" not in body
        assert "seed" not in body
        assert "strength" not in body

    def test_unset_sampler_fields_omitted(self):
        """Per api.md: scheduler, sample_method, eta, flow_shift, img_cfg must be omitted when unset."""
        body = S._build_request_body(prompt="p", steps=20)
        sp = body.get("sample_params", {})
        # Only sample_steps should be present — no scheduler, no sample_method
        assert sp == {"sample_steps": 20}, sp
        assert "scheduler" not in sp
        assert "sample_method" not in sp

    def test_sampler_and_scheduler_passed_through(self):
        body = S._build_request_body(
            prompt="p", sampler="euler_a", scheduler="karras", steps=28
        )
        assert body["sample_params"] == {
            "sample_method": "euler_a",
            "scheduler": "karras",
            "sample_steps": 28,
        }

    def test_cfg_nests_into_guidance(self):
        body = S._build_request_body(prompt="p", cfg=7.5, distilled_guidance=3.5)
        assert body["sample_params"]["guidance"] == {
            "txt_cfg": 7.5,
            "distilled_guidance": 3.5,
        }

    def test_img_cfg_not_synthesized(self):
        """We never insert img_cfg unless caller provided it — server-side default matters."""
        body = S._build_request_body(prompt="p", cfg=7.5)
        guidance = body["sample_params"]["guidance"]
        assert "img_cfg" not in guidance

    def test_init_image_fields(self):
        body = S._build_request_body(
            prompt="p",
            init_image_b64="AAAA",
            mask_image_b64="BBBB",
            strength=0.6,
        )
        assert body["init_image"] == "AAAA"
        assert body["mask_image"] == "BBBB"
        assert body["strength"] == 0.6

    def test_ref_images_passed_as_array(self):
        body = S._build_request_body(
            prompt="p", ref_images_b64=["A==", "B=="]
        )
        assert body["ref_images"] == ["A==", "B=="]

    def test_empty_ref_images_omitted(self):
        body = S._build_request_body(prompt="p", ref_images_b64=None)
        assert "ref_images" not in body

    def test_lora_passed_through(self):
        lora = [{"path": "foo.safetensors", "multiplier": 0.8}]
        body = S._build_request_body(prompt="p", lora=lora)
        assert body["lora"] == lora

    def test_dimensions_and_seed(self):
        body = S._build_request_body(
            prompt="p", width=768, height=512, seed=42, batch_count=2
        )
        assert body["width"] == 768
        assert body["height"] == 512
        assert body["seed"] == 42
        assert body["batch_count"] == 2


# ─────────────────────────────────────────────────────────────────────────────
# Slug + image writing
# ─────────────────────────────────────────────────────────────────────────────


class TestSlugify:
    def test_basic(self):
        assert S._slugify("a cat on a mat") == "a_cat_on_a_mat"

    def test_strips_special_chars(self):
        assert S._slugify("Hello! World?? (2026)") == "hello_world_2026"

    def test_max_len(self):
        s = S._slugify("x" * 500, max_len=10)
        assert len(s) <= 10

    def test_empty_fallback(self):
        assert S._slugify("   ") == "img"
        assert S._slugify("!@#$%") == "img"


class TestWriteImages:
    def test_writes_all_with_indexed_names(self, tmp_path):
        b64 = base64.standard_b64encode(_TINY_PNG).decode("ascii")
        images = [
            {"index": 0, "b64_json": b64},
            {"index": 1, "b64_json": b64},
        ]
        paths = S._write_images(images, tmp_path, "png", "myprefix")
        assert len(paths) == 2
        assert all(p.exists() for p in paths)
        assert all(p.read_bytes() == _TINY_PNG for p in paths)
        names = [p.name for p in paths]
        assert any("myprefix_" in n and "_00." in n for n in names)
        assert any("myprefix_" in n and "_01." in n for n in names)

    def test_jpeg_becomes_jpg_extension(self, tmp_path):
        b64 = base64.standard_b64encode(b"fakejpeg").decode("ascii")
        paths = S._write_images(
            [{"index": 0, "b64_json": b64}], tmp_path, "jpeg", "x"
        )
        assert paths[0].suffix == ".jpg"

    def test_skips_image_without_b64(self, tmp_path):
        paths = S._write_images(
            [{"index": 0, "b64_json": None}], tmp_path, "png", "x"
        )
        assert paths == []

    def test_collision_gets_suffix(self, tmp_path, monkeypatch):
        # Force a deterministic timestamp so the first and second call collide.
        fixed_ts = 1_700_000_000_000
        monkeypatch.setattr(S.time, "time", lambda: fixed_ts / 1000)
        b64 = base64.standard_b64encode(_TINY_PNG).decode("ascii")

        first = S._write_images(
            [{"index": 0, "b64_json": b64}], tmp_path, "png", "p"
        )
        second = S._write_images(
            [{"index": 0, "b64_json": b64}], tmp_path, "png", "p"
        )
        assert len(first) == 1 and len(second) == 1
        assert first[0] != second[0]
        assert first[0].exists() and second[0].exists()
        # Second name carries a disambiguator
        assert "_1." in second[0].name or "_2." in second[0].name


# ─────────────────────────────────────────────────────────────────────────────
# Job polling
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
class TestPollJob:
    async def test_returns_on_completed(self, monkeypatch):
        calls = {"n": 0}

        async def fake_get(path):
            calls["n"] += 1
            if calls["n"] < 3:
                return {"id": "j1", "status": "generating"}
            return {
                "id": "j1",
                "status": "completed",
                "result": {"output_format": "png", "images": []},
            }

        monkeypatch.setattr(S, "_get_json", fake_get)
        result = await S._poll_job("j1", timeout=5.0, ctx=None, poll_interval=0.0)
        assert result["status"] == "completed"
        assert calls["n"] == 3

    async def test_returns_on_failed(self, monkeypatch):
        async def fake_get(path):
            return {"id": "j1", "status": "failed", "error": {"code": "x", "message": "y"}}

        monkeypatch.setattr(S, "_get_json", fake_get)
        result = await S._poll_job("j1", timeout=5.0, ctx=None, poll_interval=0.0)
        assert result["status"] == "failed"

    async def test_times_out(self, monkeypatch):
        async def fake_get(path):
            return {"id": "j1", "status": "generating"}

        monkeypatch.setattr(S, "_get_json", fake_get)
        with pytest.raises(TimeoutError):
            await S._poll_job("j1", timeout=0.1, ctx=None, poll_interval=0.01)

    async def test_no_progress_on_terminal_cycle(self, monkeypatch):
        # Regression: a progress notification sent on the same cycle the job
        # reaches a terminal state races the tool return. It can arrive at
        # Claude Code's MCP client after the progressToken has been released,
        # which the client treats as a fatal stdio transport error and drops
        # the connection — killing the sdcpppal process. See MCP log entry:
        #   "Received a progress notification for an unknown token:
        #    {progress: 14.67, total: 600, progressToken: 18}"
        # The terminal cycle must NOT call ctx.report_progress.
        calls = {"n": 0}

        async def fake_get(path):
            calls["n"] += 1
            if calls["n"] < 3:
                return {"id": "j1", "status": "generating"}
            return {
                "id": "j1",
                "status": "completed",
                "result": {"output_format": "png", "images": []},
            }

        class RecordingCtx:
            def __init__(self):
                self.progress_calls = 0

            async def info(self, _msg):
                pass

            async def report_progress(self, _done, _total):
                self.progress_calls += 1

        ctx = RecordingCtx()
        monkeypatch.setattr(S, "_get_json", fake_get)
        result = await S._poll_job("j1", timeout=5.0, ctx=ctx, poll_interval=0.0)
        assert result["status"] == "completed"
        assert calls["n"] == 3
        assert ctx.progress_calls == 2, (
            f"report_progress called {ctx.progress_calls}x; expected 2 "
            "(one per non-terminal poll). Terminal cycle must skip progress."
        )


# ─────────────────────────────────────────────────────────────────────────────
# Inline image content
# ─────────────────────────────────────────────────────────────────────────────


def _png_bytes(w: int, h: int, mode: str = "RGB") -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new(mode, (w, h), (200, 30, 30) if mode == "RGB" else (200, 30, 30, 128)).save(
        buf, format="PNG"
    )
    return buf.getvalue()


class TestInlinePreview:
    def _decode(self, b64: str):
        import io

        from PIL import Image

        return Image.open(io.BytesIO(base64.standard_b64decode(b64)))

    def test_downscales_to_max_side(self):
        b64, mime = S._inline_preview(_png_bytes(2048, 1024), 512)
        assert mime == "image/jpeg"
        assert self._decode(b64).size == (512, 256)

    def test_never_upscales(self):
        b64, _ = S._inline_preview(_png_bytes(256, 128), 1024)
        assert self._decode(b64).size == (256, 128)

    def test_alpha_flattened(self):
        b64, mime = S._inline_preview(_png_bytes(64, 64, "RGBA"), 1024)
        assert mime == "image/jpeg"
        assert self._decode(b64).mode == "RGB"


@pytest.mark.asyncio
class TestGenerateImageInline:
    def _fake_server(self, monkeypatch, n_images=1):
        png = base64.standard_b64encode(_png_bytes(1536, 1536)).decode()

        async def fake_post(path, body):
            return {"id": "j1"}

        async def fake_get(path):
            return {
                "id": "j1",
                "status": "completed",
                "result": {
                    "output_format": "png",
                    "images": [{"index": i, "b64_json": png} for i in range(n_images)],
                },
            }

        monkeypatch.setattr(S, "_post_json", fake_post)
        monkeypatch.setattr(S, "_get_json", fake_get)
        monkeypatch.setattr(S, "DEFAULT_POLL_INTERVAL", 0.0)

    async def _call(self, args):
        from fastmcp import Client

        async with Client(S.mcp) as c:
            return await c.call_tool_mcp("generate_image", args)

    async def test_inline_by_default(self, tmp_path, monkeypatch):
        self._fake_server(monkeypatch, n_images=2)
        monkeypatch.setattr(S, "_inline_default", True)
        r = await self._call({"prompt": "a cat", "output_dir": str(tmp_path)})
        kinds = [c.type for c in r.content]
        assert kinds == ["text", "text", "image", "image"]
        assert r.content[2].mimeType == "image/jpeg"
        md = r.structuredContent["display_markdown"]
        assert md == [f"![a cat](<{p}>)" for p in r.structuredContent["paths"]]
        reminder = r.content[1].text
        assert "has NOT seen" in reminder
        assert all(line in reminder for line in md)
        assert r.structuredContent["count"] == 2
        assert r.structuredContent["inline"] is True
        for p in r.structuredContent["paths"]:
            assert Path(p).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"  # full-res original on disk

    async def test_inline_false_paths_only(self, tmp_path, monkeypatch):
        self._fake_server(monkeypatch)
        r = await self._call({"prompt": "a cat", "output_dir": str(tmp_path), "inline": False})
        # No previews, but the user still needs to be shown the image.
        assert [c.type for c in r.content] == ["text", "text"]
        assert r.structuredContent["display_markdown"][0] in r.content[1].text
        assert r.structuredContent["inline"] is False

    async def test_config_default_off(self, tmp_path, monkeypatch):
        self._fake_server(monkeypatch)
        monkeypatch.setattr(S, "_inline_default", False)
        r = await self._call({"prompt": "a cat", "output_dir": str(tmp_path)})
        assert [c.type for c in r.content] == ["text", "text"]

    async def test_error_still_plain(self, monkeypatch):
        r = await self._call({"prompt": "   "})
        assert "error" in r.content[0].text


class TestJobDuration:
    def test_prefers_elapsed_ms(self):
        job = {"started": 1797842222650, "completed": 1797842224653, "progress": {"elapsed_ms": 2003}}
        assert S._job_duration_seconds(job) == 2.003

    def test_epoch_ms_timestamps(self):
        assert S._job_duration_seconds({"started": 1797842222650, "completed": 1797842224650}) == 2.0

    def test_epoch_seconds_timestamps(self):
        assert S._job_duration_seconds({"started": 1797842222, "completed": 1797842224}) == 2.0

    def test_missing(self):
        assert S._job_duration_seconds({}) is None


class TestDisplayRule:
    def test_markdown_alt_sanitized(self):
        assert S._markdown_alt("a [weird]\nprompt") == "a weird prompt"
        assert S._markdown_alt("") == "generated image"
        assert len(S._markdown_alt("x" * 200)) == 80

    @pytest.mark.asyncio
    async def test_rule_in_tool_description_and_instructions(self):
        from fastmcp import Client

        async with Client(S.mcp) as c:
            tool = [t for t in await c.list_tools() if t.name == "generate_image"][0]
            assert "cannot see the result until you show" in tool.description
            assert "ABSOLUTE" in tool.description
        assert "CANNOT see generated images" in S.mcp.instructions

    @pytest.mark.asyncio
    async def test_paths_with_spaces_wrapped(self, tmp_path, monkeypatch):
        TestGenerateImageInline()._fake_server(monkeypatch)
        from fastmcp import Client

        out = tmp_path / "My Vault" / "Attachments"
        async with Client(S.mcp) as c:
            r = await c.call_tool_mcp(
                "generate_image",
                {"prompt": "x", "output_dir": str(out), "filename_prefix": "Bruno - noir", "inline": False},
            )
        (line,) = r.structuredContent["display_markdown"]
        assert line.startswith("![Bruno - noir](<" + str(out))
        assert line.endswith(".png>)")


# ─────────────────────────────────────────────────────────────────────────────
# Model presets
# ─────────────────────────────────────────────────────────────────────────────

ZIT = {
    "diffusion_model": "diffusion_models/z_image_turbo.safetensors",
    "llm": "text_encoders/qwen_3_4b.safetensors",
    "vae": "vae/flux1-ae.safetensors",
}
ANIMA = {
    "diffusion_model": "diffusion_models/Anthroblend-anima.safetensors",
    "llm": "text_encoders/qwen3-0.6b-q8.gguf",
    "vae": "vae/qwen_image_vae.safetensors",
}
RECIPES = [
    {"id": "z-image-turbo", "name": "Z-Image Turbo",
     "defaults": {"cfg_scale": 1, "steps": 9, "sampling_method": "euler", "width": 1024, "height": 1024}},
    {"id": "anima", "name": "Anima",
     "defaults": {"cfg_scale": 4, "steps": 20, "sampling_method": "euler", "width": 1024, "height": 1024}},
]


class FakeSd:
    """Fake sd-server: tracks loaded model, honours per-request model switches."""

    def __init__(self, loaded=None, files=None):
        self.loaded = loaded  # (recipe, models) or None
        self.files = files if files is not None else list(ZIT.values()) + list(ANIMA.values())
        self.bodies: list[dict] = []

    async def get(self, path):
        if path == "/sdcpp/v1/models/status":
            if not self.loaded:
                return {"state": "empty", "recipe": None, "models": {}}
            return {"state": "configured", "recipe": self.loaded[0], "models": dict(self.loaded[1])}
        if path == "/sdcpp/v1/model-files":
            return {"files": [{"id": f} for f in self.files]}
        if path == "/sdcpp/v1/recipes":
            return {"recipes": RECIPES}
        if path.startswith("/sdcpp/v1/jobs/"):
            png = base64.standard_b64encode(_png_bytes(64, 64)).decode()
            return {"id": "j1", "status": "completed",
                    "result": {"output_format": "png", "images": [{"index": 0, "b64_json": png}]}}
        raise AssertionError(path)

    async def post(self, path, body):
        import httpx

        self.bodies.append(body)
        if "model" in body:
            self.loaded = (body["model"]["recipe"], body["model"]["models"])
        if not self.loaded:
            req = httpx.Request("POST", "http://sd" + path)
            resp = httpx.Response(
                503, request=req,
                json={"error": "No current model is configured", "code": "model_not_loaded"},
            )
            raise httpx.HTTPStatusError("503", request=req, response=resp)
        return {"id": "j1"}


@pytest.fixture
def fake_sd(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(S, "_config_models", {})
    monkeypatch.setattr(S, "_default_model", None)
    monkeypatch.setattr(S, "_default_output_dir", tmp_path / "out")
    # Learning/config tests: no built-in family detection (tested separately).
    monkeypatch.setattr(S, "_FAMILY_RULES", [])

    def install(**kw):
        sd = FakeSd(**kw)
        monkeypatch.setattr(S, "_get_json", sd.get)
        monkeypatch.setattr(S, "_post_json", sd.post)
        return sd

    return install


async def _call(name, args):
    from fastmcp import Client

    async with Client(S.mcp) as c:
        return await c.call_tool_mcp(name, args)


def _out(r):
    """Tool output as a dict: structured content, or the JSON text for error dicts."""
    import json

    return r.structuredContent if r.structuredContent is not None else json.loads(r.content[0].text)


def _learn(sd_models, recipe):
    S._learn_from_status({"state": "configured", "recipe": recipe, "models": sd_models})


@pytest.mark.asyncio
class TestModelPresets:
    async def test_learns_loaded_model_and_lists_it(self, fake_sd):
        fake_sd(loaded=("z-image-turbo", ZIT))
        r = await _call("list_models", {})
        out = r.structuredContent
        assert out["loaded"] == "z_image_turbo"
        assert out["models"] == [{
            "name": "z_image_turbo", "family": "Z-Image Turbo", "kind": "image", "loaded": True, "edits": False,
            "default_size": "1024x1024", "default_steps": 9,
        }]
        assert "z_image_turbo" in S._load_learned()

    async def test_ignores_unconfigured_and_current_pseudo_recipe(self, fake_sd):
        assert S._learn_from_status({"state": "empty"}) is None
        assert S._learn_from_status({"state": "configured", "recipe": "@current", "models": ZIT}) is None
        assert S._load_learned() == {}

    async def test_hides_presets_with_missing_files_or_recipe(self, fake_sd):
        fake_sd(loaded=None, files=list(ZIT.values()))  # anima files gone
        _learn(ZIT, "z-image-turbo")
        _learn(ANIMA, "anima")
        S._learn_from_status({"state": "configured", "recipe": "gone-recipe",
                              "models": {"diffusion_model": ZIT["diffusion_model"].replace("z_", "y_")}})
        r = await _call("list_models", {})
        assert [m["name"] for m in r.structuredContent["models"]] == ["z_image_turbo"]

    async def test_config_presets_listed(self, fake_sd, monkeypatch):
        fake_sd(loaded=None)
        monkeypatch.setattr(S, "_config_models", {"my-anima": {"recipe": "anima", "models": ANIMA}})
        r = await _call("list_models", {})
        assert [m["name"] for m in r.structuredContent["models"]] == ["my-anima"]

    async def test_switch_applies_recipe_defaults_but_caller_wins(self, fake_sd, tmp_path):
        sd = fake_sd(loaded=("z-image-turbo", ZIT))
        _learn(ANIMA, "anima")
        r = await _call("generate_image", {"prompt": "x", "model": "Anthroblend-anima",
                                           "steps": 30, "output_dir": str(tmp_path), "inline": False})
        assert r.structuredContent["model"] == "Anthroblend-anima"
        body = sd.bodies[-1]
        assert body["model"] == {"recipe": "anima", "models": ANIMA}
        assert body["sample_params"]["sample_steps"] == 30          # caller
        assert body["sample_params"]["guidance"]["txt_cfg"] == 4     # recipe default
        assert body["width"] == 1024

    async def test_naming_loaded_model_does_not_switch(self, fake_sd, tmp_path):
        sd = fake_sd(loaded=("z-image-turbo", ZIT))
        await _call("generate_image", {"prompt": "x", "model": "z_image_turbo",
                                       "output_dir": str(tmp_path), "inline": False})
        assert "model" not in sd.bodies[-1]
        assert "sample_params" not in sd.bodies[-1]  # no defaults injected

    async def test_unknown_model_lists_names(self, fake_sd):
        fake_sd(loaded=("z-image-turbo", ZIT))
        out = _out(await _call("generate_image", {"prompt": "x", "model": "nope"}))
        assert "unknown model 'nope'" in out["error"]
        assert "z_image_turbo" in out["error"]

    async def test_nothing_loaded_gives_clear_error(self, fake_sd):
        fake_sd(loaded=None)
        _learn(ZIT, "z-image-turbo")
        out = _out(await _call("generate_image", {"prompt": "x"}))
        assert out["error_code"] == "model_not_loaded"
        assert "model=<name>" in out["error"]
        assert out["models"] == ["z_image_turbo"]

    async def test_nothing_loaded_and_nothing_learned(self, fake_sd):
        fake_sd(loaded=None)
        out = _out(await _call("generate_image", {"prompt": "x"}))
        assert "load a model once in the sd-server web UI" in out["error"]

    async def test_nothing_loaded_uses_default_model(self, fake_sd, monkeypatch, tmp_path):
        sd = fake_sd(loaded=None)
        _learn(ANIMA, "anima")
        monkeypatch.setattr(S, "_default_model", "Anthroblend-anima")
        r = await _call("generate_image", {"prompt": "x", "output_dir": str(tmp_path), "inline": False})
        assert r.structuredContent["model"] == "Anthroblend-anima"
        assert len(sd.bodies) == 2 and "model" in sd.bodies[1]

    async def test_get_current_model_reports_preset(self, fake_sd, monkeypatch):
        fake_sd(loaded=("z-image-turbo", ZIT))

        async def caps():
            return {"model": {"name": "z_image_turbo.safetensors"}}

        monkeypatch.setattr(S, "get_capabilities", caps)
        out = await S.get_current_model()
        assert out["loaded"] is True and out["preset"] == "z_image_turbo"
        assert out["edits"] is False

    async def test_get_current_model_flags_edit_capable(self, fake_sd, monkeypatch):
        fake_sd(loaded=("flux3-klein", ZIT))

        async def caps():
            return {"model": {"name": "flux3-image-klein-Q8_0.gguf"}}

        monkeypatch.setattr(S, "get_capabilities", caps)
        assert (await S.get_current_model())["edits"] is True


# The file ids on the maintainer's box at the time of writing, plus the
# recipes they map to per sd.cpp's docs/models/*.md.
REAL_FILES = [
    ("checkpoints", "checkpoints/v1-5-pruned-emaonly.safetensors"),
    ("diffusion_models", "diffusion_models/Anthroblend-anima.safetensors"),
    ("diffusion_models", "diffusion_models/flux3-image-klein-Q8_0.gguf"),
    ("diffusion_models", "diffusion_models/krea2_turbo_int8_convrot.safetensors"),
    ("diffusion_models", "diffusion_models/moss_image_base_int8_convrot.safetensors"),
    ("diffusion_models", "diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors"),
    ("diffusion_models", "diffusion_models/z_image_turbo_int8_convrot.safetensors"),
    ("loras", "lora/moss-totev-anthro.safetensors"),
    ("text_encoders", "text_encoders/Qwen3.5-9B-IQ4_XS.gguf"),
    ("text_encoders", "text_encoders/qwen3-0.6b-q8.gguf"),
    ("text_encoders", "text_encoders/qwen3vl_4b_int8_convrot.safetensors"),
    ("text_encoders", "text_encoders/qwen3vl_8b_int8_convrot.safetensors"),
    ("text_encoders", "text_encoders/qwen_3_4b.safetensors"),
    ("tokenizers", "tokenizers/tokenizer-moss.json"),
    ("vae", "vae/flux1-ae.safetensors"),
    ("vae", "vae/flux2-vae.safetensors"),
    ("vae", "vae/qwen_image_2.1_vae_bf16.safetensors"),
    ("vae", "vae/qwen_image_vae.safetensors"),
]


class TestFamilyDetection:
    def _detect(self, files=REAL_FILES):
        recipes = {r["recipe"]: {} for r in S._FAMILY_RULES}
        return S._detect_presets([{"category": c, "id": i} for c, i in files], recipes)

    def test_real_box(self):
        got = {n: (p["recipe"], p["models"]) for n, p in self._detect().items()}
        assert got == {
            "Anthroblend-anima": ("anima", {
                "diffusion_model": "diffusion_models/Anthroblend-anima.safetensors",
                "llm": "text_encoders/qwen3-0.6b-q8.gguf",
                "vae": "vae/qwen_image_vae.safetensors"}),
            "z_image_turbo_int8_convrot": ("z-image-turbo", {
                "diffusion_model": "diffusion_models/z_image_turbo_int8_convrot.safetensors",
                "llm": "text_encoders/qwen_3_4b.safetensors",
                "vae": "vae/flux1-ae.safetensors"}),
            "moss_image_base_int8_convrot": ("moss-image-base", {
                "diffusion_model": "diffusion_models/moss_image_base_int8_convrot.safetensors",
                "llm": "text_encoders/Qwen3.5-9B-IQ4_XS.gguf",
                "tokenizer": "tokenizers/tokenizer-moss.json",
                "vae": "vae/flux2-vae.safetensors"}),
            "qwen_image_2.1_turbo_int8_convrot": ("qwen-image-21-turbo", {
                "diffusion_model": "diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors",
                "llm": "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
                "vae": "vae/qwen_image_2.1_vae_bf16.safetensors"}),
            "flux3-image-klein-Q8_0": ("flux3-klein", {
                "diffusion_model": "diffusion_models/flux3-image-klein-Q8_0.gguf",
                "llm": "text_encoders/qwen3vl_4b_int8_convrot.safetensors",
                "vae": "vae/flux2-vae.safetensors"}),
            "v1-5-pruned-emaonly": ("sd1-checkpoint", {
                "model": "checkpoints/v1-5-pruned-emaonly.safetensors"}),
        }

    def test_krea2_offered_once_wan_vae_present(self):
        got = self._detect(REAL_FILES + [("vae", "vae/wan_2.1_vae.safetensors")])
        assert got["krea2_turbo_int8_convrot"]["recipe"] == "krea2-turbo"
        assert got["krea2_turbo_int8_convrot"]["models"]["vae"] == "vae/wan_2.1_vae.safetensors"

    def test_ideogram46(self):
        f = "diffusion_models/ideogram_4.6-Q8_0.gguf"
        assert self._detect(REAL_FILES + [("diffusion_models", f)])["ideogram_4.6-Q8_0"] == {
            "recipe": "ideogram4-6", "models": {
                "diffusion_model": f,
                "llm": "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
                "vae": "vae/flux2-vae.safetensors"}}

    def test_sensenova_u16_uses_u15_recipe(self):
        f = "checkpoints/SenseNova-U1.6-8B-MoT-Q4_0.gguf"
        got = self._detect(REAL_FILES + [("checkpoints", f)])
        assert got["SenseNova-U1.6-8B-MoT-Q4_0"] == {"recipe": "sensenova-u15", "models": {"model": f}}

    def test_missing_encoder_hides_family(self):
        files = [f for f in REAL_FILES if "qwen3-0.6b" not in f[1]]
        assert "Anthroblend-anima" not in self._detect(files)

    def test_unknown_recipe_on_server_skipped(self):
        files = [{"category": c, "id": i} for c, i in REAL_FILES]
        assert S._detect_presets(files, {"anima": {}}).keys() == {"Anthroblend-anima"}


def _catalog(**presets):
    return {
        "current": None, "current_models": {},
        "presets": {n: {"recipe": r, "models": {}, "recipe_info": {"name": fam}}
                    for n, (r, fam) in presets.items()},
    }


class TestResolveModelName:
    cat = _catalog(
        z_image_turbo_int8_convrot=("z-image-turbo", "Z-Image Turbo"),
        krea2_turbo_int8_convrot=("krea2-turbo", "Krea 2 Turbo"),
        **{"Anthroblend-anima": ("anima", "Anima")},
        **{"flux3-image-klein-Q8_0": ("flux3-klein", "FLUX.3 Image Klein")},
    )

    @pytest.mark.parametrize("query,expected", [
        ("z_image_turbo_int8_convrot", "z_image_turbo_int8_convrot"),
        ("z image", "z_image_turbo_int8_convrot"),
        ("Z-Image Turbo", "z_image_turbo_int8_convrot"),
        ("krea", "krea2_turbo_int8_convrot"),
        ("Krea 2", "krea2_turbo_int8_convrot"),
        ("anima", "Anthroblend-anima"),
        ("ANTHROBLEND", "Anthroblend-anima"),
        ("flux", "flux3-image-klein-Q8_0"),
        ("klein", "flux3-image-klein-Q8_0"),
    ])
    def test_loose_matches(self, query, expected):
        assert S._resolve_model_name(query, self.cat) == (expected, None)

    def test_ambiguous(self):
        name, err = S._resolve_model_name("turbo", self.cat)
        assert name is None and "matches several models" in err and "krea2_turbo_int8_convrot" in err

    def test_unknown(self):
        name, err = S._resolve_model_name("midjourney", self.cat)
        assert name is None and "unknown model 'midjourney'" in err

    def test_exact_family_beats_substring(self):
        cat = _catalog(a=("z-image", "Z-Image"), b=("z-image-turbo", "Z-Image Turbo"))
        assert S._resolve_model_name("z-image", cat) == ("a", None)
        assert S._resolve_model_name("z image turbo", cat) == ("b", None)


SPEED = "ZIT-8step.safetensors"


@pytest.mark.asyncio
class TestPresetLoras:
    """Config presets carrying a LoRA and defaults (e.g. a few-step distillation)."""

    @pytest.fixture
    def speedy(self, fake_sd, monkeypatch):
        def install(loaded, lora=SPEED, listed=SPEED):
            sd = fake_sd(loaded=loaded)

            async def get(path):
                if path == "/sdcpp/v1/capabilities":
                    return {"loras": [{"name": listed[:-12], "display_path": listed, "path": f"@ab/{listed}"},
                                      {"name": "style", "display_path": "style.safetensors", "path": "@ab/style.safetensors"}]}
                return await sd.get(path)

            monkeypatch.setattr(S, "_get_json", get)
            monkeypatch.setattr(S, "_config_models", {"z_image_turbo": S._parse_config_preset({
                "recipe": "z-image-turbo", "models": ZIT, "lora": [lora],
                "defaults": {"steps": 8, "cfg_scale": 1, "width": 2048, "height": 2048}})})
            return sd

        return install

    @pytest.mark.parametrize("args", [{}, {"model": "z image"}])
    async def test_applied_when_already_loaded(self, speedy, tmp_path, args):
        sd = speedy(("z-image-turbo", ZIT))
        await _call("generate_image", {"prompt": "x", "output_dir": str(tmp_path), "inline": False, **args})
        body = sd.bodies[-1]
        assert "model" not in body
        assert body["lora"] == [{"multiplier": 1.0, "path": f"@ab/{SPEED}"}]
        assert body["sample_params"] == {"guidance": {"txt_cfg": 1}, "sample_steps": 8}
        assert (body["width"], body["height"]) == (2048, 2048)

    async def test_callers_lora_replaces_default_on_switch(self, speedy, tmp_path):
        sd = speedy(("anima", ANIMA))
        style = {"path": "@ab/style.safetensors", "multiplier": 0.6}
        await _call("generate_image", {"prompt": "x", "model": "z image", "steps": 12, "lora": [style],
                                       "output_dir": str(tmp_path), "inline": False})
        body = sd.bodies[-1]
        assert body["model"]["recipe"] == "z-image-turbo"
        assert body["lora"] == [style]
        assert body["sample_params"]["sample_steps"] == 12
        assert body["sample_params"]["sample_method"] == "euler"  # still from the recipe

    async def test_callers_lora_replaces_default_when_loaded(self, speedy, tmp_path):
        sd = speedy(("z-image-turbo", ZIT))
        style = {"path": "@ab/style.safetensors", "multiplier": 1.0}
        await _call("generate_image", {"prompt": "x", "lora": [style], "steps": 4,
                                       "output_dir": str(tmp_path), "inline": False})
        body = sd.bodies[-1]
        assert body["lora"] == [style]
        assert body["sample_params"] == {"guidance": {"txt_cfg": 1}, "sample_steps": 4}

    @pytest.mark.parametrize("loaded,steps", [(("z-image-turbo", ZIT), None), (("anima", ANIMA), 9)])
    async def test_empty_lora_means_plain_model(self, speedy, tmp_path, loaded, steps):
        sd = speedy(loaded)
        await _call("generate_image", {"prompt": "x", "model": "z image", "lora": [],
                                       "output_dir": str(tmp_path), "inline": False})
        body = sd.bodies[-1]
        assert "lora" not in body
        assert body.get("sample_params", {}).get("sample_steps") == steps  # the recipe's own, not 8

    async def test_other_loaded_model_untouched(self, speedy, tmp_path):
        sd = speedy(("anima", ANIMA))
        await _call("generate_image", {"prompt": "x", "output_dir": str(tmp_path), "inline": False})
        assert "lora" not in sd.bodies[-1] and "sample_params" not in sd.bodies[-1]

    @pytest.mark.parametrize("args", [{}, {"model": "z image"}])
    async def test_missing_lora_is_an_error(self, speedy, args):
        sd = speedy(("z-image-turbo", ZIT), listed="other.safetensors")
        out = _out(await _call("generate_image", {"prompt": "x", **args}))
        assert SPEED in out["error"] and not sd.bodies

    async def test_listed_with_preset_defaults(self, speedy):
        speedy(("z-image-turbo", ZIT))
        (m,) = [m for m in (await _call("list_models", {})).structuredContent["models"] if m["loaded"]]
        assert m["default_steps"] == 8 and m["default_size"] == "2048x2048"
        assert m["default_lora"] == [SPEED]


KREA_LEARNED = {
    "diffusion_model": "diffusion_models/krea2_turbo.safetensors",
    "llm": "text_encoders/qwen3vl_4b.safetensors",
    "vae": "vae/qwen_image_vae.safetensors",
}
KREA_DOCS = {**KREA_LEARNED, "vae": "vae/wan_2.1_vae.safetensors"}


@pytest.mark.asyncio
class TestDocsBeatLearned:
    @pytest.fixture
    def krea_sd(self, monkeypatch, tmp_path):
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
        monkeypatch.setattr(S, "_config_models", {})
        monkeypatch.setattr(S, "_default_model", None)
        monkeypatch.setattr(S, "_default_output_dir", tmp_path / "out")
        recipes = RECIPES + [{"id": "krea2-turbo", "name": "Krea 2 Turbo",
                              "defaults": {"cfg_scale": 1, "steps": 8}}]
        sd = FakeSd(loaded=("krea2-turbo", KREA_LEARNED), files=list(KREA_DOCS.values()) + [KREA_LEARNED["vae"]])

        async def get(path):
            if path == "/sdcpp/v1/recipes":
                return {"recipes": recipes}
            if path == "/sdcpp/v1/model-files":
                cats = {"diffusion_models": "diffusion_models", "text_encoders": "text_encoders", "vae": "vae"}
                return {"files": [{"id": f, "category": cats[f.split("/")[0]]} for f in sd.files]}
            return await sd.get(path)

        monkeypatch.setattr(S, "_get_json", get)
        monkeypatch.setattr(S, "_post_json", sd.post)
        return sd

    async def test_docs_combo_listed_and_wrong_vae_not_loaded(self, krea_sd):
        out = (await _call("list_models", {})).structuredContent
        (krea,) = out["models"]
        assert krea["name"] == "krea2_turbo" and krea["loaded"] is False
        assert out["loaded"] is None and "differ" in out["note"]

    async def test_same_name_wrong_files_switches_to_docs_combo(self, krea_sd, tmp_path):
        r = await _call("generate_image", {"prompt": "x", "model": "krea", "inline": False,
                                           "output_dir": str(tmp_path)})
        assert r.structuredContent["model"] == "krea2_turbo"
        assert krea_sd.bodies[-1]["model"] == {"recipe": "krea2-turbo", "models": KREA_DOCS}
        # Now loaded with the docs files: a second call doesn't switch again.
        await _call("generate_image", {"prompt": "x", "model": "krea", "inline": False,
                                       "output_dir": str(tmp_path)})
        assert "model" not in krea_sd.bodies[-1]


# ─────────────────────────────────────────────────────────────────────────────
# On-demand start (start_command)
# ─────────────────────────────────────────────────────────────────────────────


class FlakyClient:
    """Refuses connections until `up` is set; then answers every request with {}."""

    def __init__(self):
        self.up = False
        self.requests = 0

    async def request(self, method, path, **kw):
        import httpx

        self.requests += 1
        if not self.up:
            raise httpx.ConnectError("Connection refused")
        return httpx.Response(200, json={"ok": True}, request=httpx.Request(method, "http://sd" + path))

    async def get(self, path, **kw):
        return await self.request("GET", path, **kw)


@pytest.mark.asyncio
class TestOnDemandStart:
    @pytest.fixture
    def flaky(self, monkeypatch, tmp_path):
        import sys

        client = FlakyClient()

        async def get_client():
            return client

        monkeypatch.setattr(S, "get_client", get_client)
        marker = tmp_path / "started"
        # The "start command": records it ran, then "starts" the server.
        monkeypatch.setattr(S, "_start_command", [sys.executable, "-c", f"open({str(marker)!r}, 'w').write('x')"])
        async def answers():  # "up" once the start command has run
            client.up = marker.exists()
            return client.up

        monkeypatch.setattr(S, "_answers", answers)
        return client, marker

    async def test_starts_then_retries(self, flaky):
        client, marker = flaky
        assert await S._get_json("/sdcpp/v1/capabilities") == {"ok": True}
        assert marker.exists()
        assert client.requests == 2  # refused, then retried after the start

    async def test_no_start_command_raises_original(self, flaky, monkeypatch):
        import httpx

        monkeypatch.setattr(S, "_start_command", None)
        with pytest.raises(httpx.ConnectError, match="Connection refused"):
            await S._get_json("/x")

    async def test_exit_3_reports_busy(self, flaky, monkeypatch):
        import httpx
        import sys

        monkeypatch.setattr(S, "_start_command",
                            [sys.executable, "-c", "import sys; print('GPU 1 has only 900 MiB free'); sys.exit(3)"])
        with pytest.raises(httpx.ConnectError, match="can't be started right now: GPU 1 has only 900 MiB free"):
            await S._get_json("/x")

    async def test_other_failure_reports_exit_code(self, flaky, monkeypatch):
        import httpx
        import sys

        monkeypatch.setattr(S, "_start_command", [sys.executable, "-c", "import sys; print('boom'); sys.exit(1)"])
        with pytest.raises(httpx.ConnectError, match=r"start command failed \(exit 1\): boom"):
            await S._get_json("/x")

    async def test_missing_command_reported(self, flaky, monkeypatch):
        import httpx

        monkeypatch.setattr(S, "_start_command", ["/nonexistent/sdcpp-start"])
        with pytest.raises(httpx.ConnectError, match="could not run"):
            await S._get_json("/x")

    async def test_generate_image_surfaces_start_failure(self, flaky, monkeypatch, tmp_path):
        import sys

        monkeypatch.setattr(S, "_default_output_dir", tmp_path)
        monkeypatch.setattr(S, "_start_command",
                            [sys.executable, "-c", "import sys; print('GPU busy'); sys.exit(3)"])
        out = _out(await _call("generate_image", {"prompt": "x"}))
        assert "cannot reach sd-server" in out["error"] and "GPU busy" in out["error"]


def test_prompt_format_shown_only_where_needed():
    def describe(recipe):
        return S._describe_preset("m", {"recipe": recipe, "recipe_info": {}}, None)

    assert "bbox" in describe("ideogram4-6")["prompt_format"]
    assert "prompt_format" not in describe("z-image-turbo")


@pytest.mark.parametrize("prompt,expected", [
    ("a cat", "a cat"),
    ('{"high_level_description": "A jazz poster"}', "A jazz poster"),
    ("{not json", "{not json"),
    ('{"other": 1}', '{"other": 1}'),
])
def test_prompt_summary(prompt, expected):
    assert S._prompt_summary(prompt) == expected


def test_can_edit_flags_by_recipe():
    for r in ("flux3-klein", "flux3-klein-base", "qwen-image-21", "qwen-image-21-turbo",
              "krea2-turbo-edit", "qwen-image-edit-2511", "flux1-kontext"):
        assert S._can_edit(r), r
    for r in ("z-image-turbo", "anima", "krea2-turbo", "krea2-raw", "qwen-image",
              "moss-image-base", "sd1-checkpoint", ""):
        assert not S._can_edit(r), r


# ── status line ──────────────────────────────────────────────────────────────

DGL = """# version: 0.0.0

var {
    cfg_scale = 7.0
    height = 1024
    method = "euler"
    model_path = "/models/diffusion_models/z_image_turbo.safetensors"
    prompt = "a sign saying\\n    cfg_scale = 99\\n}"
    scheduler = "discrete"
    seed = 42
    steps = 9
    width = 1024
}

fn main() {
    steps = 3
}
"""


def _prog(stage, elapsed, done=None, npass=0, detail=""):
    return {"status": "generating", "progress": {
        "stage": stage, "detail": detail, "pass": npass, "completed": done, "stage_elapsed_ms": elapsed}}


class TestUsedSettings:
    def test_reads_resolved_values_not_prompt_or_body(self):
        assert S._used_settings(DGL) == {
            "cfg": 7.0, "height": 1024, "sampler": "euler", "scheduler": "discrete", "seed": 42,
            "steps": 9, "width": 1024, "model_path": "/models/diffusion_models/z_image_turbo.safetensors"}

    @pytest.mark.parametrize("info", [None, "", "not dgl", {"steps": 4}])
    def test_unknown_shapes(self, info):
        assert S._used_settings(info) == {}


class TestRunStats:
    def test_step_time_excludes_first_step(self):
        st = S._RunStats()
        for job in (_prog("queued", 900), _prog("conditioning", 1500), _prog("sampling", 4000, 0, 1),
                    _prog("sampling", 5000, 1, 1), _prog("sampling", 5400, 1, 1),
                    _prog("sampling", 7000, 3, 1), _prog("vae_decode", 300)):
            st.observe(job)
        assert st.seconds_per_step() == 1.0
        assert st.stage_seconds() == {"conditioning": 1.5, "sampling": 7.0, "vae_decode": 0.3}

    def test_batch_passes_are_combined(self):
        st = S._RunStats()
        for n in (1, 2):
            st.observe(_prog("sampling", 1000, 1, n))
            st.observe(_prog("sampling", 3000, 5, n))
        assert st.seconds_per_step() == 0.5
        assert st.stage_seconds() == {"sampling": 6.0}

    def test_too_short_or_old_server(self):
        st = S._RunStats()
        st.observe({"status": "generating"})
        st.observe(_prog("sampling", 200, 1, 1))
        assert st.seconds_per_step() is None


@pytest.mark.asyncio
class TestStatusLine:
    async def _run(self, monkeypatch, tmp_path, polls, image):
        jobs = iter(polls + [{"status": "completed", "progress": {"elapsed_ms": 12000},
                              "result": {"output_format": "png", "images": [image]}}])

        async def post(path, body):
            return {"id": "j1"}

        async def get(path):
            return next(jobs) if "/jobs/" in path else {}

        async def nap(_):
            pass

        monkeypatch.setattr(S, "_post_json", post)
        monkeypatch.setattr(S, "_get_json", get)
        monkeypatch.setattr(S.asyncio, "sleep", nap)
        # Called directly: patching asyncio.sleep would also affect an MCP client.
        r = await S.generate_image(prompt="a cat", output_dir=str(tmp_path), inline=False)
        return r.structured_content, r.content[1].text

    async def test_end_to_end(self, monkeypatch, tmp_path):
        png = base64.standard_b64encode(_png_bytes(8, 8)).decode()
        meta, reminder = await self._run(
            monkeypatch, tmp_path, [_prog("sampling", 2000, 1, 1), _prog("sampling", 10000, 9, 1)],
            {"b64_json": png, "generation_info": DGL})
        assert meta["status_line"] == (
            "z_image_turbo · 1024x1024 · 9 steps · CFG 7 (2 passes per step) · "
            "~1.00 s/step · sampling ~10.0s · total 12.0s")
        assert meta["status_line"] in reminder

    async def test_old_server_degrades(self, monkeypatch, tmp_path):
        png = base64.standard_b64encode(_png_bytes(8, 8)).decode()
        meta, _ = await self._run(monkeypatch, tmp_path, [], {"b64_json": png})
        assert meta["status_line"] == "total 12.0s"
        assert meta["used"] == {}
