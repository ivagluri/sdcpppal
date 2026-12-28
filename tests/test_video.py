"""Unit tests for the video tools (no sd-server needed)."""

from __future__ import annotations

import base64
import io
import json
import shutil
import subprocess

import httpx
import pytest
from PIL import Image

import sdcpppal.server as S

HYPER = {
    "diffusion_model": "diffusion_models/minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf",
    "llm": "text_encoders/qwen3vl_4b_int8_convrot.safetensors",
    "embeddings_connectors": "text_encoders/mmh3-4b-ClipProj-v3.1.safetensors",
    "vae": "vae/minimax_h3_video_vae_fp16.safetensors",
    "audio_vae": "vae/minimax_h3_audio_vae_fp32.safetensors",
}
ANIMA = {
    "diffusion_model": "diffusion_models/Anthroblend-anima.safetensors",
    "llm": "text_encoders/qwen3-0.6b-q8.gguf",
    "vae": "vae/qwen_image_vae.safetensors",
}
HYPER_NAME = "minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M"
ANIMA_NAME = "Anthroblend-anima"
SIGMAS = [1.0, 0.98, 0.91, 0.67, 0.39, 0.16, 0.0]
HYPER_RECIPE = {
    "id": "hyperflow-h3-flash-fl2va", "name": "HyperFlow H3 Flash FL2VA",
    "defaults": {"cfg_scale": 1, "custom_sigmas": SIGMAS, "flow_shift": 12, "fps": 24, "height": 768,
                 "sampling_method": "euler", "steps": 6, "video_frames": 124, "width": 1344},
    "video_constraints": {"fixed_fps": 24, "frame_offset": 5, "frame_rounding": "ceil",
                          "frame_step": 17, "min_frames": 5},
}
ANIMA_RECIPE = {"id": "anima", "name": "Anima", "defaults": {"cfg_scale": 4, "steps": 20, "width": 1024, "height": 1024}}
CLIP = b"not really an mp4"


def _image(w, h, exif_orientation=None) -> bytes:
    buf = io.BytesIO()
    exif = Image.Exif()
    if exif_orientation:
        exif[0x0112] = exif_orientation
    Image.new("RGB", (w, h), (200, 40, 40)).save(buf, "JPEG", exif=exif)
    return buf.getvalue()


def _size(b64: str) -> tuple[int, int]:
    return Image.open(io.BytesIO(base64.b64decode(b64))).size


class FakeSd:
    def __init__(self, loaded=("anima", ANIMA), files=None, formats=("webm", "webp", "avi", "mp4")):
        self.loaded = loaded
        self.files = list(ANIMA.values()) + list(HYPER.values()) if files is None else files
        self.new_files: list[str] = []  # on disk, but only seen after a rescan
        self.formats = list(formats)
        self.posts: list[tuple[str, dict]] = []
        self.job: dict = {"status": "completed", "result": {
            "b64_json": base64.b64encode(CLIP).decode(), "output_format": "mp4", "fps": 24, "frame_count": 124}}

    async def get(self, path):
        if path.endswith("/models/status"):
            if not self.loaded:
                return {"state": "empty"}
            return {"state": "configured", "recipe": self.loaded[0], "models": dict(self.loaded[1])}
        if path.endswith("/model-files"):
            return {"files": [{"id": f} for f in self.files]}
        if path.endswith("/recipes"):
            return {"recipes": [ANIMA_RECIPE, HYPER_RECIPE]}
        if path.endswith("/capabilities"):
            return {"output_formats_by_mode": {"vid_gen": self.formats}}
        if "/jobs/" in path:
            if self.posts and any(p.endswith("/img_gen") for p, _ in self.posts):
                png = io.BytesIO()
                Image.new("RGB", (8, 8)).save(png, "PNG")
                return {"status": "completed", "result": {"output_format": "png", "images": [
                    {"index": 0, "b64_json": base64.b64encode(png.getvalue()).decode()}]}}
            return self.job
        raise AssertionError(path)

    async def post(self, path, body):
        self.posts.append((path, body))
        if path.endswith("/models/refresh"):
            self.files, self.new_files = self.files + self.new_files, []
            return {"errors": []}
        if path.endswith("/cancel"):
            return {"status": "generating", "cancel_requested": True}
        if "model" in body:
            self.loaded = (body["model"]["recipe"], body["model"]["models"])
        return {"id": f"job{len(self.posts)}"}

    def body(self, kind="vid_gen"):
        return [b for p, b in self.posts if p.endswith("/" + kind)][-1]


@pytest.fixture
def sd(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(S, "_config_models", {})
    monkeypatch.setattr(S, "_default_model", None)
    monkeypatch.setattr(S, "_default_output_dir", tmp_path / "out")
    monkeypatch.setattr(S, "_inline_default", False)
    monkeypatch.setattr(S, "_video_jobs", {})
    monkeypatch.setattr(S, "_written_dirs", {tmp_path.resolve()})

    def install(**kw):
        fake = FakeSd(**kw)
        monkeypatch.setattr(S, "_get_json", fake.get)
        monkeypatch.setattr(S, "_post_json", fake.post)
        return fake

    return install


async def _call(name, args=None):
    from fastmcp import Client

    async with Client(S.mcp) as c:
        r = await c.call_tool_mcp(name, args or {})
    return r.structuredContent if r.structuredContent is not None else json.loads(r.content[0].text)


class TestFrames:
    @pytest.mark.parametrize("seconds,frames", [(5, 124), (10, 243), (13, 311)])
    def test_h3_grid(self, seconds, frames):
        assert S._video_frames(seconds, HYPER_RECIPE) == (frames, 24)
        assert (frames - 5) % 17 == 0

    def test_longest_request_stays_under_the_tested_limit(self):
        assert S._video_frames(S.DEFAULT_VIDEO_MAX_SECONDS, HYPER_RECIPE)[0] <= 345

    def test_recipe_without_constraints(self):
        assert S._video_frames(5, {"defaults": {"fps": 16}}) == (80, 16)

    @pytest.mark.parametrize("image,video", [
        ((768, 1024), (544, 736)), ((1024, 768), (736, 544)), ((832, 1216), (512, 768)), ((1024, 1024), (640, 640)),
        ((1920, 1080), (864, 480)), ((1080, 1920), (480, 864)), ((1170, 2532), (480, 864)), ((4000, 1000), (864, 480))])
    def test_size_follows_the_image(self, image, video):
        assert S._size_like(*image) == video

    def test_every_shape_fits_the_measured_budget(self):
        for w in range(300, 3000, 90):
            a, b = S._size_like(w, 1000)
            assert a % 32 == b % 32 == 0 and 0.92 * 864 * 480 <= a * b <= 864 * 480


def test_detects_hyperflow_with_either_encoder():
    def detect(files):
        return S._detect_presets([{"id": f} for f in files], {"hyperflow-h3-flash-fl2va": HYPER_RECIPE})

    assert detect(HYPER.values()) == {HYPER_NAME: {"recipe": "hyperflow-h3-flash-fl2va", "models": HYPER}}
    big = "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
    files = [HYPER["diffusion_model"], HYPER["vae"], HYPER["audio_vae"], big]
    assert detect(files)[HYPER_NAME]["models"] == {
        "diffusion_model": HYPER["diffusion_model"], "llm": big, "vae": HYPER["vae"], "audio_vae": HYPER["audio_vae"]}
    # The 4B encoder alone can't drive this model.
    assert detect([f for f in HYPER.values() if "ClipProj" not in f]) == {}


@pytest.mark.asyncio
class TestGenerateVideo:
    async def test_text_to_video(self, sd, tmp_path):
        fake = sd()
        out = await _call("generate_video", {"prompt": "a fox runs", "output_dir": str(tmp_path / "v")})
        b = fake.body()
        assert (b["width"], b["height"], b["video_frames"], b["fps"]) == (864, 480, 124, 24)
        assert b["output_format"] == "mp4" and "init_image" not in b and "end_image" not in b
        assert b["model"] == {"recipe": "hyperflow-h3-flash-fl2va", "models": HYPER}
        assert b["sample_params"]["custom_sigmas"] == SIGMAS and b["sample_params"]["sample_steps"] == 6
        path = tmp_path / "v"
        (saved,) = path.iterdir()
        assert saved.read_bytes() == CLIP and saved.suffix == ".mp4"
        assert out["path"] == str(saved) and out["seconds"] == 5.2
        assert out["display_markdown"] == f"[a fox runs](<{saved}>)"
        assert out["status_line"].startswith("5.2s video · " + HYPER_NAME + " (just loaded)")
        reminder = S._video_result(out, None).content[1].text
        assert reminder.endswith(
            f"{out['display_markdown']}\nBelow the video, add this status line exactly as given:\n{out['status_line']}"
        )

    async def test_schedule_is_sent_when_already_loaded(self, sd):
        fake = sd(loaded=("hyperflow-h3-flash-fl2va", HYPER))
        await _call("generate_video", {"prompt": "x"})
        assert "model" not in fake.body()
        assert fake.body()["sample_params"]["custom_sigmas"] == SIGMAS

    async def test_frames_set_the_shape_and_are_cropped(self, sd, tmp_path):
        fake = sd()
        (tmp_path / "a.jpg").write_bytes(_image(900, 1600))
        (tmp_path / "b.jpg").write_bytes(_image(1600, 900))
        await _call("generate_video", {"prompt": "x", "first_frame": str(tmp_path / "a.jpg"),
                                       "last_frame": str(tmp_path / "b.jpg")})
        b = fake.body()
        assert (b["width"], b["height"]) == _size(b["init_image"]) == _size(b["end_image"]) == (480, 864)

    async def test_phone_photo_rotation_is_applied(self, sd, tmp_path):
        fake = sd()
        (tmp_path / "p.jpg").write_bytes(_image(1600, 900, exif_orientation=6))  # stored sideways
        await _call("generate_video", {"prompt": "x", "first_frame": str(tmp_path / "p.jpg")})
        assert (fake.body()["width"], fake.body()["height"]) == (480, 864)

    async def test_explicit_orientation_wins(self, sd, tmp_path):
        fake = sd()
        (tmp_path / "a.jpg").write_bytes(_image(900, 1600))
        await _call("generate_video", {"prompt": "x", "last_frame": str(tmp_path / "a.jpg"), "orientation": "square"})
        assert _size(fake.body()["end_image"]) == (640, 640)

    @pytest.mark.parametrize("args,msg", [
        ({"prompt": " "}, "empty"), ({"prompt": "x", "seconds": 14}, "between 5 and 13"),
        ({"prompt": "x", "seconds": 2}, "between 5 and 13"), ({"prompt": "x", "orientation": "wide"}, "orientation"),
        ({"prompt": "x", "first_frame": "/etc/hosts"}, "input image"),
        ({"prompt": "x", "model": ANIMA_NAME}, "use generate_image"),
        ({"prompt": "x", "model": "nope"}, HYPER_NAME)])
    async def test_bad_requests_start_nothing(self, sd, args, msg):
        fake = sd()
        assert msg in (await _call("generate_video", args))["error"]
        assert not any(p.endswith("/vid_gen") for p, _ in fake.posts)

    async def test_new_download_is_found_by_rescanning(self, sd):
        fake = sd(files=list(ANIMA.values()))
        fake.new_files = list(HYPER.values())
        assert (await _call("generate_video", {"prompt": "x"}))["status"] == "completed"

    async def test_no_video_model(self, sd):
        sd(files=list(ANIMA.values()))
        assert "no video model" in (await _call("generate_video", {"prompt": "x"}))["error"]

    async def test_falls_back_when_server_cannot_write_mp4(self, sd):
        fake = sd(formats=("webm", "avi"))
        await _call("generate_video", {"prompt": "x"})
        assert fake.body()["output_format"] == "webm"

    async def test_out_of_memory_gets_a_hint(self, sd):
        fake = sd()
        fake.job = {"status": "failed", "error": {"code": "generation_failed",
                                                  "message": "line 100, column 14: diffusion compute failed"}}
        assert "shorter clip" in (await _call("generate_video", {"prompt": "x"}))["hint"]


@pytest.mark.asyncio
class TestVideoJobs:
    async def test_running_then_collected_once(self, sd, tmp_path):
        fake = sd()
        done, fake.job = fake.job, {"status": "generating"}
        out = await _call("generate_video", {"prompt": "a fox", "wait": 0, "output_dir": str(tmp_path / "v")})
        assert out["status"] == "running" and "check_video" in out["next"]
        assert (await _call("check_video", {"job_id": out["job_id"], "wait": 0}))["status"] == "running"
        fake.job = done
        first = await _call("check_video")  # latest job, no id needed
        again = await _call("check_video", {"job_id": out["job_id"]})
        assert first["path"] == again["path"]
        assert len(list((tmp_path / "v").iterdir())) == 1

    async def test_job_from_an_earlier_session(self, sd, tmp_path):
        sd()
        out = await _call("check_video", {"job_id": "old"})
        assert out["path"].startswith(str((tmp_path / "out").resolve())) and out["display_markdown"].startswith("[video]")

    async def test_nothing_started(self, sd):
        sd()
        assert "error" in await _call("check_video")
        assert "error" in await _call("cancel_video")

    async def test_cancel_latest(self, sd):
        fake = sd()
        fake.job = {"status": "generating"}
        job = (await _call("generate_video", {"prompt": "x", "wait": 0}))["job_id"]
        assert (await _call("cancel_video"))["cancel_requested"] is True
        assert fake.posts[-1][0] == f"/sdcpp/v1/jobs/{job}/cancel"


@pytest.mark.asyncio
class TestImageAndVideoModels:
    async def test_list_models_marks_kind(self, sd):
        sd()
        models = {m["name"]: m for m in (await _call("list_models"))["models"]}
        assert models[ANIMA_NAME]["kind"] == "image"
        v = models[HYPER_NAME]
        assert v["kind"] == "video" and v["max_seconds"] == 13 and "edits" not in v and "default_steps" not in v

    async def test_images_switch_back_after_a_video(self, sd):
        fake = sd()
        await _call("generate_video", {"prompt": "x"})
        assert fake.loaded[0].startswith("hyperflow")
        out = await _call("generate_image", {"prompt": "x"})
        assert out["model"] == ANIMA_NAME
        assert fake.body("img_gen")["model"] == {"recipe": "anima", "models": ANIMA}
        assert fake.body("img_gen")["sample_params"]["sample_steps"] == 20

    async def test_video_loaded_elsewhere_and_no_image_model_known(self, sd):
        fake = sd(loaded=("hyperflow-h3-flash-fl2va", HYPER))
        err = (await _call("generate_image", {"prompt": "x"}))["error"]
        assert "video model loaded" in err and ANIMA_NAME in err and HYPER_NAME not in err
        assert fake.posts == []

    async def test_generate_image_refuses_a_video_model(self, sd):
        sd()
        assert "use generate_video" in (await _call("generate_image", {"prompt": "x", "model": "hyperflow"}))["error"]

    async def test_image_recipe_from_the_same_family_is_not_video(self):
        assert S._VIDEO_RECIPE_RE.search("minimax-h3-fl2va") and not S._VIDEO_RECIPE_RE.search("minimax-h3-image")


@pytest.mark.asyncio
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
async def test_contact_sheet(tmp_path):
    clip = tmp_path / "c.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=864x480:r=24:d=5.2", str(clip)], check=True)
    data, mime = await S._contact_sheet(clip, 124)
    assert mime == "image/jpeg"
    w, h = _size(data)
    assert w == 1024 and 370 <= h <= 390  # 3x2 frames of 864x480
    assert await S._contact_sheet(tmp_path / "missing.mp4", 124) is None
