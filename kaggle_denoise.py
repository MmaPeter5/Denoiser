"""
Kaggle video denoiser (single-cell script)
==========================================
Remove heavy traffic / passing-car noise from an uploaded video with
DeepFilterNet while keeping the original video stream untouched.

How to use on Kaggle
--------------------
1. Settings -> Internet -> On.
2. Upload the video with "+ Add Input" (any folder below /kaggle/input).
3. Run this cell.  The result is written to:
       /kaggle/working/clean_video.mp4

Implementation notes
--------------------
* Audio is extracted with ffmpeg to 48 kHz mono PCM WAV, which is the native
  DeepFilterNet sample rate.
* The DeepFilterNet Python package is used when a prebuilt DeepFilterLib wheel
  exists for the running Python version.  Kaggle images based on Python >= 3.12
  have no such wheel, so the script transparently downloads the official
  self-contained DeepFilterNet binary (same DeepFilterNet3 model) instead.
* torch/torchaudio are never replaced when they are already importable.  This
  keeps Kaggle's CUDA-matched stack intact (zero dependency conflicts).
* The cleaned audio is merged back with "-c:v copy", so video is not re-encoded
  and the merge finishes in seconds.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import types
import urllib.request
from pathlib import Path
from typing import Optional, Tuple

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
INPUT_ROOT = Path(os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"))
WORKING_DIR = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working"))
OUTPUT_VIDEO = WORKING_DIR / "clean_video.mp4"

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
SAMPLE_RATE = 48_000
DF_VERSION = "0.5.6"
DF_MODEL = "DeepFilterNet3"

# Official prebuilt binaries (musl builds are static and run on glibc too).
BINARY_URLS = {
    "x86_64": (
        "https://github.com/Rikorose/DeepFilterNet/releases/download/"
        f"v{DF_VERSION}/deep-filter-{DF_VERSION}-x86_64-unknown-linux-musl"
    ),
    "amd64": (
        "https://github.com/Rikorose/DeepFilterNet/releases/download/"
        f"v{DF_VERSION}/deep-filter-{DF_VERSION}-x86_64-unknown-linux-musl"
    ),
    "aarch64": (
        "https://github.com/Rikorose/DeepFilterNet/releases/download/"
        f"v{DF_VERSION}/deep-filter-{DF_VERSION}-aarch64-unknown-linux-gnu"
    ),
    "arm64": (
        "https://github.com/Rikorose/DeepFilterNet/releases/download/"
        f"v{DF_VERSION}/deep-filter-{DF_VERSION}-aarch64-unknown-linux-gnu"
    ),
}

TOTAL_STEPS = 6
_step = 0


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def log(message: str, level: str = "INFO") -> None:
    print(f"[{level}] {message}", flush=True)


def step(message: str) -> None:
    global _step
    _step += 1
    print(f"\n[{_step}/{TOTAL_STEPS}] {message}", flush=True)


def _run(cmd, *, capture: bool = True, timeout: Optional[int] = None) -> subprocess.CompletedProcess:
    """Run a command and raise a readable error on failure."""
    result = subprocess.run(
        [str(part) for part in cmd],
        check=False,
        capture_output=capture,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        stderr = (result.stderr or "").strip()
        stdout = (result.stdout or "").strip()
        detail = stderr or stdout or "no output"
        raise RuntimeError(
            f"Command failed (exit {result.returncode}): {' '.join(str(p) for p in cmd)}\n"
            f"{detail[-4000:]}"
        )
    return result


def _pip_install(*packages: str, no_deps: bool = False, only_binary: bool = False) -> None:
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--quiet",
        "--disable-pip-version-check",
        "--no-input",
    ]
    if no_deps:
        cmd.append("--no-deps")
    if only_binary:
        cmd.append("--only-binary=:all:")
    cmd.extend(packages)
    log(f"Installing: {' '.join(packages)}")
    _run(cmd)


# ---------------------------------------------------------------------------
# Input discovery and media probing
# ---------------------------------------------------------------------------
def find_video(root: Path = INPUT_ROOT) -> Path:
    if not root.is_dir():
        raise FileNotFoundError(
            f"Input directory '{root}' does not exist.\n"
            "On Kaggle, upload the video with '+ Add Input' and enable Internet."
        )

    videos = [
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in VIDEO_EXTENSIONS
        and not any(part.startswith(".") for part in path.parts)
    ]
    if not videos:
        supported = ", ".join(sorted(VIDEO_EXTENSIONS))
        raise FileNotFoundError(
            f"No video file found under '{root}'.\n"
            f"Supported extensions: {supported}.\n"
            "Upload one with '+ Add Input' (Datasets -> your dataset -> Add Input)."
        )

    videos.sort(key=lambda p: p.stat().st_size, reverse=True)
    if len(videos) > 1:
        log(f"Found {len(videos)} videos; using the largest one.", "WARN")
        for candidate in videos[:5]:
            log(f"  candidate: {candidate} ({candidate.stat().st_size / 1e6:.1f} MB)")
    chosen = videos[0]
    log(f"Input video: {chosen} ({chosen.stat().st_size / 1e6:.1f} MB)")
    return chosen


def probe_media(path: Path) -> Tuple[list, float]:
    result = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            path,
        ]
    )
    data = json.loads(result.stdout or "{}")
    streams = data.get("streams", [])
    try:
        duration = float(data.get("format", {}).get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    return streams, duration


def _check_tools() -> None:
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        raise RuntimeError(
            f"Missing required tool(s): {', '.join(missing)}.\n"
            "On Kaggle ffmpeg is preinstalled. Otherwise run:\n"
            "  !apt-get update && apt-get install -y ffmpeg"
        )
    log("ffmpeg and ffprobe are available.")


# ---------------------------------------------------------------------------
# ffmpeg steps
# ---------------------------------------------------------------------------
def run_ffmpeg(args: list, duration: float = 0.0, label: str = "ffmpeg") -> None:
    """Run ffmpeg with a compact percentage progress line."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        *[str(a) for a in args],
        "-progress",
        "pipe:1",
        "-nostats",
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    last_pct = -5.0
    try:
        for line in proc.stdout or []:
            line = line.strip()
            if not duration or not line.startswith(("out_time_us=", "out_time_ms=")):
                continue
            try:
                value = int(line.split("=", 1)[1])
            except (IndexError, ValueError):
                continue
            seconds = value / 1_000_000.0  # ffmpeg reports out_time_ms in microseconds
            pct = min(100.0, max(0.0, seconds / duration * 100.0))
            if pct >= last_pct + 5.0 or pct >= 100.0:
                print(f"\r  {label}: {pct:5.1f}%", end="", flush=True)
                last_pct = pct
    except BaseException:
        proc.kill()
        raise
    finally:
        stderr = proc.stderr.read() if proc.stderr else ""
        returncode = proc.wait()
        if last_pct >= 0:
            print()
    if returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed (exit {returncode}).\n{(stderr or '').strip()[-4000:]}"
        )


def extract_audio(video: Path, wav_out: Path, duration: float) -> None:
    run_ffmpeg(
        [
            "-i",
            video,
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-af",
            "aresample=async=1:first_pts=0",
            "-c:a",
            "pcm_s16le",
            wav_out,
        ],
        duration=duration,
        label="Extracting audio",
    )
    if not wav_out.is_file() or wav_out.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg did not produce the expected WAV file: {wav_out}")


def merge_audio(video: Path, clean_wav: Path, out_video: Path, duration: float) -> None:
    common = [
        "-i",
        video,
        "-i",
        clean_wav,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-af",
        "apad",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-ar",
        str(SAMPLE_RATE),
        "-ac",
        "1",
        "-shortest",
        "-movflags",
        "+faststart",
    ]
    try:
        run_ffmpeg(
            [*common, "-c:v", "copy", out_video],
            duration=duration,
            label="Merging (stream copy)",
        )
    except RuntimeError as exc:
        log(f"Stream copy failed: {exc}", "WARN")
        log("Retrying with H.264 re-encode (CRF 18) so the output stays playable.", "WARN")
        out_video.unlink(missing_ok=True)
        run_ffmpeg(
            [*common, "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", out_video],
            duration=duration,
            label="Merging (re-encode)",
        )


# ---------------------------------------------------------------------------
# DeepFilterNet: Python backend
# ---------------------------------------------------------------------------
def _ensure_numpy() -> None:
    try:
        import numpy  # noqa: F401
    except Exception:
        _pip_install("numpy")


def _ensure_torch():
    """Import Kaggle's torch stack; only install it when it is really absent."""
    try:
        import torch
        import torchaudio
    except Exception as exc:
        log(f"torch/torchaudio are not importable ({exc}); installing a matched pair.", "WARN")
        _pip_install("torch", "torchaudio")
        import torch
        import torchaudio

    log(f"torch {torch.__version__} | torchaudio {torchaudio.__version__}")
    log(f"CUDA available: {torch.cuda.is_available()}")
    return torch, torchaudio


def _ensure_soundfile() -> None:
    try:
        import soundfile  # noqa: F401
    except Exception:
        _pip_install("soundfile")


def _install_df_io_shim(torch) -> None:
    """
    Replace df.io with a small soundfile-based implementation.

    df 0.5.6 imports ``torchaudio.backend.common.AudioMetaData`` and uses
    ``torchaudio.info/load/save``.  Those APIs were removed/changed in newer
    torchaudio releases.  We only need WAV I/O, so a tiny shim keeps the
    DeepFilterNet model code usable without touching Kaggle's torch stack.
    """
    existing = sys.modules.get("df.io")
    if existing is not None and all(
        hasattr(existing, name) for name in ("load_audio", "save_audio", "resample")
    ):
        return

    import numpy as np
    import soundfile as sf

    module = types.ModuleType("df.io")

    def load_audio(file, sr=None, verbose=True, **kwargs):
        data, original_sr = sf.read(str(file), always_2d=True, dtype="float32")
        if sr is not None and original_sr != sr:
            try:
                import torchaudio.functional as audio_functional

                tensor = torch.from_numpy(np.ascontiguousarray(data.T))
                tensor = audio_functional.resample(tensor, original_sr, sr)
                return tensor.contiguous(), None
            except Exception as exc:
                raise RuntimeError(
                    f"Could not resample {file} from {original_sr} Hz to {sr} Hz: {exc}"
                ) from exc
        tensor = torch.from_numpy(np.ascontiguousarray(data.T))
        return tensor.contiguous(), None

    def save_audio(file, audio, sr, output_dir=None, suffix=None, log=False, dtype=None):
        output = Path(file)
        if suffix:
            output = output.with_name(f"{output.stem}_{suffix}{output.suffix}")
        if output_dir:
            output = Path(output_dir) / output.name
        array = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
        if array.ndim == 2:
            array = array.T
        sf.write(str(output), array, sr)

    def resample(audio, orig_sr, new_sr, method="sinc_fast"):
        import torchaudio.functional as audio_functional

        return audio_functional.resample(audio, orig_sr, new_sr)

    module.load_audio = load_audio
    module.save_audio = save_audio
    module.resample = resample
    sys.modules["df.io"] = module


def _purge_df_modules() -> None:
    for name in list(sys.modules):
        if name == "df" or name.startswith("df."):
            del sys.modules[name]


def _load_python_backend():
    """Return (init_df, enhance) or None when the Python package is unusable."""
    if sys.version_info >= (3, 12):
        log(
            f"Python {platform.python_version()} has no prebuilt DeepFilterLib "
            f"wheel for deepfilternet {DF_VERSION}.",
            "WARN",
        )
        log("Using the official standalone DeepFilterNet binary instead.", "WARN")
        return None

    _ensure_numpy()
    _ensure_soundfile()
    torch, _ = _ensure_torch()

    try:
        _install_df_io_shim(torch)
        from df.enhance import enhance, init_df

        log(f"DeepFilterNet Python package is ready (deepfilternet {DF_VERSION}).")
        return init_df, enhance
    except Exception as first_error:
        log(f"DeepFilterNet Python import failed: {first_error}", "WARN")
        log("Trying a dependency-safe install (torch/numpy are never replaced).", "WARN")
        try:
            _pip_install(
                f"deepfilternet=={DF_VERSION}",
                f"deepfilterlib=={DF_VERSION}",
                no_deps=True,
                only_binary=True,
            )
            _pip_install("appdirs", "loguru", "requests", "soundfile")
            _purge_df_modules()
            _install_df_io_shim(torch)
            from df.enhance import enhance, init_df

            log("DeepFilterNet Python package installed successfully.")
            return init_df, enhance
        except Exception as second_error:
            log(f"Python backend is unavailable: {second_error}", "WARN")
            return None


def _denoise_with_python(wav_in: Path, wav_out: Path, backend) -> None:
    init_df, enhance = backend
    import soundfile as sf
    from df import logger as df_logger
    from df.io import load_audio

    # Avoid a noisy "fatal: not a git repository" line from df's logger.
    df_logger.get_commit_hash = lambda: None
    df_logger.get_branch_name = lambda: None

    log(f"Loading {DF_MODEL} (weights are cached after the first run)...")
    model, df_state, _ = init_df(
        log_file=None,
        log_level="INFO",
        default_model=DF_MODEL,
    )

    audio, _ = load_audio(str(wav_in), sr=SAMPLE_RATE)
    if audio.ndim == 1:
        audio = audio.unsqueeze(0)
    if audio.shape[0] > 1:
        audio = audio.mean(dim=0, keepdim=True)

    log(f"Enhancing {audio.shape[-1] / SAMPLE_RATE:.1f}s of audio...")
    enhanced = enhance(model, df_state, audio)
    array = enhanced.squeeze(0).detach().cpu().numpy()
    sf.write(str(wav_out), array, SAMPLE_RATE, subtype="PCM_16")
    if not wav_out.is_file() or wav_out.stat().st_size <= 44:
        raise RuntimeError(f"DeepFilterNet did not produce a valid WAV file: {wav_out}")


# ---------------------------------------------------------------------------
# DeepFilterNet: standalone binary backend
# ---------------------------------------------------------------------------
def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "kaggle-denoiser/1.0"})
    log(f"Downloading: {url}")
    with urllib.request.urlopen(request, timeout=180) as response, open(partial, "wb") as handle:
        total = int(response.headers.get("Content-Length") or 0)
        downloaded = 0
        last_pct = -5.0
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)
            downloaded += len(chunk)
            if total:
                pct = downloaded / total * 100.0
                if pct >= last_pct + 5.0 or pct >= 100.0:
                    print(
                        f"\r  Downloading: {pct:5.1f}% "
                        f"({downloaded / 1e6:.1f}/{total / 1e6:.1f} MB)",
                        end="",
                        flush=True,
                    )
                    last_pct = pct
    print()
    if downloaded < 1_000_000:
        partial.unlink(missing_ok=True)
        raise RuntimeError("DeepFilterNet binary download failed (file is too small).")
    os.replace(partial, destination)


def _ensure_binary() -> Path:
    architecture = platform.machine().lower()
    url = BINARY_URLS.get(architecture)
    if url is None:
        raise RuntimeError(
            f"Unsupported CPU architecture '{architecture}' for the DeepFilterNet binary. "
            "Supported: x86_64, aarch64."
        )

    cache_dir = Path(os.environ.get("DF_BINARY_DIR", Path.home() / ".cache" / "deepfilternet"))
    executable = cache_dir / "deep-filter"
    if not (executable.is_file() and os.access(executable, os.X_OK)):
        _download(url, executable)
        executable.chmod(0o755)

    with open(executable, "rb") as handle:
        if handle.read(4) != b"\x7fELF":
            executable.unlink(missing_ok=True)
            raise RuntimeError("Downloaded DeepFilterNet binary is not a valid Linux executable.")

    try:
        version = _run([executable, "--version"]).stdout.strip()
    except RuntimeError:
        log("Cached DeepFilterNet binary is unusable; downloading it again.", "WARN")
        executable.unlink(missing_ok=True)
        _download(url, executable)
        executable.chmod(0o755)
        version = _run([executable, "--version"]).stdout.strip()
    log(f"Standalone backend ready: {version or 'deep-filter'}")
    return executable


def _denoise_with_binary(wav_in: Path, wav_out: Path) -> None:
    executable = _ensure_binary()
    output_dir = wav_in.parent / "deepfilter_out"
    shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True)

    # -D compensates the STFT/model delay so the cleaned audio stays in sync.
    _run([executable, "-D", "-v", "-o", output_dir, wav_in], capture=False)

    produced = output_dir / wav_in.name
    if not produced.is_file() or produced.stat().st_size == 0:
        raise RuntimeError(f"DeepFilterNet did not create the expected file: {produced}")
    shutil.move(str(produced), str(wav_out))


def denoise_audio(wav_in: Path, wav_out: Path) -> str:
    backend = _load_python_backend()
    if backend is not None:
        try:
            _denoise_with_python(wav_in, wav_out, backend)
            return "python"
        except Exception as exc:
            log(f"Python backend failed: {exc}", "WARN")
            log("Falling back to the standalone DeepFilterNet binary.", "WARN")
            wav_out.unlink(missing_ok=True)

    _denoise_with_binary(wav_in, wav_out)
    return "binary"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    global _step
    _step = 0
    started = time.time()
    WORKING_DIR.mkdir(parents=True, exist_ok=True)

    step("Locating the uploaded video ...")
    video = find_video()

    step("Checking ffmpeg and the video streams ...")
    _check_tools()
    streams, duration = probe_media(video)
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if not video_streams:
        raise RuntimeError(f"'{video}' has no video stream.")
    if not audio_streams:
        raise RuntimeError(
            f"'{video}' has no audio track, so there is nothing to denoise.\n"
            "Upload a video that contains audio."
        )
    log(f"Video codec: {video_streams[0].get('codec_name', 'unknown')} | duration: {duration:.1f}s")

    work_dir = Path(tempfile.mkdtemp(prefix="kaggle_denoise_"))
    raw_wav = work_dir / "audio_48k.wav"
    clean_wav = work_dir / "audio_clean_48k.wav"
    try:
        step("Extracting 48 kHz mono audio ...")
        extract_audio(video, raw_wav, duration)
        log(f"Extracted WAV: {raw_wav} ({raw_wav.stat().st_size / 1e6:.1f} MB)")

        step("Removing background traffic/car noise with DeepFilterNet ...")
        backend_used = denoise_audio(raw_wav, clean_wav)
        log(f"Denoising finished with the {backend_used} backend.")

        step("Merging cleaned audio with the original video (-c:v copy) ...")
        merge_audio(video, clean_wav, OUTPUT_VIDEO, duration)

        step("Verifying the output ...")
        if not OUTPUT_VIDEO.is_file() or OUTPUT_VIDEO.stat().st_size == 0:
            raise RuntimeError(f"Output video was not created: {OUTPUT_VIDEO}")
        out_streams, out_duration = probe_media(OUTPUT_VIDEO)
        if not any(s.get("codec_type") == "video" for s in out_streams):
            raise RuntimeError("Output file has no video stream.")
        if not any(s.get("codec_type") == "audio" for s in out_streams):
            raise RuntimeError("Output file has no audio stream.")

        elapsed = time.time() - started
        print()
        log("SUCCESS")
        log(f"Output: {OUTPUT_VIDEO}")
        log(f"Size: {OUTPUT_VIDEO.stat().st_size / 1e6:.1f} MB | duration: {out_duration:.1f}s")
        log(f"Total time: {elapsed:.1f}s")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print()
        log(f"FAILED: {error}", "ERROR")
        traceback.print_exc()
        raise
