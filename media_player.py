"""Clock-synchronized real-time video/webcam playback and Windows MCI audio sync."""

from __future__ import annotations

import ctypes
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import cv2
import numpy as np

from engine import OPEN_SWAPFACE_ROOT, RealtimeSwapEngine, SwapSettings

logger = logging.getLogger(__name__)

SourceKind = Literal["none", "video", "webcam"]


def _subprocess_kwargs() -> dict[str, Any]:
    if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


def find_ffmpeg_bin(name: str) -> str | None:
    portable = OPEN_SWAPFACE_ROOT / "scripts" / "ffmpeg" / "bin" / f"{name}.exe"
    if portable.is_file():
        return str(portable)
    return shutil.which(name)


@dataclass(slots=True)
class VideoMetadata:
    """Probed media properties for a video file or webcam stream."""

    path: str
    kind: SourceKind
    width: int
    height: int
    fps: float
    total_frames: int
    duration_s: float
    has_audio: bool


@dataclass(slots=True)
class FramePacket:
    """Latest processed frame ready for GUI canvas painting."""

    seq: int
    media_time_s: float
    frame_bgr: np.ndarray
    raw_bgr: np.ndarray
    faces_swapped: int
    infer_ms: float
    playback_fps: float
    dropped_frames: int
    provider: str
    swapped_active: bool


def probe_video_metadata(video_path: str | Path) -> VideoMetadata:
    """Inspect video geometry, FPS, frame count, duration, and audio presence."""
    path_str = str(Path(video_path).resolve())
    ffprobe = find_ffmpeg_bin("ffprobe")
    width = 0
    height = 0
    fps = 0.0
    total_frames = 0
    duration_s = 0.0
    has_audio = False

    if ffprobe:
        try:
            proc = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "quiet",
                    "-print_format",
                    "json",
                    "-show_streams",
                    "-show_format",
                    path_str,
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
                **_subprocess_kwargs(),
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout)
                fmt = data.get("format") or {}
                if fmt.get("duration"):
                    try:
                        duration_s = max(0.0, float(fmt["duration"]))
                    except (TypeError, ValueError):
                        pass
                for stream in data.get("streams") or []:
                    ctype = stream.get("codec_type")
                    if ctype == "audio":
                        has_audio = True
                    elif ctype == "video" and width == 0:
                        width = int(stream.get("width") or 0)
                        height = int(stream.get("height") or 0)
                        for rate_key in ("avg_frame_rate", "r_frame_rate"):
                            rate = stream.get(rate_key)
                            if rate and "/" in str(rate):
                                n_s, d_s = str(rate).split("/", 1)
                                try:
                                    n_v, d_v = float(n_s), float(d_s)
                                    if d_v > 0 and 1.0 <= (n_v / d_v) <= 240.0:
                                        fps = n_v / d_v
                                        break
                                except ValueError:
                                    pass
                        nb = stream.get("nb_frames")
                        if nb and str(nb).isdigit():
                            total_frames = int(nb)
                        if duration_s <= 0.0 and stream.get("duration"):
                            try:
                                duration_s = max(0.0, float(stream["duration"]))
                            except (TypeError, ValueError):
                                pass
        except Exception as exc:
            logger.debug("ffprobe failed for %s: %s", path_str, exc)

    cap = cv2.VideoCapture(path_str)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video file: {path_str}")
    try:
        if width <= 0:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        if height <= 0:
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if fps <= 0.0:
            cv_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            fps = cv_fps if 1.0 <= cv_fps <= 240.0 else 30.0
        if total_frames <= 0:
            total_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        if duration_s <= 0.0 and total_frames > 0:
            duration_s = float(total_frames) / float(fps)
        if total_frames <= 0 and duration_s > 0.0:
            total_frames = max(1, int(round(duration_s * fps)))
    finally:
        cap.release()

    if width <= 0 or height <= 0:
        raise RuntimeError(f"Video stream has invalid dimensions ({width}x{height}).")

    return VideoMetadata(
        path=path_str,
        kind="video",
        width=width,
        height=height,
        fps=fps,
        total_frames=total_frames,
        duration_s=duration_s,
        has_audio=has_audio,
    )


class MciAudioPlayer:
    """Thread-affined Windows winmm.dll MCI audio player; call only from the GUI main thread."""

    def __init__(self) -> None:
        self._is_win = os.name == "nt"
        self._mci = ctypes.windll.winmm.mciSendStringW if self._is_win else None
        self._alias: str | None = None
        self._wav_path: Path | None = None
        self._playing = False
        self._paused = False
        self._volume = 100
        self._muted = False
        self._speed = 1.0

    def _cmd(self, command: str) -> tuple[int, str]:
        if not self._is_win or self._mci is None:
            return -1, ""
        buf = ctypes.create_unicode_buffer(512)
        err = int(self._mci(command, buf, 511, 0))
        return err, buf.value

    @property
    def loaded(self) -> bool:
        return self._alias is not None

    def load_wav(self, wav_path: Path) -> bool:
        self.close()
        if not self._is_win or not wav_path.is_file():
            return False
        alias = f"rfs_aud_{uuid.uuid4().hex[:8]}"
        err, _ = self._cmd(f'open "{wav_path}" type mpegvideo alias {alias}')
        if err != 0:
            return False
        self._alias = alias
        self._wav_path = wav_path
        self._playing = False
        self._paused = False
        self._cmd(f"set {alias} time format milliseconds")
        self._apply_volume()
        self._apply_speed()
        return True

    def _apply_volume(self) -> None:
        if not self._alias:
            return
        eff = 0 if self._muted else max(0, min(100, int(self._volume))) * 10
        self._cmd(f"setaudio {self._alias} volume to {eff}")

    def _apply_speed(self) -> None:
        if not self._alias:
            return
        spd = max(500, min(2000, int(round(self._speed * 1000.0))))
        self._cmd(f"set {self._alias} speed {spd}")

    def set_volume(self, volume_0_100: int, muted: bool) -> None:
        self._volume = max(0, min(100, int(volume_0_100)))
        self._muted = bool(muted)
        self._apply_volume()

    def set_speed(self, speed: float) -> None:
        self._speed = float(max(0.5, min(2.0, speed)))
        self._apply_speed()

    def play_from(self, pos_ms: float) -> None:
        if not self._alias:
            return
        ms = max(0, int(round(pos_ms)))
        self._apply_speed()
        self._apply_volume()
        err, _ = self._cmd(f"play {self._alias} from {ms}")
        self._playing = err == 0
        self._paused = False

    def pause(self) -> None:
        if not self._alias or not self._playing:
            return
        self._cmd(f"pause {self._alias}")
        self._paused = True

    def resume(self) -> None:
        if not self._alias:
            return
        if self._paused:
            self._cmd(f"resume {self._alias}")
            self._paused = False
        elif not self._playing:
            self.play_from(0.0)

    def stop(self) -> None:
        if not self._alias:
            return
        self._cmd(f"stop {self._alias}")
        self._playing = False
        self._paused = False

    def position_ms(self) -> float | None:
        if not self._alias:
            return None
        err, val = self._cmd(f"status {self._alias} position")
        if err == 0 and val:
            try:
                return float(val)
            except ValueError:
                return None
        return None

    def close(self) -> None:
        if self._alias:
            try:
                self._cmd(f"stop {self._alias}")
                self._cmd(f"close {self._alias}")
            except Exception:
                pass
            self._alias = None
        if self._wav_path is not None:
            try:
                self._wav_path.unlink(missing_ok=True)
            except Exception:
                pass
            self._wav_path = None
        self._playing = False
        self._paused = False


def extract_audio_to_temp_wav(
    video_path: str,
    temp_dir: Path,
    cancel_check: Callable[[], bool] | None = None,
) -> Path | None:
    """Extract stereo 44.1kHz PCM WAV quickly via FFmpeg for low-overhead MCI playback."""
    ffmpeg = find_ffmpeg_bin("ffmpeg")
    if not ffmpeg:
        return None
    out_wav = temp_dir / f"aud_{uuid.uuid4().hex[:8]}.wav"
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        video_path,
        "-vn",
        "-ac",
        "2",
        "-ar",
        "44100",
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]
    proc = subprocess.Popen(cmd, **_subprocess_kwargs())
    while proc.poll() is None:
        if cancel_check is not None and cancel_check():
            try:
                proc.terminate()
            except Exception:
                pass
            out_wav.unlink(missing_ok=True)
            return None
        time.sleep(0.05)

    if proc.returncode == 0 and out_wav.is_file() and out_wav.stat().st_size > 44:
        return out_wav
    out_wav.unlink(missing_ok=True)
    return None


class RealtimePlayerController:
    """Manages real-time decoded video/webcam frames + GPU swap in a dedicated background thread."""

    def __init__(self, engine: RealtimeSwapEngine) -> None:
        self.engine = engine

        self._lock = threading.RLock()
        self._wake = threading.Condition(self._lock)
        self._stop_flag = False
        self._worker_thread: threading.Thread | None = None

        self._settings = SwapSettings()
        self._meta: VideoMetadata | None = None
        self._cap: cv2.VideoCapture | None = None
        self._source_kind: SourceKind = "none"
        self._playing = False
        self._loop = True
        self._live_sync = True
        self._speed = 1.0
        self._ended = False

        # Playback clock state (wall-anchored)
        self._anchor_media_s = 0.0
        self._anchor_wall_s = time.perf_counter()
        self._current_media_s = 0.0
        self._frame_idx = 0
        self._loop_seq = 0

        # Pending commands for worker
        self._pending_seek_s: float | None = None
        self._pending_reprocess = False
        self._source_gen = 0

        # Latest output frame mailbox
        self._latest_packet: FramePacket | None = None
        self._packet_seq = 0
        self._last_raw_bgr: np.ndarray | None = None
        self._dropped_frames = 0
        self._fps_ema = 0.0
        self._last_emit_wall = 0.0

        # Error callback message
        self._last_error: str | None = None

    def start(self) -> None:
        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._stop_flag = False
            self._worker_thread = threading.Thread(
                target=self._run_loop, name="realtime-player-worker", daemon=True
            )
            self._worker_thread.start()

    def shutdown(self) -> None:
        with self._lock:
            self._stop_flag = True
            self._playing = False
            self._close_capture_locked()
            self._wake.notify_all()
        t = self._worker_thread
        if t is not None:
            t.join(timeout=2.5)
        self.engine.close()

    def _close_capture_locked(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def _now_clock_locked(self) -> float:
        if not self._playing:
            return self._anchor_media_s
        return max(
            0.0,
            self._anchor_media_s + (time.perf_counter() - self._anchor_wall_s) * self._speed,
        )

    def _reset_clock_locked(self, media_s: float) -> None:
        self._anchor_media_s = max(0.0, float(media_s))
        self._anchor_wall_s = time.perf_counter()
        self._current_media_s = self._anchor_media_s

    def open_video(self, video_path: str | Path, *, autoplay: bool = True) -> VideoMetadata:
        meta = probe_video_metadata(video_path)
        cap = cv2.VideoCapture(meta.path)
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV failed to open video: {meta.path}")

        with self._lock:
            self._source_gen += 1
            self._close_capture_locked()
            self._cap = cap
            self._meta = meta
            self._source_kind = "video"
            self._playing = bool(autoplay)
            self._ended = False
            self._dropped_frames = 0
            self._fps_ema = 0.0
            self._last_emit_wall = 0.0
            self._frame_idx = 0
            self._loop_seq = 0
            self._last_raw_bgr = None
            self._last_error = None
            self._pending_seek_s = 0.0 if not autoplay else None
            self._reset_clock_locked(0.0)
            self.engine.reset_temporal()
            self._wake.notify_all()
        return meta

    def open_webcam(self, camera_index: int = 0, width: int = 1280, height: int = 720, fps: int = 30) -> VideoMetadata:
        backend = getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY)
        cap = cv2.VideoCapture(camera_index, backend)
        if not cap.isOpened():
            cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open camera index {camera_index}.")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
        cap.set(cv2.CAP_PROP_FPS, float(fps))
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or width)
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or height)
        actual_fps = float(cap.get(cv2.CAP_PROP_FPS) or fps)
        if actual_fps < 5.0 or actual_fps > 120.0:
            actual_fps = float(fps)

        meta = VideoMetadata(
            path=f"Camera {camera_index}",
            kind="webcam",
            width=actual_w,
            height=actual_h,
            fps=actual_fps,
            total_frames=0,
            duration_s=0.0,
            has_audio=False,
        )
        with self._lock:
            self._source_gen += 1
            self._close_capture_locked()
            self._cap = cap
            self._meta = meta
            self._source_kind = "webcam"
            self._playing = True
            self._ended = False
            self._dropped_frames = 0
            self._fps_ema = 0.0
            self._last_emit_wall = 0.0
            self._frame_idx = 0
            self._loop_seq = 0
            self._last_raw_bgr = None
            self._last_error = None
            self._pending_seek_s = None
            self._reset_clock_locked(0.0)
            self.engine.reset_temporal()
            self._wake.notify_all()
        return meta

    def close_source(self) -> None:
        with self._lock:
            self._source_gen += 1
            self._playing = False
            self._source_kind = "none"
            self._meta = None
            self._close_capture_locked()
            self._last_raw_bgr = None
            self._latest_packet = None
            self._wake.notify_all()

    def set_playing(self, playing: bool) -> None:
        with self._lock:
            if self._source_kind == "none" or self._cap is None:
                return
            if playing and self._ended and self._source_kind == "video":
                self._pending_seek_s = 0.0
                self._reset_clock_locked(0.0)
                self._ended = False
            elif playing and not self._playing:
                self._reset_clock_locked(self._current_media_s)
            elif not playing and self._playing:
                self._anchor_media_s = self._now_clock_locked()
                self._current_media_s = self._anchor_media_s
            self._playing = bool(playing)
            self._wake.notify_all()

    def seek(self, time_s: float) -> float:
        with self._lock:
            if self._source_kind != "video" or self._meta is None:
                return 0.0
            clamped = max(0.0, min(float(time_s), max(0.0, self._meta.duration_s - 0.02)))
            self._pending_seek_s = clamped
            self._ended = False
            self._reset_clock_locked(clamped)
            self.engine.reset_temporal()
            self._wake.notify_all()
            return clamped

    def set_speed(self, speed: float) -> None:
        with self._lock:
            now_s = self._now_clock_locked()
            self._speed = float(max(0.25, min(2.0, speed)))
            self._reset_clock_locked(now_s)
            self._wake.notify_all()

    def set_loop(self, loop: bool) -> None:
        with self._lock:
            self._loop = bool(loop)

    def set_live_sync(self, live_sync: bool) -> None:
        with self._lock:
            self._live_sync = bool(live_sync)

    def update_settings(self, settings: SwapSettings) -> None:
        with self._lock:
            self._settings = SwapSettings(
                enabled=settings.enabled,
                quality_mode=settings.quality_mode,
                swap_strength=settings.swap_strength,
                color_match=settings.color_match,
                target_mode=settings.target_mode,
                detect_every_n=settings.detect_every_n,
                tracking_smoothing=settings.tracking_smoothing,
                face_thresh=settings.face_thresh,
                restore_enabled=settings.restore_enabled,
                restore_strength=settings.restore_strength,
                mirror=settings.mirror,
            )
            if not self._playing and self._last_raw_bgr is not None:
                self._pending_reprocess = True
            self._wake.notify_all()

    def request_reprocess(self) -> None:
        with self._lock:
            if self._last_raw_bgr is not None:
                self._pending_reprocess = True
                self._wake.notify_all()

    def get_state_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "source_kind": self._source_kind,
                "playing": self._playing,
                "ended": self._ended,
                "media_time_s": self._now_clock_locked() if self._source_kind == "video" else 0.0,
                "duration_s": self._meta.duration_s if self._meta else 0.0,
                "source_gen": self._source_gen,
                "loop_seq": self._loop_seq,
                "error": self._last_error,
            }

    def poll_latest_packet(self, last_seq: int) -> FramePacket | None:
        with self._lock:
            if self._latest_packet is not None and self._latest_packet.seq > last_seq:
                return self._latest_packet
            return None

    def current_full_res_bgr(self) -> np.ndarray | None:
        with self._lock:
            return self._latest_packet.frame_bgr.copy() if self._latest_packet is not None else None

    def _emit_frame(
        self,
        *,
        raw_bgr: np.ndarray,
        out_bgr: np.ndarray,
        media_time_s: float,
        faces_swapped: int,
        infer_ms: float,
        provider: str,
        swapped_active: bool,
    ) -> None:
        now = time.perf_counter()
        if self._last_emit_wall > 0.0:
            dt = max(1e-4, now - self._last_emit_wall)
            inst_fps = 1.0 / dt
            self._fps_ema = inst_fps if self._fps_ema == 0.0 else (self._fps_ema * 0.85 + inst_fps * 0.15)
        self._last_emit_wall = now

        with self._lock:
            self._packet_seq += 1
            self._last_raw_bgr = raw_bgr
            self._current_media_s = media_time_s
            self._latest_packet = FramePacket(
                seq=self._packet_seq,
                media_time_s=media_time_s,
                frame_bgr=out_bgr,
                raw_bgr=raw_bgr,
                faces_swapped=faces_swapped,
                infer_ms=infer_ms,
                playback_fps=self._fps_ema,
                dropped_frames=self._dropped_frames,
                provider=provider,
                swapped_active=swapped_active,
            )

    def _run_loop(self) -> None:
        while True:
            with self._lock:
                while not self._stop_flag:
                    has_work = (
                        (self._cap is not None and self._playing)
                        or self._pending_seek_s is not None
                        or (self._pending_reprocess and self._last_raw_bgr is not None)
                    )
                    if has_work:
                        break
                    self._wake.wait(timeout=0.1)

                if self._stop_flag:
                    break

                cap = self._cap
                meta = self._meta
                kind = self._source_kind
                playing = self._playing
                seek_s = self._pending_seek_s
                reprocess = self._pending_reprocess
                last_raw = self._last_raw_bgr
                settings = self._settings
                speed = self._speed
                loop = self._loop
                live_sync = self._live_sync
                gen = self._source_gen

                self._pending_seek_s = None
                self._pending_reprocess = False

            # 1. Handle immediate paused-frame re-swap when sliders/source change
            if not playing and reprocess and seek_s is None and last_raw is not None:
                try:
                    out_bgr, cnt, inf_ms, ep = self.engine.process_frame(
                        last_raw, settings, force_detect=True
                    )
                    self._emit_frame(
                        raw_bgr=last_raw,
                        out_bgr=out_bgr,
                        media_time_s=self._current_media_s,
                        faces_swapped=cnt,
                        infer_ms=inf_ms,
                        provider=ep,
                        swapped_active=settings.enabled and self.engine.has_source(),
                    )
                except Exception as exc:
                    logger.warning("Reprocess failed: %s", exc)
                continue

            if cap is None or meta is None:
                continue

            # 2. Handle seek request (works paused or playing)
            if seek_s is not None and kind == "video":
                target_idx = int(round(seek_s * meta.fps))
                if meta.total_frames > 0:
                    target_idx = max(0, min(target_idx, meta.total_frames - 1))
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(target_idx))
                ok, frame = cap.read()
                if ok and frame is not None:
                    actual_pts = float(target_idx) / max(1.0, meta.fps)
                    with self._lock:
                        if gen != self._source_gen:
                            continue
                        self._frame_idx = target_idx + 1
                        self._reset_clock_locked(actual_pts)
                    try:
                        out_bgr, cnt, inf_ms, ep = self.engine.process_frame(
                            frame, settings, force_detect=True
                        )
                    except Exception as exc:
                        logger.warning("Seek frame swap error: %s", exc)
                        out_bgr, cnt, inf_ms, ep = frame, 0, 0.0, "CPUExecutionProvider"
                    self._emit_frame(
                        raw_bgr=frame,
                        out_bgr=out_bgr,
                        media_time_s=actual_pts,
                        faces_swapped=cnt,
                        infer_ms=inf_ms,
                        provider=ep,
                        swapped_active=settings.enabled and self.engine.has_source(),
                    )
                if not playing:
                    continue

            if not playing:
                continue

            # 3. Webcam live capture path
            if kind == "webcam":
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.005)
                    continue
                try:
                    out_bgr, cnt, inf_ms, ep = self.engine.process_frame(frame, settings)
                except Exception as exc:
                    logger.warning("Webcam swap error: %s", exc)
                    out_bgr, cnt, inf_ms, ep = frame, 0, 0.0, "CPUExecutionProvider"
                self._emit_frame(
                    raw_bgr=frame,
                    out_bgr=out_bgr,
                    media_time_s=0.0,
                    faces_swapped=cnt,
                    infer_ms=inf_ms,
                    provider=ep,
                    swapped_active=settings.enabled and self.engine.has_source(),
                )
                continue

            # 4. Video file real-time clock-synchronized path
            frame_period = 1.0 / max(1.0, meta.fps)
            with self._lock:
                if gen != self._source_gen or not self._playing:
                    continue
                target_clock_s = self._now_clock_locked()
                cur_idx = self._frame_idx

            cur_pts = float(cur_idx) * frame_period
            behind_s = target_clock_s - cur_pts

            # If playback fell behind real-time clock, fast-skip via cap.grab() to stay synced with audio
            if live_sync and behind_s > max(0.055, frame_period * 1.75):
                frames_behind = int(behind_s / frame_period)
                if frames_behind > int(meta.fps * 1.5):
                    jump_idx = int(round(target_clock_s * meta.fps))
                    if meta.total_frames > 0:
                        jump_idx = min(jump_idx, max(0, meta.total_frames - 1))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, float(jump_idx))
                    with self._lock:
                        self._dropped_frames += max(1, jump_idx - cur_idx)
                        cur_idx = jump_idx
                        self._frame_idx = cur_idx
                else:
                    max_grab = min(frames_behind, max(1, int(meta.fps)))
                    grabbed = 0
                    for _ in range(max_grab):
                        if not cap.grab():
                            break
                        grabbed += 1
                    if grabbed > 0:
                        with self._lock:
                            self._dropped_frames += grabbed
                            cur_idx += grabbed
                            self._frame_idx = cur_idx

            ok, frame = cap.read()
            if not ok or frame is None:
                if loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
                    with self._lock:
                        if gen != self._source_gen:
                            continue
                        self._frame_idx = 0
                        self._loop_seq += 1
                        self._reset_clock_locked(0.0)
                        self.engine.reset_temporal()
                    continue
                with self._lock:
                    if gen == self._source_gen:
                        self._playing = False
                        self._ended = True
                        self._current_media_s = meta.duration_s
                        self._anchor_media_s = meta.duration_s
                continue

            frame_pts = float(cur_idx) * frame_period
            with self._lock:
                self._frame_idx = cur_idx + 1

            try:
                out_bgr, cnt, inf_ms, ep = self.engine.process_frame(frame, settings)
            except Exception as exc:
                logger.warning("Video frame swap error at %.2fs: %s", frame_pts, exc)
                out_bgr, cnt, inf_ms, ep = frame, 0, 0.0, "CPUExecutionProvider"

            if cur_idx == 0:
                with self._lock:
                    if gen == self._source_gen:
                        self._reset_clock_locked(0.0)

            # Wait until presentation timestamp so video never plays too fast ahead of audio
            with self._lock:
                if gen != self._source_gen or not self._playing:
                    continue
                now_s = self._now_clock_locked()
            wait_s = (frame_pts - now_s) / max(0.25, speed)
            if wait_s > 0.002:
                # Sleep in small chunks so pause/seek stays instantaneous
                deadline = time.perf_counter() + min(0.25, wait_s)
                while True:
                    rem = deadline - time.perf_counter()
                    if rem <= 0.001:
                        break
                    with self._lock:
                        if (
                            self._stop_flag
                            or not self._playing
                            or self._pending_seek_s is not None
                            or gen != self._source_gen
                        ):
                            break
                    time.sleep(min(0.015, rem))

            self._emit_frame(
                raw_bgr=frame,
                out_bgr=out_bgr,
                media_time_s=frame_pts,
                faces_swapped=cnt,
                infer_ms=inf_ms,
                provider=ep,
                swapped_active=settings.enabled and self.engine.has_source(),
            )
