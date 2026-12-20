"""Lightweight real-time face-swap inference engine reusing open-swapface ONNX checkpoints."""

from __future__ import annotations

import gc
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import onnxruntime as ort

# Ensure open-swapface/backend is importable so its CUDA/cuDNN DLL loader & inference modules work.
WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
OPEN_SWAPFACE_ROOT = WORKSPACE_ROOT / "open-swapface"
BACKEND_ROOT = OPEN_SWAPFACE_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

os.environ.setdefault("OPEN_SWAPFACE_ROOT", str(OPEN_SWAPFACE_ROOT))

from app.config import Settings, apply_opencv_threads, load_settings  # noqa: E402
from app.inference.face_detector import DetectedFace, FaceDetector, FaceOneEuroTracker  # noqa: E402
from app.inference.face_masker import FaceMasker  # noqa: E402
from app.inference.face_recognizer import FaceRecognizer  # noqa: E402
from app.inference.face_restorer import FaceRestorer  # noqa: E402
from app.inference.face_swapper import FaceSwapper  # noqa: E402
from app.models.registry import ModelRegistry, RegisteredModel  # noqa: E402
from app.models.vram_manager import LoadedSession, ensure_ort_cuda_dlls  # noqa: E402
from app.schemas import SwapParams  # noqa: E402

logger = logging.getLogger(__name__)

QualityMode = Literal["fast", "balanced", "hq", "fast_128"]


@dataclass(slots=True)
class SourceFaceInfo:
    """Detected face option extracted from a source portrait image."""

    index: int
    score: float
    bbox: tuple[int, int, int, int]
    thumbnail_rgb: np.ndarray
    embedding: np.ndarray


@dataclass(slots=True)
class SwapSettings:
    """Live-updatable swap parameters controlled by the GUI."""

    enabled: bool = True
    quality_mode: QualityMode = "balanced"
    swap_strength: float = 1.0
    color_match: bool = True
    target_mode: Literal["largest", "all"] = "largest"
    detect_every_n: int = 2
    tracking_smoothing: float = 0.65
    face_thresh: float = 0.42
    restore_enabled: bool = False
    restore_strength: float = 0.45
    mirror: bool = False


class DirectSessionManager:
    """Loads ONNX sessions on CUDA (with CPU fallback) without failing on host NVML usage."""

    def __init__(self, settings: Settings, registry: ModelRegistry, gpu_mem_limit_mb: int = 2560) -> None:
        self._settings = settings
        self._registry = registry
        self._gpu_mem_limit_mb = gpu_mem_limit_mb
        self._lock = threading.RLock()
        self._sessions: dict[str, LoadedSession] = {}
        self._role_to_id: dict[str, str] = {}

    def _create_session(self, model: RegisteredModel, force_cpu: bool = False) -> LoadedSession:
        ensure_ort_cuda_dlls()
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.enable_mem_pattern = True
        opts.enable_cpu_mem_arena = True

        avail = set(ort.get_available_providers())
        ort_sess: ort.InferenceSession | None = None

        if not force_cpu and "CUDAExecutionProvider" in avail:
            providers_to_try = [
                [
                    (
                        "CUDAExecutionProvider",
                        {
                            "device_id": 0,
                            "arena_extend_strategy": "kSameAsRequested",
                            "gpu_mem_limit": str(int(self._gpu_mem_limit_mb) * 1024 * 1024),
                            "cudnn_conv_algo_search": "HEURISTIC",
                            "cudnn_conv_use_max_workspace": "0",
                            "do_copy_in_default_stream": "1",
                        },
                    ),
                    "CPUExecutionProvider",
                ],
                [
                    (
                        "CUDAExecutionProvider",
                        {
                            "device_id": 0,
                            "arena_extend_strategy": "kSameAsRequested",
                            "gpu_mem_limit": str(1536 * 1024 * 1024),
                            "cudnn_conv_algo_search": "DEFAULT",
                            "cudnn_conv_use_max_workspace": "0",
                            "do_copy_in_default_stream": "1",
                        },
                    ),
                    "CPUExecutionProvider",
                ],
            ]
            for providers in providers_to_try:
                try:
                    ort_sess = ort.InferenceSession(str(model.path), sess_options=opts, providers=providers)
                    break
                except Exception as exc:
                    logger.warning("CUDA init attempt failed for %s: %s", model.id, exc)

        if ort_sess is None:
            ort_sess = ort.InferenceSession(
                str(model.path), sess_options=opts, providers=["CPUExecutionProvider"]
            )

        eps = ort_sess.get_providers()
        active_ep = eps[0] if eps else "CPUExecutionProvider"
        return LoadedSession(
            model=model,
            session=ort_sess,
            active_provider=active_ep,
            input_names=[i.name for i in ort_sess.get_inputs()],
            output_names=[o.name for o in ort_sess.get_outputs()],
            session_options=opts,
        )

    def get_for_role(
        self,
        role: str,
        *,
        preferred_id: str | None = None,
        prefer_fp16: bool = True,
    ) -> LoadedSession | None:
        with self._lock:
            model = self._registry.find_default_for_role(
                role,  # type: ignore[arg-type]
                allow_unverified=True,
                prefer_fp16=prefer_fp16,
                preferred_id=preferred_id,
            )
            if model is None:
                return None

            existing = self._sessions.get(model.id)
            if existing is not None:
                return existing

            prev_id = self._role_to_id.get(role)
            if prev_id and prev_id != model.id:
                self.unload_model(prev_id)

            loaded = self._create_session(model)
            self._sessions[model.id] = loaded
            self._role_to_id[role] = model.id
            return loaded

    def unload_model(self, model_id: str) -> None:
        with self._lock:
            sess = self._sessions.pop(model_id, None)
            if sess is not None:
                for role, mid in list(self._role_to_id.items()):
                    if mid == model_id:
                        self._role_to_id.pop(role, None)
                sess.clear_cuda_buffers()
                del sess
                gc.collect()

    def unload_role(self, role: str) -> None:
        with self._lock:
            mid = self._role_to_id.get(role)
            if mid:
                self.unload_model(mid)

    def unload_all(self) -> None:
        with self._lock:
            for mid in list(self._sessions.keys()):
                self.unload_model(mid)

    def primary_provider(self) -> str:
        with self._lock:
            for sess in self._sessions.values():
                if sess.active_provider != "CPUExecutionProvider":
                    return sess.active_provider
            if self._sessions:
                return next(iter(self._sessions.values())).active_provider
        return "CUDAExecutionProvider" if "CUDAExecutionProvider" in ort.get_available_providers() else "CPUExecutionProvider"


class SceneCutDetector:
    """Fast downsampled luminance MAD detector to reset tracking immediately on video cuts."""

    def __init__(self, threshold: float = 28.0) -> None:
        self._threshold = threshold
        self._prev_thumb: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_thumb = None

    def is_cut(self, frame_bgr: np.ndarray) -> bool:
        small = cv2.resize(frame_bgr, (64, 36), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.int16)
        if self._prev_thumb is None:
            self._prev_thumb = gray
            return False
        diff = float(np.mean(np.abs(gray - self._prev_thumb)))
        self._prev_thumb = gray
        return diff >= self._threshold


def _make_thumb_rgb(image_bgr: np.ndarray, bbox: np.ndarray, size: int = 72) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw = max(8.0, x2 - x1)
    bh = max(8.0, y2 - y1)
    ix1 = max(0, int(round(x1 - bw * 0.18)))
    iy1 = max(0, int(round(y1 - bh * 0.18)))
    ix2 = min(w, int(round(x2 + bw * 0.18)))
    iy2 = min(h, int(round(y2 + bh * 0.18)))
    crop = image_bgr[iy1:iy2, ix1:ix2]
    if crop.size == 0:
        crop = image_bgr
    resized = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


class RealtimeSwapEngine:
    """Real-time video-player face-swap pipeline optimized for low latency and temporal stability."""

    def __init__(self, settings: Settings | None = None) -> None:
        apply_opencv_threads(4)
        self.settings = settings or load_settings()
        self.registry = ModelRegistry(self.settings)
        self.sessions = DirectSessionManager(self.settings, self.registry)

        self.detector = FaceDetector()
        self.recognizer = FaceRecognizer()
        self.swapper = FaceSwapper()
        self.masker = FaceMasker()
        self.restorer = FaceRestorer()

        self._tracker = FaceOneEuroTracker(smoothing=0.65, max_hold_frames=2)
        self._scene_cut = SceneCutDetector(threshold=28.0)
        self._cached_faces: list[DetectedFace] = []
        self._step: int = 0
        self._lock = threading.RLock()

        self._source_faces: list[SourceFaceInfo] = []
        self._selected_source_idx: int = 0

    def reset_temporal(self) -> None:
        with self._lock:
            self._tracker.reset()
            self._scene_cut.reset()
            self._cached_faces = []
            self._step = 0
            self.masker.reset_temporal()
            self.swapper.reset_temporal()

    def warmup(self, quality_mode: QualityMode = "balanced") -> str:
        """Pre-load core models for instant first-frame playback and return active provider."""
        with self._lock:
            self.sessions.get_for_role("detector", preferred_id="scrfd_2.5g_fp16", prefer_fp16=True)
            swapper_id = "inswapper_128_fp16" if quality_mode == "fast_128" else "hyperswap_1a_256"
            self.sessions.get_for_role("swapper", preferred_id=swapper_id, prefer_fp16=True)
            if quality_mode in ("balanced", "hq"):
                self.sessions.get_for_role("parser", preferred_id="bisenet_resnet_34_fp16", prefer_fp16=True)
            if quality_mode in ("hq", "fast_128"):
                self.sessions.get_for_role("occlusion", preferred_id="xseg_3_fp16", prefer_fp16=True)
            return self.sessions.primary_provider()

    def load_source_image(self, image_path: str | Path) -> list[SourceFaceInfo]:
        """Load a source image, detect all faces, and extract ArcFace embeddings."""
        img = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not read source image: {image_path}")
        return self.set_source_bgr(img)

    def set_source_bgr(self, image_bgr: np.ndarray) -> list[SourceFaceInfo]:
        """Extract all faces + 512-d embeddings from a BGR source image."""
        with self._lock:
            det_sess = self.sessions.get_for_role(
                "detector", preferred_id="scrfd_2.5g_fp16", prefer_fp16=True
            )
            if det_sess is None:
                raise RuntimeError("No face detector ONNX model found in open-swapface/models/checkpoints.")

            faces = self.detector.detect(
                det_sess,
                image_bgr,
                score_thresh=0.38,
                multi_scale=True,
                retry_rotated=True,
                refine_crops=True,
            )
            if not faces:
                raise ValueError("No face detected in the selected source image.")

            rec_sess = self.sessions.get_for_role(
                "recognizer", preferred_id="arcface_w600k_r50_fp16", prefer_fp16=True
            )
            if rec_sess is None:
                raise RuntimeError("No face recognizer (ArcFace) ONNX model found.")

            infos: list[SourceFaceInfo] = []
            for idx, face in enumerate(faces):
                emb = self.recognizer.extract_embedding(rec_sess, image_bgr, face)
                infos.append(
                    SourceFaceInfo(
                        index=idx,
                        score=float(face.score),
                        bbox=(
                            int(face.bbox[0]),
                            int(face.bbox[1]),
                            int(face.bbox[2]),
                            int(face.bbox[3]),
                        ),
                        thumbnail_rgb=_make_thumb_rgb(image_bgr, face.bbox),
                        embedding=emb,
                    )
                )

            # Free recognizer VRAM once embedding(s) are cached in RAM
            self.sessions.unload_role("recognizer")
            self._source_faces = infos
            self._selected_source_idx = 0
            return list(infos)

    def select_source_index(self, index: int) -> None:
        with self._lock:
            if 0 <= index < len(self._source_faces):
                self._selected_source_idx = index

    def has_source(self) -> bool:
        with self._lock:
            return len(self._source_faces) > 0

    def active_embedding(self) -> np.ndarray | None:
        with self._lock:
            if 0 <= self._selected_source_idx < len(self._source_faces):
                return self._source_faces[self._selected_source_idx].embedding
            return None

    def _build_swap_params(self, cfg: SwapSettings) -> tuple[SwapParams, str, bool]:
        if cfg.quality_mode == "fast":
            swapper_id = "hyperswap_1a_256"
            mask_mode = "ellipse"
            blend_mode = "alpha"
            color_mode = "rct" if cfg.color_match else "none"
            use_xseg = False
            use_bisenet = False
        elif cfg.quality_mode == "fast_128":
            swapper_id = "inswapper_128_fp16"
            mask_mode = "xseg"
            blend_mode = "laplacian"
            color_mode = "lab" if cfg.color_match else "none"
            use_xseg = True
            use_bisenet = False
        elif cfg.quality_mode == "hq":
            swapper_id = "hyperswap_1a_256"
            mask_mode = "fused"
            blend_mode = "laplacian"
            color_mode = "spatial_lab" if cfg.color_match else "none"
            use_xseg = True
            use_bisenet = True
        else:
            swapper_id = "hyperswap_1a_256"
            mask_mode = "bisenet"
            blend_mode = "laplacian"
            color_mode = "lab" if cfg.color_match else "none"
            use_xseg = False
            use_bisenet = True

        params = SwapParams(
            target_face_mode=cfg.target_mode,
            swap_strength=float(np.clip(cfg.swap_strength, 0.0, 1.0)),
            mask_feather=0.18,
            occlusion_enabled=use_xseg,
            mask_mode=mask_mode,  # type: ignore[arg-type]
            blend_mode=blend_mode,  # type: ignore[arg-type]
            color_match=cfg.color_match,
            color_transfer_mode=color_mode,  # type: ignore[arg-type]
            restoration_enabled=cfg.restore_enabled,
            restoration_strength=float(np.clip(cfg.restore_strength, 0.0, 1.0)),
            restorer_detail_boost=0.45,
            face_detection_threshold=float(np.clip(cfg.face_thresh, 0.15, 0.9)),
            face_tracking_smoothing=float(np.clip(cfg.tracking_smoothing, 0.0, 0.95)),
            hold_lost_face=True,
            swapper_model_id=swapper_id,
            swap_mode="natural",
            include_hair=False,
        )
        return params, swapper_id, use_bisenet

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        cfg: SwapSettings,
        *,
        force_detect: bool = False,
    ) -> tuple[np.ndarray, int, float, str]:
        """Swap face(s) in frame_bgr in real time. Returns (out_bgr, faces_swapped, infer_ms, ep)."""
        t0 = time.perf_counter()
        work = cv2.flip(frame_bgr, 1) if cfg.mirror else frame_bgr

        emb = self.active_embedding()
        if not cfg.enabled or emb is None or cfg.swap_strength <= 0.001:
            return work, 0, (time.perf_counter() - t0) * 1000.0, self.sessions.primary_provider()

        with self._lock:
            if self._scene_cut.is_cut(work) or force_detect:
                self._tracker.reset()
                self._cached_faces = []
                self._step = 0
                self.masker.reset_temporal()
                self.swapper.reset_temporal()

            params, swapper_id, want_bisenet = self._build_swap_params(cfg)

            det_sess = self.sessions.get_for_role(
                "detector", preferred_id="scrfd_2.5g_fp16", prefer_fp16=True
            )
            swap_sess = self.sessions.get_for_role(
                "swapper", preferred_id=swapper_id, prefer_fp16=True
            )
            if det_sess is None or swap_sess is None:
                return work, 0, (time.perf_counter() - t0) * 1000.0, "CPUExecutionProvider"

            xseg_sess = (
                self.sessions.get_for_role("occlusion", preferred_id="xseg_3_fp16", prefer_fp16=True)
                if params.occlusion_enabled
                else None
            )
            bise_sess = (
                self.sessions.get_for_role("parser", preferred_id="bisenet_resnet_34_fp16", prefer_fp16=True)
                if want_bisenet
                else None
            )
            if not want_bisenet:
                self.sessions.unload_role("parser")
            if not params.occlusion_enabled:
                self.sessions.unload_role("occlusion")

            restorer_fn = None
            if cfg.restore_enabled and cfg.restore_strength > 0.01:
                rest_sess = self.sessions.get_for_role(
                    "restorer", preferred_id="gfpgan_1.4", prefer_fp16=False
                )
                if rest_sess is not None:
                    r_strength = float(cfg.restore_strength)
                    restorer_fn = lambda crop: self.restorer.restore_crop(
                        rest_sess, crop, strength=r_strength
                    )
            else:
                self.sessions.unload_role("restorer")

            cadence = max(1, int(cfg.detect_every_n))
            if self._step % cadence == 0 or not self._cached_faces:
                raw_faces = self.detector.detect(
                    det_sess,
                    work,
                    score_thresh=params.face_detection_threshold,
                    multi_scale=False,
                    retry_rotated=False,
                    refine_crops=False,
                )
                self._cached_faces = self._tracker.update(
                    raw_faces,
                    smoothing=params.face_tracking_smoothing,
                    hold_lost_face=True,
                )

            faces = self._cached_faces
            if cfg.target_mode == "largest" and len(faces) > 1:
                faces = [max(faces, key=lambda f: f.area)]

            out = work.copy()
            swapped_count = 0
            if faces:
                embs = [emb] * len(faces)
                slots: list[int | None] = [
                    f.track_id if f.track_id is not None else idx for idx, f in enumerate(faces)
                ]
                # Stagger auxiliary mask models off even detection frames so no two heavy passes stack
                refresh_mask = self._step == 0 or (self._step % 4) == 1
                refresh_occ = self._step == 0 or (
                    (self._step % 4) == (3 if want_bisenet else 1)
                )
                swapped_count = self.swapper.swap_faces_batch_in_frame(
                    swap_sess,
                    out,
                    faces,
                    embs,
                    params,
                    restorer_fn=restorer_fn,
                    track_slots=slots,
                    temporal_alpha=params.face_tracking_smoothing,
                    masker=self.masker,
                    xseg_session=xseg_sess,
                    bisenet_session=bise_sess,
                    live_fast=True,
                    refresh_xseg=refresh_occ,
                    refresh_mask=refresh_mask,
                )

            self._step += 1
            infer_ms = (time.perf_counter() - t0) * 1000.0
            return out, swapped_count, infer_ms, swap_sess.active_provider

    def close(self) -> None:
        self.sessions.unload_all()
