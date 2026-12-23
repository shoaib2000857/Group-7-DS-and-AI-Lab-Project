"""Automatic Cross-Hardware Detection & Runtime Mode Selector for TerraWatch.

Detects available compute backends in priority order (overridable via
``TERRAWATCH_DEVICE=auto|cuda|mps|xpu|openvino|cpu|replay``):
  1. NVIDIA CUDA (GPU name, VRAM MB, Triton fused selective-scan availability)
  2. Apple Silicon MPS (pure-PyTorch reference selective scan)
  3. Intel Arc GPU / Intel NPU (PyTorch XPU and/or OpenVINO GPU/NPU/CPU devices)
  4. CPU fallback (PyTorch CPU on any laptop or container)
  5. Zero-dependency Evidence-Replay / Sample Mode (OpenCV Stage C witness +
     M5 Calibrated Mask-First Hybrid Verifier + perturbation simulator without
     requiring PyTorch or local checkpoint downloads)

Zero hard-coded local machine paths are used anywhere in this module.
"""
from __future__ import annotations

import importlib.util
import os
import platform
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

VALID_DEVICE_OVERRIDES = {"auto", "cuda", "mps", "xpu", "openvino", "cpu", "replay"}
VALID_RUNTIME_MODES = {"auto", "live", "live_neural", "replay", "sample_replay"}


@dataclass
class HardwareProfile:
    """Structured snapshot of detected compute capabilities and chosen backend."""

    selected_backend: str
    torch_device: Optional[str]
    device_name: str
    kernel_mode: str
    torch_available: bool
    torch_version: Optional[str]
    cuda_available: bool
    triton_available: bool
    mps_available: bool
    xpu_available: bool
    openvino_available: bool
    openvino_devices: List[str] = field(default_factory=list)
    openvino_device_names: Dict[str, str] = field(default_factory=dict)
    vram_total_mb: Optional[int] = None
    cuda_version: Optional[str] = None
    cpu_count: int = 1
    platform_system: str = ""
    platform_machine: str = ""
    requested_override: str = "auto"
    available_backends: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _probe_openvino() -> Tuple[bool, List[str], Dict[str, str]]:
    """Safely probe Intel OpenVINO runtime and enumerate GPU/NPU/CPU devices."""
    if importlib.util.find_spec("openvino") is None:
        return False, [], {}
    try:
        import openvino as ov  # type: ignore

        core = ov.Core()
        devices = list(core.available_devices)
        names: Dict[str, str] = {}
        for dev in devices:
            try:
                names[dev] = str(core.get_property(dev, "FULL_DEVICE_NAME"))
            except Exception:
                names[dev] = dev
        return True, devices, names
    except Exception:
        return False, [], {}


def _probe_triton_for_cuda(torch_mod: Any) -> bool:
    """Return True if Triton is importable and CUDA device supports SM >= 7.0."""
    if importlib.util.find_spec("triton") is None:
        return False
    try:
        if not torch_mod.cuda.is_available():
            return False
        major, _minor = torch_mod.cuda.get_device_capability(0)
        return major >= 7
    except Exception:
        return False


def _select_openvino_primary(devices: List[str], names: Dict[str, str]) -> Tuple[str, str]:
    """Choose best OpenVINO target in priority order: GPU -> NPU -> CPU."""
    for prefix in ("GPU", "NPU", "CPU"):
        for dev in devices:
            if dev == prefix or dev.startswith(f"{prefix}."):
                full = names.get(dev, dev)
                return dev, f"OpenVINO {dev} ({full})"
    if devices:
        dev = devices[0]
        return dev, f"OpenVINO {dev} ({names.get(dev, dev)})"
    return "CPU", "OpenVINO CPU"


def detect_hardware(requested: Optional[str] = None) -> HardwareProfile:
    """Detect available compute hardware and select the optimal runtime backend.

    Parameters
    ----------
    requested:
        Optional override string (``auto``, ``cuda``, ``mps``, ``xpu``,
        ``openvino``, ``cpu``, ``replay``). Falls back to ``TERRAWATCH_DEVICE``
        environment variable, defaulting to ``auto``.
    """
    raw_req = (requested or os.getenv("TERRAWATCH_DEVICE", "auto")).strip().lower()
    if raw_req not in VALID_DEVICE_OVERRIDES:
        raw_req = "auto"

    cpu_count = os.cpu_count() or 1
    sys_name = platform.system()
    machine = platform.machine()
    proc = platform.processor() or machine or "CPU"
    notes: List[str] = []

    torch_mod: Any = None
    torch_available = False
    torch_version: Optional[str] = None
    cuda_available = False
    cuda_version: Optional[str] = None
    cuda_name: Optional[str] = None
    vram_total_mb: Optional[int] = None
    triton_available = False
    mps_available = False
    xpu_available = False
    xpu_name: Optional[str] = None

    if importlib.util.find_spec("torch") is not None:
        try:
            import torch as _torch  # type: ignore

            torch_mod = _torch
            torch_available = True
            torch_version = getattr(_torch, "__version__", None)
            cuda_available = bool(_torch.cuda.is_available())
            if cuda_available:
                cuda_version = getattr(_torch.version, "cuda", None)
                try:
                    cuda_name = str(_torch.cuda.get_device_name(0))
                except Exception:
                    cuda_name = "NVIDIA CUDA GPU"
                try:
                    props = _torch.cuda.get_device_properties(0)
                    vram_total_mb = int(round(props.total_memory / (1024 * 1024)))
                except Exception:
                    vram_total_mb = None
                triton_available = _probe_triton_for_cuda(_torch)

            mps_backend = getattr(getattr(_torch, "backends", None), "mps", None)
            if mps_backend is not None:
                try:
                    mps_available = bool(mps_backend.is_available())
                except Exception:
                    mps_available = False

            xpu_mod = getattr(_torch, "xpu", None)
            if xpu_mod is not None:
                try:
                    xpu_available = bool(xpu_mod.is_available())
                    if xpu_available and hasattr(xpu_mod, "get_device_name"):
                        xpu_name = str(xpu_mod.get_device_name(0))
                    elif xpu_available:
                        xpu_name = "Intel Arc / XPU Accelerator"
                except Exception:
                    xpu_available = False
        except Exception as exc:
            notes.append(f"PyTorch probe warning: {exc}")

    openvino_available, ov_devices, ov_names = _probe_openvino()
    ov_has_accel = any(d.startswith(("GPU", "NPU")) for d in ov_devices)

    available_backends: List[str] = []
    if cuda_available:
        available_backends.append("cuda")
    if mps_available:
        available_backends.append("mps")
    if xpu_available:
        available_backends.append("xpu")
    if openvino_available and ov_devices:
        available_backends.append("openvino")
    if torch_available:
        available_backends.append("cpu")
    available_backends.append("replay")

    def _build_cuda() -> HardwareProfile:
        km = "triton_fused_scan" if triton_available else "pytorch_reference_scan"
        if not triton_available:
            notes.append("Triton not detected; RSCaMa will use exact PyTorch reference scan.")
        return HardwareProfile(
            selected_backend="cuda",
            torch_device="cuda",
            device_name=cuda_name or "NVIDIA CUDA GPU",
            kernel_mode=km,
            torch_available=torch_available,
            torch_version=torch_version,
            cuda_available=True,
            triton_available=triton_available,
            mps_available=mps_available,
            xpu_available=xpu_available,
            openvino_available=openvino_available,
            openvino_devices=ov_devices,
            openvino_device_names=ov_names,
            vram_total_mb=vram_total_mb,
            cuda_version=cuda_version,
            cpu_count=cpu_count,
            platform_system=sys_name,
            platform_machine=machine,
            requested_override=raw_req,
            available_backends=available_backends,
            notes=notes,
        )

    def _build_mps() -> HardwareProfile:
        notes.append("Apple Silicon MPS active; RSCaMa uses pure-PyTorch reference selective scan.")
        return HardwareProfile(
            selected_backend="mps",
            torch_device="mps",
            device_name=f"Apple Silicon MPS ({machine})",
            kernel_mode="pytorch_reference_scan",
            torch_available=torch_available,
            torch_version=torch_version,
            cuda_available=cuda_available,
            triton_available=False,
            mps_available=True,
            xpu_available=xpu_available,
            openvino_available=openvino_available,
            openvino_devices=ov_devices,
            openvino_device_names=ov_names,
            vram_total_mb=None,
            cuda_version=cuda_version,
            cpu_count=cpu_count,
            platform_system=sys_name,
            platform_machine=machine,
            requested_override=raw_req,
            available_backends=available_backends,
            notes=notes,
        )

    def _build_xpu() -> HardwareProfile:
        notes.append("Intel XPU active; RSCaMa uses pure-PyTorch reference selective scan.")
        return HardwareProfile(
            selected_backend="xpu",
            torch_device="xpu",
            device_name=xpu_name or "Intel Arc GPU (XPU)",
            kernel_mode="pytorch_reference_scan",
            torch_available=torch_available,
            torch_version=torch_version,
            cuda_available=cuda_available,
            triton_available=False,
            mps_available=mps_available,
            xpu_available=True,
            openvino_available=openvino_available,
            openvino_devices=ov_devices,
            openvino_device_names=ov_names,
            vram_total_mb=None,
            cuda_version=cuda_version,
            cpu_count=cpu_count,
            platform_system=sys_name,
            platform_machine=machine,
            requested_override=raw_req,
            available_backends=available_backends,
            notes=notes,
        )

    def _build_openvino() -> HardwareProfile:
        primary_dev, label = _select_openvino_primary(ov_devices, ov_names)
        notes.append(f"Intel OpenVINO runtime detected ({primary_dev}); PyTorch fallback device is CPU if neural checkpoints are loaded.")
        return HardwareProfile(
            selected_backend="openvino",
            torch_device="cpu" if torch_available else None,
            device_name=label,
            kernel_mode="openvino_runtime" if torch_available else "opencv_hybrid_replay",
            torch_available=torch_available,
            torch_version=torch_version,
            cuda_available=cuda_available,
            triton_available=False,
            mps_available=mps_available,
            xpu_available=xpu_available,
            openvino_available=True,
            openvino_devices=ov_devices,
            openvino_device_names=ov_names,
            vram_total_mb=None,
            cuda_version=cuda_version,
            cpu_count=cpu_count,
            platform_system=sys_name,
            platform_machine=machine,
            requested_override=raw_req,
            available_backends=available_backends,
            notes=notes,
        )

    def _build_cpu() -> HardwareProfile:
        notes.append("Running on PyTorch CPU backend with pure-PyTorch reference selective scan.")
        return HardwareProfile(
            selected_backend="cpu",
            torch_device="cpu",
            device_name=f"CPU ({cpu_count} cores, {machine})",
            kernel_mode="pytorch_reference_scan",
            torch_available=True,
            torch_version=torch_version,
            cuda_available=cuda_available,
            triton_available=False,
            mps_available=mps_available,
            xpu_available=xpu_available,
            openvino_available=openvino_available,
            openvino_devices=ov_devices,
            openvino_device_names=ov_names,
            vram_total_mb=None,
            cuda_version=cuda_version,
            cpu_count=cpu_count,
            platform_system=sys_name,
            platform_machine=machine,
            requested_override=raw_req,
            available_backends=available_backends,
            notes=notes,
        )

    def _build_replay(reason: Optional[str] = None) -> HardwareProfile:
        if reason:
            notes.append(reason)
        else:
            notes.append("Evidence-Replay / Sample Mode active (live OpenCV Stage C witness + live M5 Hybrid Verifier).")
        return HardwareProfile(
            selected_backend="replay",
            torch_device=None,
            device_name=f"Sample-Replay · OpenCV Hybrid ({cpu_count}-core {sys_name or proc})",
            kernel_mode="opencv_hybrid_replay",
            torch_available=torch_available,
            torch_version=torch_version,
            cuda_available=cuda_available,
            triton_available=triton_available,
            mps_available=mps_available,
            xpu_available=xpu_available,
            openvino_available=openvino_available,
            openvino_devices=ov_devices,
            openvino_device_names=ov_names,
            vram_total_mb=vram_total_mb,
            cuda_version=cuda_version,
            cpu_count=cpu_count,
            platform_system=sys_name,
            platform_machine=machine,
            requested_override=raw_req,
            available_backends=available_backends,
            notes=notes,
        )

    # Explicit override handling
    if raw_req == "replay":
        return _build_replay("Explicitly selected via TERRAWATCH_DEVICE=replay.")
    if raw_req == "cuda":
        if cuda_available:
            return _build_cuda()
        notes.append("Requested CUDA unavailable; falling back to automatic hardware selection.")
    elif raw_req == "mps":
        if mps_available:
            return _build_mps()
        notes.append("Requested MPS unavailable; falling back to automatic hardware selection.")
    elif raw_req == "xpu":
        if xpu_available:
            return _build_xpu()
        notes.append("Requested Intel XPU unavailable; falling back to automatic hardware selection.")
    elif raw_req == "openvino":
        if openvino_available and ov_devices:
            return _build_openvino()
        notes.append("Requested OpenVINO unavailable; falling back to automatic hardware selection.")
    elif raw_req == "cpu":
        if torch_available:
            return _build_cpu()
        return _build_replay("Requested CPU neural mode but PyTorch is not installed; using Sample-Replay mode.")

    # Priority order for automatic selection
    if cuda_available:
        return _build_cuda()
    if mps_available:
        return _build_mps()
    if xpu_available:
        return _build_xpu()
    if openvino_available and ov_has_accel:
        return _build_openvino()
    if torch_available:
        return _build_cpu()
    if openvino_available and ov_devices:
        return _build_openvino()
    return _build_replay("PyTorch not installed in this lightweight runtime; running zero-dependency Evidence-Replay mode.")


def _find_checkpoint(root: Path, candidates: List[str]) -> Optional[Path]:
    """Locate a checkpoint file under ``root`` using relative candidate paths."""
    if not root.exists():
        return None
    for rel in candidates:
        p = root / rel
        if p.is_file():
            return p
    return None


def select_runtime_mode(
    checkpoints_dir: Optional[Union[str, Path]] = None,
    requested_device: Optional[str] = None,
    requested_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Determine TerraWatch runtime mode based on detected hardware & checkpoints.

    Returns a dictionary containing:
      - ``mode``: ``"live_neural"`` | ``"detector_only_hybrid"`` | ``"sample_replay"``
      - ``hardware``: serialized ``HardwareProfile`` dict
      - ``checkpoints_dir``: resolved checkpoint directory string
      - ``detector_ckpt`` / ``captioner_ckpt``: resolved paths when present
      - ``checkpoints_present``: dict of booleans
      - ``capabilities``: list of enabled pipeline capabilities
      - ``reason``: concise human-readable selection summary
    """
    profile = detect_hardware(requested=requested_device)
    mode_env = (requested_mode or os.getenv("TERRAWATCH_MODE", "auto")).strip().lower()
    if mode_env not in VALID_RUNTIME_MODES:
        mode_env = "auto"

    ckpt_root = Path(
        checkpoints_dir
        if checkpoints_dir is not None
        else os.getenv("TERRAWATCH_CHECKPOINTS_DIR", "models/checkpoints")
    )

    det_ckpt = _find_checkpoint(
        ckpt_root,
        [
            "detector/D03_bit_lr3e4/best.pt",
            "D03_bit_lr3e4/best.pt",
            "d03_bit_lr3e4.pt",
            "detector_best.pt",
        ],
    )
    cap_ckpt = _find_checkpoint(
        ckpt_root,
        [
            "captioner/C06_rscama_frozen_clip/best_pruned.pth",
            "captioner/C06_rscama_frozen_clip/best.pth",
            "C06_rscama_frozen_clip/best_pruned.pth",
            "C06_rscama_frozen_clip/best.pth",
            "c06_rscama_frozen_clip_pruned.pth",
            "c06_rscama_frozen_clip.pth",
            "captioner_best.pth",
        ],
    )

    base_capabilities = [
        "showcase_replay",
        "perturbation_simulator_8cond",
        "stage_c_opencv_witness",
        "stage_d_calibrated_mask_first_hybrid",
        "custom_upload_analysis",
        "sqlite_append_only_audit",
    ]

    explicit_replay = mode_env in {"replay", "sample_replay"} or profile.requested_override == "replay"
    force_replay = explicit_replay or profile.selected_backend == "replay"
    if not force_replay and profile.torch_available and det_ckpt is not None and cap_ckpt is not None:
        return {
            "mode": "live_neural",
            "hardware": profile.to_dict(),
            "checkpoints_dir": str(ckpt_root),
            "detector_ckpt": str(det_ckpt),
            "captioner_ckpt": str(cap_ckpt),
            "checkpoints_present": {"D03_bit_lr3e4": True, "C06_rscama_frozen_clip": True},
            "capabilities": ["stage_a_d03_bit_live", "stage_b_c06_rscama_live", *base_capabilities],
            "reason": (
                f"Live neural inference enabled on {profile.device_name} "
                f"({profile.kernel_mode}) with D03 + C06 checkpoints."
            ),
        }

    if not force_replay and profile.torch_available and det_ckpt is not None:
        return {
            "mode": "detector_only_hybrid",
            "hardware": profile.to_dict(),
            "checkpoints_dir": str(ckpt_root),
            "detector_ckpt": str(det_ckpt),
            "captioner_ckpt": None,
            "checkpoints_present": {"D03_bit_lr3e4": True, "C06_rscama_frozen_clip": False},
            "capabilities": ["stage_a_d03_bit_live", *base_capabilities],
            "reason": (
                f"D03 detector active on {profile.device_name}; C06 captioner checkpoint not found "
                f"in {ckpt_root}, using trace/template captions with live Stage C+D verification."
            ),
        }

    if explicit_replay:
        reason = "Evidence-Replay / Sample Mode explicitly requested via environment override."
    elif not profile.torch_available:
        reason = (
            "Lightweight runtime without PyTorch detected; running bundled held-out Test traces "
            "with live OpenCV Stage C witness, live M5 Hybrid Verifier, and live perturbation simulator."
        )
    else:
        reason = (
            f"Pretrained checkpoints not yet present under {ckpt_root}; running bundled held-out Test "
            "traces with live OpenCV Stage C witness, live M5 Hybrid Verifier, and live perturbation simulator. "
            "Run `python scripts/download_checkpoints.py --selected-only` to unlock live neural inference."
        )

    return {
        "mode": "sample_replay",
        "hardware": profile.to_dict(),
        "checkpoints_dir": str(ckpt_root),
        "detector_ckpt": str(det_ckpt) if det_ckpt else None,
        "captioner_ckpt": str(cap_ckpt) if cap_ckpt else None,
        "checkpoints_present": {
            "D03_bit_lr3e4": det_ckpt is not None,
            "C06_rscama_frozen_clip": cap_ckpt is not None,
        },
        "capabilities": base_capabilities,
        "reason": reason,
    }


__all__ = [
    "HardwareProfile",
    "VALID_DEVICE_OVERRIDES",
    "VALID_RUNTIME_MODES",
    "detect_hardware",
    "select_runtime_mode",
]
