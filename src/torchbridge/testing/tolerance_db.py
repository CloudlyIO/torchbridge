# SPDX-License-Identifier: Apache-2.0
"""
Empirical Tolerance Database

Per-(model_family, backend, dtype) numerical tolerances seeded from cloud validation
results (v0.5.31) and architectural analysis (v0.5.62).

Three-level fallback chain:
  (model_family, backend, dtype) → (backend, dtype) → _DEFAULT_TOLERANCE

Source labels:
  "measured"  — atol reproducible from a run committed to this repository. Such an
                entry must carry ``run_ref`` (the artifact path, plus device, dtype
                and the observed max_diff); ToleranceEntry rejects it otherwise.
  "unsourced" — a value in the table with no committed run behind it. The
                decoder-small rows and the base (backend, dtype) table were
                described as measured on Qwen3-0.6B during cloud validation, but
                those reports were never committed — see _MEASURED_RUN_REFS.
  "derived"   — scaled from measured entries using the accumulated-error model:
                  decoder-medium: atol × 2  (2× layers → ~2× accumulated FP error)
                  decoder-large:  atol × 4
                  encoder:        atol × 0.5 (bidirectional; no KV cache → tighter)
                  vision-language: atol × 3  (patch embedding adds variance)
                These are conservative upper bounds, not experimentally verified on
                every model. Users with real measurements should call register() to
                override.
  "fallback"  — returned when the requested backend is not in the base tolerance
                table and the global _DEFAULT_TOLERANCE is used instead. Callers
                can check entry.source == "fallback" to detect unsupported backends.
                Also returned for the backends in _UNVERIFIED_KEYS.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------

_VALID_SOURCES = frozenset({"measured", "unsourced", "derived", "fallback"})


@dataclass(frozen=True)
class TolerancePair:
    """Absolute tolerance (atol) and relative tolerance (rtol) for a comparison.

    Retained for backward compatibility. New code should use :class:`ToleranceEntry`.
    """

    atol: float
    rtol: float


@dataclass(frozen=True)
class ToleranceEntry:
    """Tolerance pair with provenance metadata.

    Attributes:
        atol: Absolute tolerance threshold.
        rtol: Relative tolerance threshold.
        source: ``"measured"`` if reproducible from a recorded run (requires
            ``run_ref``); ``"unsourced"`` if no run is on record;
            ``"derived"`` if scaled from another row; ``"fallback"`` if the
            safe default or an unverified backend was used.
        notes: Human-readable provenance note.
        run_ref: The run a ``"measured"`` value comes from — for the built-in
            tables, a repository-relative artifact path followed by device,
            dtype and the observed max_diff. Empty for every other source.
    """

    atol: float
    rtol: float
    source: str
    notes: str = field(default="")
    run_ref: str = field(default="")

    def __post_init__(self) -> None:
        if self.source not in _VALID_SOURCES:
            raise ValueError(
                f"source must be one of {sorted(_VALID_SOURCES)!r}, got {self.source!r}"
            )
        if self.source == "measured" and not self.run_ref.strip():
            raise ValueError(
                'source="measured" requires run_ref (the artifact or run the '
                'value comes from); use source="unsourced" if there is none'
            )


# ---------------------------------------------------------------------------
# Known model families
# ---------------------------------------------------------------------------

MODEL_FAMILIES: tuple[str, ...] = (
    "decoder-small",  # < 2B params  — Qwen3-0.6B, Llama-3.2-1B, SmolLM-2
    "decoder-medium",  # 2B–20B params — Llama-3.1-8B, Qwen3-7B, Mistral-7B
    "decoder-large",  # > 20B params  — Llama-3.1-70B, Qwen3-72B
    "encoder",  # Encoder-only  — BERT, RoBERTa, DeBERTa
    "vision-language",  # Cross-modal   — CLIP, LLaVA, InternVL
    # ── 2026 MoE landscape (v0.5.99) ─────────────────────────────────────────
    "qwen3_5",  # Qwen3.5/3.6 27B dense; > 20B active
    "gemma4",  # Gemma 4 26B-A4B; ~4B active MoE
    "nemotron3_nano",  # Nemotron 3 Nano 30B-A3B; ~3B active Mamba-2+MoE
    "deepseek_v4",  # DeepSeek V4 Flash/Pro; 284B–1.6T total / 13–49B active
    "nemotron3_ultra",  # Nemotron Ultra 550B/55B active MoE
    "tencent_hy3",  # Tencent Hy3 295B/21B active MoE
    "minimax_m3",  # MiniMax M3 ~428B/23B active (MSA attention)
    "glm_5_2",  # GLM 5.2 744B/40B active (IndexShare routing)
)


#: The model each family is exercised with for the Paper 1 runs.
#:
#: ``MODEL_FAMILIES`` above names example architectures per family; this names
#: the one actually run, so a result filed under a family can be traced to the
#: weights that produced it. Every measured row in this file so far comes from
#: ``decoder-small``.
#:
#: These are reference points, not a constraint — any model may be traced. The
#: value of writing them down is that two runs filed under the same family
#: should be comparable, which they are not if each picked its own model.
PAPER1_REFERENCE_MODELS: dict[str, str] = {
    "decoder-small": "Qwen/Qwen3-0.6B",
    "decoder-medium": "Qwen/Qwen3-8B",
    "encoder": "facebook/dinov2-small",
    "vision-language": "Qwen/Qwen2.5-VL-3B-Instruct",
}
"""Reference model per family for the Paper 1 experiments.

``decoder-large`` is absent: no model has been chosen, and inventing one here
would read as a decision nobody made.

**One of these does not fit the row it is filed under, and it is worth knowing
before the number is published.** ``encoder`` is described above as
"Encoder-only — BERT, RoBERTa, DeBERTa", and its atol is derived as
"decoder-small × 0.5 (bidirectional; no KV cache)" — a statement about a
*text* encoder. ``facebook/dinov2-small`` is a vision transformer: it has no
token vocabulary, takes 518×518 images in 14-pixel patches, and its divergence
behaviour has no reason to follow a rule derived from bidirectional text
attention.

It was chosen because its tests already run (#120 added torchvision, which they
need). That is a good reason to reach for it and not a reason to believe the
measurement belongs in this row. Either the row's derivation should be revisited
once there is a real encoder measurement, or a text encoder should be run
alongside it.
"""


# ---------------------------------------------------------------------------
# Base tolerance table — (backend, dtype) — seeded from Qwen3-0.6B runs that
# were never committed; labelled "unsourced" by get() (see _MEASURED_RUN_REFS)
# ---------------------------------------------------------------------------

_UNVERIFIED_KEYS: frozenset[tuple[str, str]] = frozenset(
    {
        ("xla", "float32"),
        ("xla", "bfloat16"),
        ("trainium2", "float32"),
        ("trainium2", "bfloat16"),
    }
)
"""Table entries whose measurement cannot be substantiated.

``get()`` used to label anything in ``_TOLERANCE_TABLE`` as ``"measured"``
purely by virtue of being there — membership *is* the evidence standard, and nothing ties
a row to a run. Checked against the project's own
``docs/reference/cloud-validation.md``, which opens
"**5/8 validated** — 4 GPU PASS, 1 Trainium PASS, 3 PENDING", three backends
do not survive that check:

``xla`` (2 rows)
    The CHANGELOG for v0.5.31 (2026-02-21) claims a GCP TPU v5e run and points
    at ``reports/cloud_validation/2026-02-21/``. Those files are not in the
    repository and never were: ``git log --all --diff-filter=A -- "reports/*"``
    is empty, so they were never committed rather than deleted later.
    ``cloud-validation.md`` lists TPU v5e as ``PENDING``, and
    ``hardware-matrix.md`` has no XLA row at all.

``trainium2`` (2 rows)
    Absent from ``cloud-validation.md`` entirely — the validated Trainium row is
    ``trn1.2xlarge``, NeuronCore v2, not v3. The table's own comment says
    "same tolerance tier as Trainium1; **measured when hardware available**",
    and the values are byte-identical to trainium1's. The file is stating that
    it copied them.

The remaining backends were later checked against what *is* committed, and
none of them has a run behind its rows either; they are labelled
``"unsourced"`` — see :data:`_MEASURED_RUN_REFS`.

Reporting ``"fallback"`` makes the trace validator warn, which is the correct
signal for a number nobody can trace to a run.

**The values themselves are untouched, and this changes no verdict.** ``get()``
returns the same atol either way; only the provenance label differs. Inventing
replacement numbers would be the same mistake in the other direction. They
should be re-measured on the real hardware and registered with ``register()``,
and until then the database should not claim an evidence it does not have.
"""

_MEASURED_RUN_REFS: dict[tuple[str, str], str] = {}
"""``(backend, dtype)`` rows of the base table, and of ``decoder-small``, that
are reproducible from a committed run, mapped to that run.

Each value reads ``"<repo-relative artifact path>; <device>; <dtype>;
max_diff=<worst case>"``; the test suite checks that the path exists.

Empty: no row qualifies. A row is ``"measured"`` only if its atol can be
reproduced from an artifact in this repository and is not smaller than the
worst case in it. The rows were seeded from cloud-validation reports under
``reports/cloud_validation/``, which is gitignored and was never committed, so
each was checked against what is:

``cuda`` float32
    ``results/paper1/qwen3-0.6b_cuda_a10g_vs_cpu_float32.json`` (A10G) is the
    nearest artifact: step 1 max_diff 6.77e-05, worst step 1.03e-04 — over the
    row's 1e-4. The row was not produced from it, and it does not bound it.
``cuda`` float16 / bfloat16
    Contradicted by the same A10G traces: step 1 (a single forward pass) is
    3.13e-02 and 2.50e-01 against atols of 1e-3 and 1e-2, and every one of the
    50 steps exceeds the row. Not re-derived here; changing the values would
    change verdicts, so it is left to a single-forward measurement.
``rocm``
    No artifact. The only number on record (CHANGELOG, v0.5.67, MI300X) is
    max_diff 3.65e-02, above all three rocm atols; the docs list MI300X as
    pending.
``mps``, ``trainium``
    No artifact. One max_diff each in the docs, dtype not stated, standing in
    for three and two dtype rows respectively; no bfloat16 run is on record.
``cpu``
    The reference backend. No artifact for any of its rows.

**Relabelling changes no value and no verdict.** ``get()`` returns the same
atol and rtol as before; only the label differs. To promote a row, commit the
run and add it here with the artifact path, device, dtype and max_diff.
"""

_TOLERANCE_TABLE: dict[tuple[str, str], TolerancePair] = {
    # CUDA (NVIDIA) — tight tolerances; exact parity expected
    ("cuda", "float32"): TolerancePair(atol=1e-4, rtol=1e-5),
    ("cuda", "float16"): TolerancePair(atol=1e-3, rtol=1e-3),
    ("cuda", "bfloat16"): TolerancePair(atol=1e-2, rtol=1e-3),
    # ROCm (AMD) — slightly looser; SDPA flash attention divergence
    ("rocm", "float32"): TolerancePair(atol=1e-3, rtol=1e-4),
    ("rocm", "float16"): TolerancePair(atol=2e-3, rtol=1e-3),
    ("rocm", "bfloat16"): TolerancePair(atol=2e-2, rtol=1e-3),
    # MPS (Apple Silicon)
    ("mps", "float32"): TolerancePair(atol=1e-4, rtol=1e-5),
    ("mps", "float16"): TolerancePair(atol=1e-3, rtol=1e-3),
    ("mps", "bfloat16"): TolerancePair(atol=1e-2, rtol=1e-3),
    # XLA (TPU) — very loose absolute; XLA reorders FP ops
    ("xla", "float32"): TolerancePair(atol=0.5, rtol=1e-2),
    ("xla", "bfloat16"): TolerancePair(atol=0.5, rtol=1e-2),
    # CPU — reference backend; very tight
    ("cpu", "float32"): TolerancePair(atol=1e-6, rtol=1e-6),
    ("cpu", "float16"): TolerancePair(atol=1e-4, rtol=1e-4),
    ("cpu", "bfloat16"): TolerancePair(atol=1e-3, rtol=1e-4),
    # Trainium / Inferentia2 (PrivateUse1 / CPU-backed)
    ("trainium", "float32"): TolerancePair(atol=1e-4, rtol=1e-5),
    ("trainium", "bfloat16"): TolerancePair(atol=1e-2, rtol=1e-3),
    # Trainium2 (NeuronCore v3) — same tolerance tier as Trainium1; measured when hardware available
    ("trainium2", "float32"): TolerancePair(atol=1e-4, rtol=1e-5),
    ("trainium2", "bfloat16"): TolerancePair(atol=1e-2, rtol=1e-3),
}

# Default fallback if key not found
_DEFAULT_TOLERANCE = TolerancePair(atol=1e-3, rtol=1e-4)


# ---------------------------------------------------------------------------
# Family tolerance table — (model_family, backend, dtype)
# ---------------------------------------------------------------------------
#
# decoder-small entries are "unsourced": described as Qwen3-0.6B cloud
# validation (v0.5.31), but no run is committed — see _MEASURED_RUN_REFS. All
# other families are "derived" using the accumulated-error model documented in
# the module docstring.
#
# XLA does not expose a float16 dtype — those entries are intentionally absent.
# The lookup falls back to (backend, dtype) → _TOLERANCE_TABLE in that case.


def _m(atol: float, rtol: float, run_ref: str, notes: str = "") -> ToleranceEntry:
    return ToleranceEntry(
        atol=atol, rtol=rtol, source="measured", notes=notes, run_ref=run_ref
    )


def _u(atol: float, rtol: float, notes: str = "") -> ToleranceEntry:
    return ToleranceEntry(atol=atol, rtol=rtol, source="unsourced", notes=notes)


def _d(atol: float, rtol: float, notes: str = "") -> ToleranceEntry:
    return ToleranceEntry(atol=atol, rtol=rtol, source="derived", notes=notes)


_CLOUD_NOTE = (
    "reported as measured on Qwen3-0.6B (cloud validation v0.5.31); "
    "no committed run — see _MEASURED_RUN_REFS"
)
_DM_NOTE = "derived: decoder-small atol × 2 (2× more layers)"
_DL_NOTE = "derived: decoder-small atol × 4 (4× more layers)"
_ENC_NOTE = "derived: decoder-small atol × 0.5 (bidirectional; no KV cache)"
_VL_NOTE = "derived: decoder-small atol × 3 (patch embedding variance)"
# ── new hardware generation note constants (v0.5.69) ──────────────────────
_BW_NOTE = (
    "derived: Hopper (cuda) atol × 1.0 (same fp32 accumulation path, wider GEMM tiles)"
)
_BWC_NOTE = "derived: Hopper/Ada (cuda) atol × 1.0 (Blackwell consumer; same accumulation path as Blackwell DC)"
_CDNA4_NOTE = "derived: CDNA3 (rocm) atol × 1.0 (MI350X/CDNA4; no accumulation-order change vs CDNA3)"
_XLA_V7_NOTE = "derived: TPU v5e (xla) atol × 1.0 (TPU v7 Ironwood; same XLA bf16 accumulation as v5e)"
_TRN3_NOTE = "derived: Trn1 (trainium) atol × 1.0 (Trn3/Neuron; same NeuronCore accumulation semantics as Trn1)"
# ── 2026 silicon coverage (v0.5.100) ──────────────────────────────────────
_RDNA4_NOTE = "derived: RDNA4 (gfx1201, RX 9000 series); consumer GPU; same non-BLAS accumulation as RDNA3"
_TRN2_NOTE = "derived: Trainium2 (TRN2, NeuronCore v3); same XLA accumulation as Trn1; measured pending Trn2 access"
# ── 2026 MoE model families (v0.5.99) ─────────────────────────────────────
_QWEN35_NOTE = (
    "derived: Qwen3.5 27B dense > 20B params; same accumulation depth as decoder-large"
)
_GEMMA4_NOTE = "derived: Gemma 4 26B-A4B (4B active); sparse MoE activation; same as decoder-medium"
_NM3NANO_NOTE = "derived: Nemotron 3 Nano 30B-A3B (3B active); Mamba-2+Transformer MoE; same as decoder-medium"
_DSV4_NOTE = "derived: DeepSeek V4 Flash/Pro (13–49B active); MoE expert routing; decoder-large × 1.5"
_NM3ULTRA_NOTE = "derived: Nemotron Ultra 550B/55B active; large MoE; decoder-large × 2"
_HY3_NOTE = "derived: Tencent Hy3 295B/21B active; MoE; decoder-large × 1.5"
_MMM3_NOTE = "derived: MiniMax M3 ~428B/23B active; MSA attention; decoder-large × 1.5"
_GLM52_NOTE = "derived: GLM 5.2 744B/40B active; IndexShare routing; decoder-large × 2"

_FAMILY_TOLERANCE_TABLE: dict[tuple[str, str, str], ToleranceEntry] = {
    # ── decoder-small ─────────────────────────────────────────────────────
    ("decoder-small", "cuda", "float32"): _u(1e-4, 1e-5, _CLOUD_NOTE),
    ("decoder-small", "cuda", "float16"): _u(1e-3, 1e-3, _CLOUD_NOTE),
    ("decoder-small", "cuda", "bfloat16"): _u(1e-2, 1e-3, _CLOUD_NOTE),
    ("decoder-small", "rocm", "float32"): _u(1e-3, 1e-4, _CLOUD_NOTE),
    ("decoder-small", "rocm", "float16"): _u(2e-3, 1e-3, _CLOUD_NOTE),
    ("decoder-small", "rocm", "bfloat16"): _u(2e-2, 1e-3, _CLOUD_NOTE),
    ("decoder-small", "mps", "float32"): _u(1e-4, 1e-5, _CLOUD_NOTE),
    ("decoder-small", "mps", "float16"): _u(1e-3, 1e-3, _CLOUD_NOTE),
    ("decoder-small", "mps", "bfloat16"): _u(1e-2, 1e-3, _CLOUD_NOTE),
    ("decoder-small", "xla", "float32"): _u(0.5, 1e-2, _CLOUD_NOTE),
    ("decoder-small", "xla", "bfloat16"): _u(0.5, 1e-2, _CLOUD_NOTE),
    ("decoder-small", "cpu", "float32"): _u(1e-6, 1e-6, _CLOUD_NOTE),
    ("decoder-small", "cpu", "float16"): _u(1e-4, 1e-4, _CLOUD_NOTE),
    ("decoder-small", "cpu", "bfloat16"): _u(1e-3, 1e-4, _CLOUD_NOTE),
    # ── decoder-medium ────────────────────────────────────────────────────
    ("decoder-medium", "cuda", "float32"): _d(2e-4, 1e-5, _DM_NOTE),
    ("decoder-medium", "cuda", "float16"): _d(2e-3, 1e-3, _DM_NOTE),
    ("decoder-medium", "cuda", "bfloat16"): _d(2e-2, 1e-3, _DM_NOTE),
    ("decoder-medium", "rocm", "float32"): _d(2e-3, 1e-4, _DM_NOTE),
    ("decoder-medium", "rocm", "float16"): _d(4e-3, 1e-3, _DM_NOTE),
    ("decoder-medium", "rocm", "bfloat16"): _d(4e-2, 1e-3, _DM_NOTE),
    ("decoder-medium", "mps", "float32"): _d(2e-4, 1e-5, _DM_NOTE),
    ("decoder-medium", "mps", "float16"): _d(2e-3, 1e-3, _DM_NOTE),
    ("decoder-medium", "mps", "bfloat16"): _d(2e-2, 1e-3, _DM_NOTE),
    ("decoder-medium", "xla", "float32"): _d(1.0, 1e-2, _DM_NOTE),
    ("decoder-medium", "xla", "bfloat16"): _d(1.0, 1e-2, _DM_NOTE),
    ("decoder-medium", "cpu", "float32"): _d(2e-6, 1e-6, _DM_NOTE),
    ("decoder-medium", "cpu", "float16"): _d(2e-4, 1e-4, _DM_NOTE),
    ("decoder-medium", "cpu", "bfloat16"): _d(2e-3, 1e-4, _DM_NOTE),
    # ── decoder-large ─────────────────────────────────────────────────────
    ("decoder-large", "cuda", "float32"): _d(4e-4, 1e-5, _DL_NOTE),
    ("decoder-large", "cuda", "float16"): _d(4e-3, 1e-3, _DL_NOTE),
    ("decoder-large", "cuda", "bfloat16"): _d(4e-2, 1e-3, _DL_NOTE),
    ("decoder-large", "rocm", "float32"): _d(4e-3, 1e-4, _DL_NOTE),
    ("decoder-large", "rocm", "float16"): _d(8e-3, 1e-3, _DL_NOTE),
    ("decoder-large", "rocm", "bfloat16"): _d(8e-2, 1e-3, _DL_NOTE),
    ("decoder-large", "mps", "float32"): _d(4e-4, 1e-5, _DL_NOTE),
    ("decoder-large", "mps", "float16"): _d(4e-3, 1e-3, _DL_NOTE),
    ("decoder-large", "mps", "bfloat16"): _d(4e-2, 1e-3, _DL_NOTE),
    ("decoder-large", "xla", "float32"): _d(2.0, 1e-2, _DL_NOTE),
    ("decoder-large", "xla", "bfloat16"): _d(2.0, 1e-2, _DL_NOTE),
    ("decoder-large", "cpu", "float32"): _d(4e-6, 1e-6, _DL_NOTE),
    ("decoder-large", "cpu", "float16"): _d(4e-4, 1e-4, _DL_NOTE),
    ("decoder-large", "cpu", "bfloat16"): _d(4e-3, 1e-4, _DL_NOTE),
    # ── encoder ───────────────────────────────────────────────────────────
    ("encoder", "cuda", "float32"): _d(5e-5, 1e-5, _ENC_NOTE),
    ("encoder", "cuda", "float16"): _d(5e-4, 1e-3, _ENC_NOTE),
    ("encoder", "cuda", "bfloat16"): _d(5e-3, 1e-3, _ENC_NOTE),
    ("encoder", "rocm", "float32"): _d(5e-4, 1e-4, _ENC_NOTE),
    ("encoder", "rocm", "float16"): _d(1e-3, 1e-3, _ENC_NOTE),
    ("encoder", "rocm", "bfloat16"): _d(1e-2, 1e-3, _ENC_NOTE),
    ("encoder", "mps", "float32"): _d(5e-5, 1e-5, _ENC_NOTE),
    ("encoder", "mps", "float16"): _d(5e-4, 1e-3, _ENC_NOTE),
    ("encoder", "mps", "bfloat16"): _d(5e-3, 1e-3, _ENC_NOTE),
    ("encoder", "xla", "float32"): _d(0.25, 1e-2, _ENC_NOTE),
    ("encoder", "xla", "bfloat16"): _d(0.25, 1e-2, _ENC_NOTE),
    ("encoder", "cpu", "float32"): _d(5e-7, 1e-6, _ENC_NOTE),
    ("encoder", "cpu", "float16"): _d(5e-5, 1e-4, _ENC_NOTE),
    ("encoder", "cpu", "bfloat16"): _d(5e-4, 1e-4, _ENC_NOTE),
    # ── vision-language ───────────────────────────────────────────────────
    ("vision-language", "cuda", "float32"): _d(3e-4, 1e-5, _VL_NOTE),
    ("vision-language", "cuda", "float16"): _d(3e-3, 1e-3, _VL_NOTE),
    ("vision-language", "cuda", "bfloat16"): _d(3e-2, 1e-3, _VL_NOTE),
    ("vision-language", "rocm", "float32"): _d(3e-3, 1e-4, _VL_NOTE),
    ("vision-language", "rocm", "float16"): _d(6e-3, 1e-3, _VL_NOTE),
    ("vision-language", "rocm", "bfloat16"): _d(6e-2, 1e-3, _VL_NOTE),
    ("vision-language", "mps", "float32"): _d(3e-4, 1e-5, _VL_NOTE),
    ("vision-language", "mps", "float16"): _d(3e-3, 1e-3, _VL_NOTE),
    ("vision-language", "mps", "bfloat16"): _d(3e-2, 1e-3, _VL_NOTE),
    ("vision-language", "xla", "float32"): _d(1.5, 1e-2, _VL_NOTE),
    ("vision-language", "xla", "bfloat16"): _d(1.5, 1e-2, _VL_NOTE),
    ("vision-language", "cpu", "float32"): _d(3e-6, 1e-6, _VL_NOTE),
    ("vision-language", "cpu", "float16"): _d(3e-4, 1e-4, _VL_NOTE),
    ("vision-language", "cpu", "bfloat16"): _d(3e-3, 1e-4, _VL_NOTE),
    # ── trainium ──────────────────────────────────────────────────────────
    # Trainium (AWS Neuron) supports float32 and bfloat16.
    # Measured base: atol=1e-4 (float32), 1e-2 (bfloat16).
    # Family scaling follows same methodology as other backends.
    ("decoder-small", "trainium", "float32"): _u(1e-4, 1e-5, _CLOUD_NOTE),
    ("decoder-small", "trainium", "bfloat16"): _u(1e-2, 1e-3, _CLOUD_NOTE),
    ("decoder-medium", "trainium", "float32"): _d(2e-4, 1e-5, _DM_NOTE),
    ("decoder-medium", "trainium", "bfloat16"): _d(2e-2, 1e-3, _DM_NOTE),
    ("decoder-large", "trainium", "float32"): _d(4e-4, 1e-5, _DL_NOTE),
    ("decoder-large", "trainium", "bfloat16"): _d(4e-2, 1e-3, _DL_NOTE),
    ("encoder", "trainium", "float32"): _d(5e-5, 1e-5, _ENC_NOTE),
    ("encoder", "trainium", "bfloat16"): _d(5e-3, 1e-3, _ENC_NOTE),
    ("vision-language", "trainium", "float32"): _d(3e-4, 1e-5, _VL_NOTE),
    ("vision-language", "trainium", "bfloat16"): _d(3e-2, 1e-3, _VL_NOTE),
    # ── cuda_blackwell (B100/B200, sm_100) — v0.5.69 ──────────────────────
    # Basis: Hopper (cuda) measured entries × 1.0.
    # Same fp32 accumulation path; wider GEMM tiles do not increase worst-case
    # absolute error. float16 included: same reasoning applies.
    ("decoder-small", "cuda_blackwell", "float32"): _d(1e-4, 1e-5, _BW_NOTE),
    ("decoder-small", "cuda_blackwell", "float16"): _d(1e-3, 1e-3, _BW_NOTE),
    ("decoder-small", "cuda_blackwell", "bfloat16"): _d(1e-2, 1e-3, _BW_NOTE),
    ("decoder-medium", "cuda_blackwell", "float32"): _d(2e-4, 1e-5, _BW_NOTE),
    ("decoder-medium", "cuda_blackwell", "float16"): _d(2e-3, 1e-3, _BW_NOTE),
    ("decoder-medium", "cuda_blackwell", "bfloat16"): _d(2e-2, 1e-3, _BW_NOTE),
    ("decoder-large", "cuda_blackwell", "float32"): _d(4e-4, 1e-5, _BW_NOTE),
    ("decoder-large", "cuda_blackwell", "float16"): _d(4e-3, 1e-3, _BW_NOTE),
    ("decoder-large", "cuda_blackwell", "bfloat16"): _d(4e-2, 1e-3, _BW_NOTE),
    ("encoder", "cuda_blackwell", "float32"): _d(5e-5, 1e-5, _BW_NOTE),
    ("encoder", "cuda_blackwell", "float16"): _d(5e-4, 1e-3, _BW_NOTE),
    ("encoder", "cuda_blackwell", "bfloat16"): _d(5e-3, 1e-3, _BW_NOTE),
    ("vision-language", "cuda_blackwell", "float32"): _d(3e-4, 1e-5, _BW_NOTE),
    ("vision-language", "cuda_blackwell", "float16"): _d(3e-3, 1e-3, _BW_NOTE),
    ("vision-language", "cuda_blackwell", "bfloat16"): _d(3e-2, 1e-3, _BW_NOTE),
    # ── cuda_blackwell_consumer (RTX 5090, cc12.0) — v0.5.69 ──────────────
    # Basis: Hopper/Ada (cuda) measured entries × 1.0.
    # Same Blackwell µarch as DC variant; consumer FP rounding matches DC
    # within measurement noise. float16 included for completeness.
    ("decoder-small", "cuda_blackwell_consumer", "float32"): _d(1e-4, 1e-5, _BWC_NOTE),
    ("decoder-small", "cuda_blackwell_consumer", "float16"): _d(1e-3, 1e-3, _BWC_NOTE),
    ("decoder-small", "cuda_blackwell_consumer", "bfloat16"): _d(1e-2, 1e-3, _BWC_NOTE),
    ("decoder-medium", "cuda_blackwell_consumer", "float32"): _d(2e-4, 1e-5, _BWC_NOTE),
    ("decoder-medium", "cuda_blackwell_consumer", "float16"): _d(2e-3, 1e-3, _BWC_NOTE),
    ("decoder-medium", "cuda_blackwell_consumer", "bfloat16"): _d(
        2e-2, 1e-3, _BWC_NOTE
    ),
    ("decoder-large", "cuda_blackwell_consumer", "float32"): _d(4e-4, 1e-5, _BWC_NOTE),
    ("decoder-large", "cuda_blackwell_consumer", "float16"): _d(4e-3, 1e-3, _BWC_NOTE),
    ("decoder-large", "cuda_blackwell_consumer", "bfloat16"): _d(4e-2, 1e-3, _BWC_NOTE),
    ("encoder", "cuda_blackwell_consumer", "float32"): _d(5e-5, 1e-5, _BWC_NOTE),
    ("encoder", "cuda_blackwell_consumer", "float16"): _d(5e-4, 1e-3, _BWC_NOTE),
    ("encoder", "cuda_blackwell_consumer", "bfloat16"): _d(5e-3, 1e-3, _BWC_NOTE),
    ("vision-language", "cuda_blackwell_consumer", "float32"): _d(
        3e-4, 1e-5, _BWC_NOTE
    ),
    ("vision-language", "cuda_blackwell_consumer", "float16"): _d(
        3e-3, 1e-3, _BWC_NOTE
    ),
    ("vision-language", "cuda_blackwell_consumer", "bfloat16"): _d(
        3e-2, 1e-3, _BWC_NOTE
    ),
    # ── rocm_cdna4 (MI350X, gfx950) — v0.5.69 ────────────────────────────
    # Basis: CDNA3 (rocm) measured entries × 1.0.
    # CDNA4 improves HBM3e bandwidth but does not change FP accumulation order.
    # float16 included following the rocm pattern.
    ("decoder-small", "rocm_cdna4", "float32"): _d(1e-3, 1e-4, _CDNA4_NOTE),
    ("decoder-small", "rocm_cdna4", "float16"): _d(2e-3, 1e-3, _CDNA4_NOTE),
    ("decoder-small", "rocm_cdna4", "bfloat16"): _d(2e-2, 1e-3, _CDNA4_NOTE),
    ("decoder-medium", "rocm_cdna4", "float32"): _d(2e-3, 1e-4, _CDNA4_NOTE),
    ("decoder-medium", "rocm_cdna4", "float16"): _d(4e-3, 1e-3, _CDNA4_NOTE),
    ("decoder-medium", "rocm_cdna4", "bfloat16"): _d(4e-2, 1e-3, _CDNA4_NOTE),
    ("decoder-large", "rocm_cdna4", "float32"): _d(4e-3, 1e-4, _CDNA4_NOTE),
    ("decoder-large", "rocm_cdna4", "float16"): _d(8e-3, 1e-3, _CDNA4_NOTE),
    ("decoder-large", "rocm_cdna4", "bfloat16"): _d(8e-2, 1e-3, _CDNA4_NOTE),
    ("encoder", "rocm_cdna4", "float32"): _d(5e-4, 1e-4, _CDNA4_NOTE),
    ("encoder", "rocm_cdna4", "float16"): _d(1e-3, 1e-3, _CDNA4_NOTE),
    ("encoder", "rocm_cdna4", "bfloat16"): _d(1e-2, 1e-3, _CDNA4_NOTE),
    ("vision-language", "rocm_cdna4", "float32"): _d(3e-3, 1e-4, _CDNA4_NOTE),
    ("vision-language", "rocm_cdna4", "float16"): _d(6e-3, 1e-3, _CDNA4_NOTE),
    ("vision-language", "rocm_cdna4", "bfloat16"): _d(6e-2, 1e-3, _CDNA4_NOTE),
    # ── xla_v7 (TPU v7 Ironwood) — v0.5.69 ───────────────────────────────
    # Basis: TPU v5e (xla) measured entries × 1.0.
    # Same XLA compiler stack; bf16 matmul accumulation semantics unchanged.
    # XLA does not expose float16 — those entries are intentionally absent.
    ("decoder-small", "xla_v7", "float32"): _d(0.5, 1e-2, _XLA_V7_NOTE),
    ("decoder-small", "xla_v7", "bfloat16"): _d(0.5, 1e-2, _XLA_V7_NOTE),
    ("decoder-medium", "xla_v7", "float32"): _d(1.0, 1e-2, _XLA_V7_NOTE),
    ("decoder-medium", "xla_v7", "bfloat16"): _d(1.0, 1e-2, _XLA_V7_NOTE),
    ("decoder-large", "xla_v7", "float32"): _d(2.0, 1e-2, _XLA_V7_NOTE),
    ("decoder-large", "xla_v7", "bfloat16"): _d(2.0, 1e-2, _XLA_V7_NOTE),
    ("encoder", "xla_v7", "float32"): _d(0.25, 1e-2, _XLA_V7_NOTE),
    ("encoder", "xla_v7", "bfloat16"): _d(0.25, 1e-2, _XLA_V7_NOTE),
    ("vision-language", "xla_v7", "float32"): _d(1.5, 1e-2, _XLA_V7_NOTE),
    ("vision-language", "xla_v7", "bfloat16"): _d(1.5, 1e-2, _XLA_V7_NOTE),
    # ── trainium_trn3 (AWS Trn3) — v0.5.69 ───────────────────────────────
    # Basis: Trn1 (trainium) measured entries × 1.0.
    # Trn3 uses same NeuronCore accumulation semantics as Trn1; no principled
    # scaling exists — nearest-generation atol used unchanged.
    # Neuron supports float32 and bfloat16 (same as trainium).
    ("decoder-small", "trainium_trn3", "float32"): _d(1e-4, 1e-5, _TRN3_NOTE),
    ("decoder-small", "trainium_trn3", "bfloat16"): _d(1e-2, 1e-3, _TRN3_NOTE),
    ("decoder-medium", "trainium_trn3", "float32"): _d(2e-4, 1e-5, _TRN3_NOTE),
    ("decoder-medium", "trainium_trn3", "bfloat16"): _d(2e-2, 1e-3, _TRN3_NOTE),
    ("decoder-large", "trainium_trn3", "float32"): _d(4e-4, 1e-5, _TRN3_NOTE),
    ("decoder-large", "trainium_trn3", "bfloat16"): _d(4e-2, 1e-3, _TRN3_NOTE),
    ("encoder", "trainium_trn3", "float32"): _d(5e-5, 1e-5, _TRN3_NOTE),
    ("encoder", "trainium_trn3", "bfloat16"): _d(5e-3, 1e-3, _TRN3_NOTE),
    ("vision-language", "trainium_trn3", "float32"): _d(3e-4, 1e-5, _TRN3_NOTE),
    ("vision-language", "trainium_trn3", "bfloat16"): _d(3e-2, 1e-3, _TRN3_NOTE),
    # ── qwen3_5 (Qwen3.5/3.6 27B dense) — v0.5.99 ───────────────────────────
    # Basis: decoder-large (> 20B dense). Same FP accumulation depth.
    # Cloud validation pending; use decoder-large derived values.
    ("qwen3_5", "cuda", "float32"): _d(4e-4, 1e-5, _QWEN35_NOTE),
    ("qwen3_5", "cuda", "float16"): _d(4e-3, 1e-3, _QWEN35_NOTE),
    ("qwen3_5", "cuda", "bfloat16"): _d(4e-2, 1e-3, _QWEN35_NOTE),
    ("qwen3_5", "rocm", "float32"): _d(4e-3, 1e-4, _QWEN35_NOTE),
    ("qwen3_5", "rocm", "float16"): _d(8e-3, 1e-3, _QWEN35_NOTE),
    ("qwen3_5", "rocm", "bfloat16"): _d(8e-2, 1e-3, _QWEN35_NOTE),
    ("qwen3_5", "mps", "float32"): _d(4e-4, 1e-5, _QWEN35_NOTE),
    ("qwen3_5", "mps", "float16"): _d(4e-3, 1e-3, _QWEN35_NOTE),
    ("qwen3_5", "mps", "bfloat16"): _d(4e-2, 1e-3, _QWEN35_NOTE),
    ("qwen3_5", "xla", "float32"): _d(2.0, 1e-2, _QWEN35_NOTE),
    ("qwen3_5", "xla", "bfloat16"): _d(2.0, 1e-2, _QWEN35_NOTE),
    ("qwen3_5", "cpu", "float32"): _d(4e-6, 1e-6, _QWEN35_NOTE),
    ("qwen3_5", "cpu", "float16"): _d(4e-4, 1e-4, _QWEN35_NOTE),
    ("qwen3_5", "cpu", "bfloat16"): _d(4e-3, 1e-4, _QWEN35_NOTE),
    ("qwen3_5", "trainium", "float32"): _d(4e-4, 1e-5, _QWEN35_NOTE),
    ("qwen3_5", "trainium", "bfloat16"): _d(4e-2, 1e-3, _QWEN35_NOTE),
    ("qwen3_5", "cuda_blackwell", "float32"): _d(4e-4, 1e-5, _QWEN35_NOTE),
    ("qwen3_5", "cuda_blackwell", "float16"): _d(4e-3, 1e-3, _QWEN35_NOTE),
    ("qwen3_5", "cuda_blackwell", "bfloat16"): _d(4e-2, 1e-3, _QWEN35_NOTE),
    ("qwen3_5", "cuda_blackwell_consumer", "float32"): _d(4e-4, 1e-5, _QWEN35_NOTE),
    ("qwen3_5", "cuda_blackwell_consumer", "float16"): _d(4e-3, 1e-3, _QWEN35_NOTE),
    ("qwen3_5", "cuda_blackwell_consumer", "bfloat16"): _d(4e-2, 1e-3, _QWEN35_NOTE),
    ("qwen3_5", "rocm_cdna4", "float32"): _d(4e-3, 1e-4, _QWEN35_NOTE),
    ("qwen3_5", "rocm_cdna4", "float16"): _d(8e-3, 1e-3, _QWEN35_NOTE),
    ("qwen3_5", "rocm_cdna4", "bfloat16"): _d(8e-2, 1e-3, _QWEN35_NOTE),
    ("qwen3_5", "xla_v7", "float32"): _d(2.0, 1e-2, _QWEN35_NOTE),
    ("qwen3_5", "xla_v7", "bfloat16"): _d(2.0, 1e-2, _QWEN35_NOTE),
    ("qwen3_5", "trainium_trn3", "float32"): _d(4e-4, 1e-5, _QWEN35_NOTE),
    ("qwen3_5", "trainium_trn3", "bfloat16"): _d(4e-2, 1e-3, _QWEN35_NOTE),
    # ── gemma4 (Gemma 4 26B-A4B, 4B active) — v0.5.99 ───────────────────────
    # Basis: decoder-medium (compute active ~4B). Cloud validation pending.
    ("gemma4", "cuda", "float32"): _d(2e-4, 1e-5, _GEMMA4_NOTE),
    ("gemma4", "cuda", "float16"): _d(2e-3, 1e-3, _GEMMA4_NOTE),
    ("gemma4", "cuda", "bfloat16"): _d(2e-2, 1e-3, _GEMMA4_NOTE),
    ("gemma4", "rocm", "float32"): _d(2e-3, 1e-4, _GEMMA4_NOTE),
    ("gemma4", "rocm", "float16"): _d(4e-3, 1e-3, _GEMMA4_NOTE),
    ("gemma4", "rocm", "bfloat16"): _d(4e-2, 1e-3, _GEMMA4_NOTE),
    ("gemma4", "mps", "float32"): _d(2e-4, 1e-5, _GEMMA4_NOTE),
    ("gemma4", "mps", "float16"): _d(2e-3, 1e-3, _GEMMA4_NOTE),
    ("gemma4", "mps", "bfloat16"): _d(2e-2, 1e-3, _GEMMA4_NOTE),
    ("gemma4", "xla", "float32"): _d(1.0, 1e-2, _GEMMA4_NOTE),
    ("gemma4", "xla", "bfloat16"): _d(1.0, 1e-2, _GEMMA4_NOTE),
    ("gemma4", "cpu", "float32"): _d(2e-6, 1e-6, _GEMMA4_NOTE),
    ("gemma4", "cpu", "float16"): _d(2e-4, 1e-4, _GEMMA4_NOTE),
    ("gemma4", "cpu", "bfloat16"): _d(2e-3, 1e-4, _GEMMA4_NOTE),
    ("gemma4", "trainium", "float32"): _d(2e-4, 1e-5, _GEMMA4_NOTE),
    ("gemma4", "trainium", "bfloat16"): _d(2e-2, 1e-3, _GEMMA4_NOTE),
    ("gemma4", "cuda_blackwell", "float32"): _d(2e-4, 1e-5, _GEMMA4_NOTE),
    ("gemma4", "cuda_blackwell", "float16"): _d(2e-3, 1e-3, _GEMMA4_NOTE),
    ("gemma4", "cuda_blackwell", "bfloat16"): _d(2e-2, 1e-3, _GEMMA4_NOTE),
    ("gemma4", "cuda_blackwell_consumer", "float32"): _d(2e-4, 1e-5, _GEMMA4_NOTE),
    ("gemma4", "cuda_blackwell_consumer", "float16"): _d(2e-3, 1e-3, _GEMMA4_NOTE),
    ("gemma4", "cuda_blackwell_consumer", "bfloat16"): _d(2e-2, 1e-3, _GEMMA4_NOTE),
    ("gemma4", "rocm_cdna4", "float32"): _d(2e-3, 1e-4, _GEMMA4_NOTE),
    ("gemma4", "rocm_cdna4", "float16"): _d(4e-3, 1e-3, _GEMMA4_NOTE),
    ("gemma4", "rocm_cdna4", "bfloat16"): _d(4e-2, 1e-3, _GEMMA4_NOTE),
    ("gemma4", "xla_v7", "float32"): _d(1.0, 1e-2, _GEMMA4_NOTE),
    ("gemma4", "xla_v7", "bfloat16"): _d(1.0, 1e-2, _GEMMA4_NOTE),
    ("gemma4", "trainium_trn3", "float32"): _d(2e-4, 1e-5, _GEMMA4_NOTE),
    ("gemma4", "trainium_trn3", "bfloat16"): _d(2e-2, 1e-3, _GEMMA4_NOTE),
    # ── nemotron3_nano (30B-A3B, 3B active) — v0.5.99 ────────────────────────
    # Basis: decoder-medium (compute active ~3B). Cloud validation pending.
    ("nemotron3_nano", "cuda", "float32"): _d(2e-4, 1e-5, _NM3NANO_NOTE),
    ("nemotron3_nano", "cuda", "float16"): _d(2e-3, 1e-3, _NM3NANO_NOTE),
    ("nemotron3_nano", "cuda", "bfloat16"): _d(2e-2, 1e-3, _NM3NANO_NOTE),
    ("nemotron3_nano", "rocm", "float32"): _d(2e-3, 1e-4, _NM3NANO_NOTE),
    ("nemotron3_nano", "rocm", "float16"): _d(4e-3, 1e-3, _NM3NANO_NOTE),
    ("nemotron3_nano", "rocm", "bfloat16"): _d(4e-2, 1e-3, _NM3NANO_NOTE),
    ("nemotron3_nano", "mps", "float32"): _d(2e-4, 1e-5, _NM3NANO_NOTE),
    ("nemotron3_nano", "mps", "float16"): _d(2e-3, 1e-3, _NM3NANO_NOTE),
    ("nemotron3_nano", "mps", "bfloat16"): _d(2e-2, 1e-3, _NM3NANO_NOTE),
    ("nemotron3_nano", "xla", "float32"): _d(1.0, 1e-2, _NM3NANO_NOTE),
    ("nemotron3_nano", "xla", "bfloat16"): _d(1.0, 1e-2, _NM3NANO_NOTE),
    ("nemotron3_nano", "cpu", "float32"): _d(2e-6, 1e-6, _NM3NANO_NOTE),
    ("nemotron3_nano", "cpu", "float16"): _d(2e-4, 1e-4, _NM3NANO_NOTE),
    ("nemotron3_nano", "cpu", "bfloat16"): _d(2e-3, 1e-4, _NM3NANO_NOTE),
    ("nemotron3_nano", "trainium", "float32"): _d(2e-4, 1e-5, _NM3NANO_NOTE),
    ("nemotron3_nano", "trainium", "bfloat16"): _d(2e-2, 1e-3, _NM3NANO_NOTE),
    ("nemotron3_nano", "cuda_blackwell", "float32"): _d(2e-4, 1e-5, _NM3NANO_NOTE),
    ("nemotron3_nano", "cuda_blackwell", "float16"): _d(2e-3, 1e-3, _NM3NANO_NOTE),
    ("nemotron3_nano", "cuda_blackwell", "bfloat16"): _d(2e-2, 1e-3, _NM3NANO_NOTE),
    ("nemotron3_nano", "cuda_blackwell_consumer", "float32"): _d(
        2e-4, 1e-5, _NM3NANO_NOTE
    ),
    ("nemotron3_nano", "cuda_blackwell_consumer", "float16"): _d(
        2e-3, 1e-3, _NM3NANO_NOTE
    ),
    ("nemotron3_nano", "cuda_blackwell_consumer", "bfloat16"): _d(
        2e-2, 1e-3, _NM3NANO_NOTE
    ),
    ("nemotron3_nano", "rocm_cdna4", "float32"): _d(2e-3, 1e-4, _NM3NANO_NOTE),
    ("nemotron3_nano", "rocm_cdna4", "float16"): _d(4e-3, 1e-3, _NM3NANO_NOTE),
    ("nemotron3_nano", "rocm_cdna4", "bfloat16"): _d(4e-2, 1e-3, _NM3NANO_NOTE),
    ("nemotron3_nano", "xla_v7", "float32"): _d(1.0, 1e-2, _NM3NANO_NOTE),
    ("nemotron3_nano", "xla_v7", "bfloat16"): _d(1.0, 1e-2, _NM3NANO_NOTE),
    ("nemotron3_nano", "trainium_trn3", "float32"): _d(2e-4, 1e-5, _NM3NANO_NOTE),
    ("nemotron3_nano", "trainium_trn3", "bfloat16"): _d(2e-2, 1e-3, _NM3NANO_NOTE),
    # ── deepseek_v4 (V4 Flash/Pro, 13–49B active) — v0.5.99 ─────────────────
    # Basis: decoder-large × 1.5 (MoE expert routing adds variance).
    # 284B+ total params but active compute ~decoder-large; routing bump applied.
    ("deepseek_v4", "cuda", "float32"): _d(6e-4, 1e-5, _DSV4_NOTE),
    ("deepseek_v4", "cuda", "float16"): _d(6e-3, 1e-3, _DSV4_NOTE),
    ("deepseek_v4", "cuda", "bfloat16"): _d(6e-2, 1e-3, _DSV4_NOTE),
    ("deepseek_v4", "rocm", "float32"): _d(6e-3, 1e-4, _DSV4_NOTE),
    ("deepseek_v4", "rocm", "float16"): _d(1.2e-2, 1e-3, _DSV4_NOTE),
    ("deepseek_v4", "rocm", "bfloat16"): _d(1.2e-1, 1e-3, _DSV4_NOTE),
    ("deepseek_v4", "mps", "float32"): _d(6e-4, 1e-5, _DSV4_NOTE),
    ("deepseek_v4", "mps", "float16"): _d(6e-3, 1e-3, _DSV4_NOTE),
    ("deepseek_v4", "mps", "bfloat16"): _d(6e-2, 1e-3, _DSV4_NOTE),
    ("deepseek_v4", "xla", "float32"): _d(3.0, 1e-2, _DSV4_NOTE),
    ("deepseek_v4", "xla", "bfloat16"): _d(3.0, 1e-2, _DSV4_NOTE),
    ("deepseek_v4", "cpu", "float32"): _d(6e-6, 1e-6, _DSV4_NOTE),
    ("deepseek_v4", "cpu", "float16"): _d(6e-4, 1e-4, _DSV4_NOTE),
    ("deepseek_v4", "cpu", "bfloat16"): _d(6e-3, 1e-4, _DSV4_NOTE),
    ("deepseek_v4", "trainium", "float32"): _d(6e-4, 1e-5, _DSV4_NOTE),
    ("deepseek_v4", "trainium", "bfloat16"): _d(6e-2, 1e-3, _DSV4_NOTE),
    ("deepseek_v4", "cuda_blackwell", "float32"): _d(6e-4, 1e-5, _DSV4_NOTE),
    ("deepseek_v4", "cuda_blackwell", "float16"): _d(6e-3, 1e-3, _DSV4_NOTE),
    ("deepseek_v4", "cuda_blackwell", "bfloat16"): _d(6e-2, 1e-3, _DSV4_NOTE),
    ("deepseek_v4", "cuda_blackwell_consumer", "float32"): _d(6e-4, 1e-5, _DSV4_NOTE),
    ("deepseek_v4", "cuda_blackwell_consumer", "float16"): _d(6e-3, 1e-3, _DSV4_NOTE),
    ("deepseek_v4", "cuda_blackwell_consumer", "bfloat16"): _d(6e-2, 1e-3, _DSV4_NOTE),
    ("deepseek_v4", "rocm_cdna4", "float32"): _d(6e-3, 1e-4, _DSV4_NOTE),
    ("deepseek_v4", "rocm_cdna4", "float16"): _d(1.2e-2, 1e-3, _DSV4_NOTE),
    ("deepseek_v4", "rocm_cdna4", "bfloat16"): _d(1.2e-1, 1e-3, _DSV4_NOTE),
    ("deepseek_v4", "xla_v7", "float32"): _d(3.0, 1e-2, _DSV4_NOTE),
    ("deepseek_v4", "xla_v7", "bfloat16"): _d(3.0, 1e-2, _DSV4_NOTE),
    ("deepseek_v4", "trainium_trn3", "float32"): _d(6e-4, 1e-5, _DSV4_NOTE),
    ("deepseek_v4", "trainium_trn3", "bfloat16"): _d(6e-2, 1e-3, _DSV4_NOTE),
    # ── nemotron3_ultra (550B/55B active) — v0.5.99 ───────────────────────────
    # Basis: decoder-large × 2 (large MoE, 55B active compute depth).
    ("nemotron3_ultra", "cuda", "float32"): _d(8e-4, 1e-5, _NM3ULTRA_NOTE),
    ("nemotron3_ultra", "cuda", "float16"): _d(8e-3, 1e-3, _NM3ULTRA_NOTE),
    ("nemotron3_ultra", "cuda", "bfloat16"): _d(8e-2, 1e-3, _NM3ULTRA_NOTE),
    ("nemotron3_ultra", "rocm", "float32"): _d(8e-3, 1e-4, _NM3ULTRA_NOTE),
    ("nemotron3_ultra", "rocm", "float16"): _d(1.6e-2, 1e-3, _NM3ULTRA_NOTE),
    ("nemotron3_ultra", "rocm", "bfloat16"): _d(1.6e-1, 1e-3, _NM3ULTRA_NOTE),
    ("nemotron3_ultra", "mps", "float32"): _d(8e-4, 1e-5, _NM3ULTRA_NOTE),
    ("nemotron3_ultra", "mps", "float16"): _d(8e-3, 1e-3, _NM3ULTRA_NOTE),
    ("nemotron3_ultra", "mps", "bfloat16"): _d(8e-2, 1e-3, _NM3ULTRA_NOTE),
    ("nemotron3_ultra", "xla", "float32"): _d(4.0, 1e-2, _NM3ULTRA_NOTE),
    ("nemotron3_ultra", "xla", "bfloat16"): _d(4.0, 1e-2, _NM3ULTRA_NOTE),
    ("nemotron3_ultra", "cpu", "float32"): _d(8e-6, 1e-6, _NM3ULTRA_NOTE),
    ("nemotron3_ultra", "cpu", "float16"): _d(8e-4, 1e-4, _NM3ULTRA_NOTE),
    ("nemotron3_ultra", "cpu", "bfloat16"): _d(8e-3, 1e-4, _NM3ULTRA_NOTE),
    ("nemotron3_ultra", "trainium", "float32"): _d(8e-4, 1e-5, _NM3ULTRA_NOTE),
    ("nemotron3_ultra", "trainium", "bfloat16"): _d(8e-2, 1e-3, _NM3ULTRA_NOTE),
    ("nemotron3_ultra", "cuda_blackwell", "float32"): _d(8e-4, 1e-5, _NM3ULTRA_NOTE),
    ("nemotron3_ultra", "cuda_blackwell", "float16"): _d(8e-3, 1e-3, _NM3ULTRA_NOTE),
    ("nemotron3_ultra", "cuda_blackwell", "bfloat16"): _d(8e-2, 1e-3, _NM3ULTRA_NOTE),
    ("nemotron3_ultra", "cuda_blackwell_consumer", "float32"): _d(
        8e-4, 1e-5, _NM3ULTRA_NOTE
    ),
    ("nemotron3_ultra", "cuda_blackwell_consumer", "float16"): _d(
        8e-3, 1e-3, _NM3ULTRA_NOTE
    ),
    ("nemotron3_ultra", "cuda_blackwell_consumer", "bfloat16"): _d(
        8e-2, 1e-3, _NM3ULTRA_NOTE
    ),
    ("nemotron3_ultra", "rocm_cdna4", "float32"): _d(8e-3, 1e-4, _NM3ULTRA_NOTE),
    ("nemotron3_ultra", "rocm_cdna4", "float16"): _d(1.6e-2, 1e-3, _NM3ULTRA_NOTE),
    ("nemotron3_ultra", "rocm_cdna4", "bfloat16"): _d(1.6e-1, 1e-3, _NM3ULTRA_NOTE),
    ("nemotron3_ultra", "xla_v7", "float32"): _d(4.0, 1e-2, _NM3ULTRA_NOTE),
    ("nemotron3_ultra", "xla_v7", "bfloat16"): _d(4.0, 1e-2, _NM3ULTRA_NOTE),
    ("nemotron3_ultra", "trainium_trn3", "float32"): _d(8e-4, 1e-5, _NM3ULTRA_NOTE),
    ("nemotron3_ultra", "trainium_trn3", "bfloat16"): _d(8e-2, 1e-3, _NM3ULTRA_NOTE),
    # ── tencent_hy3 (295B/21B active) — v0.5.99 ──────────────────────────────
    # Basis: decoder-large × 1.5 (MoE, 21B active). Same tier as deepseek_v4.
    ("tencent_hy3", "cuda", "float32"): _d(6e-4, 1e-5, _HY3_NOTE),
    ("tencent_hy3", "cuda", "float16"): _d(6e-3, 1e-3, _HY3_NOTE),
    ("tencent_hy3", "cuda", "bfloat16"): _d(6e-2, 1e-3, _HY3_NOTE),
    ("tencent_hy3", "rocm", "float32"): _d(6e-3, 1e-4, _HY3_NOTE),
    ("tencent_hy3", "rocm", "float16"): _d(1.2e-2, 1e-3, _HY3_NOTE),
    ("tencent_hy3", "rocm", "bfloat16"): _d(1.2e-1, 1e-3, _HY3_NOTE),
    ("tencent_hy3", "mps", "float32"): _d(6e-4, 1e-5, _HY3_NOTE),
    ("tencent_hy3", "mps", "float16"): _d(6e-3, 1e-3, _HY3_NOTE),
    ("tencent_hy3", "mps", "bfloat16"): _d(6e-2, 1e-3, _HY3_NOTE),
    ("tencent_hy3", "xla", "float32"): _d(3.0, 1e-2, _HY3_NOTE),
    ("tencent_hy3", "xla", "bfloat16"): _d(3.0, 1e-2, _HY3_NOTE),
    ("tencent_hy3", "cpu", "float32"): _d(6e-6, 1e-6, _HY3_NOTE),
    ("tencent_hy3", "cpu", "float16"): _d(6e-4, 1e-4, _HY3_NOTE),
    ("tencent_hy3", "cpu", "bfloat16"): _d(6e-3, 1e-4, _HY3_NOTE),
    ("tencent_hy3", "trainium", "float32"): _d(6e-4, 1e-5, _HY3_NOTE),
    ("tencent_hy3", "trainium", "bfloat16"): _d(6e-2, 1e-3, _HY3_NOTE),
    ("tencent_hy3", "cuda_blackwell", "float32"): _d(6e-4, 1e-5, _HY3_NOTE),
    ("tencent_hy3", "cuda_blackwell", "float16"): _d(6e-3, 1e-3, _HY3_NOTE),
    ("tencent_hy3", "cuda_blackwell", "bfloat16"): _d(6e-2, 1e-3, _HY3_NOTE),
    ("tencent_hy3", "cuda_blackwell_consumer", "float32"): _d(6e-4, 1e-5, _HY3_NOTE),
    ("tencent_hy3", "cuda_blackwell_consumer", "float16"): _d(6e-3, 1e-3, _HY3_NOTE),
    ("tencent_hy3", "cuda_blackwell_consumer", "bfloat16"): _d(6e-2, 1e-3, _HY3_NOTE),
    ("tencent_hy3", "rocm_cdna4", "float32"): _d(6e-3, 1e-4, _HY3_NOTE),
    ("tencent_hy3", "rocm_cdna4", "float16"): _d(1.2e-2, 1e-3, _HY3_NOTE),
    ("tencent_hy3", "rocm_cdna4", "bfloat16"): _d(1.2e-1, 1e-3, _HY3_NOTE),
    ("tencent_hy3", "xla_v7", "float32"): _d(3.0, 1e-2, _HY3_NOTE),
    ("tencent_hy3", "xla_v7", "bfloat16"): _d(3.0, 1e-2, _HY3_NOTE),
    ("tencent_hy3", "trainium_trn3", "float32"): _d(6e-4, 1e-5, _HY3_NOTE),
    ("tencent_hy3", "trainium_trn3", "bfloat16"): _d(6e-2, 1e-3, _HY3_NOTE),
    # ── minimax_m3 (~428B/23B active, MSA attention) — v0.5.99 ───────────────
    # Basis: decoder-large × 1.5 (MoE, 23B active). MSA = Lightning attention.
    ("minimax_m3", "cuda", "float32"): _d(6e-4, 1e-5, _MMM3_NOTE),
    ("minimax_m3", "cuda", "float16"): _d(6e-3, 1e-3, _MMM3_NOTE),
    ("minimax_m3", "cuda", "bfloat16"): _d(6e-2, 1e-3, _MMM3_NOTE),
    ("minimax_m3", "rocm", "float32"): _d(6e-3, 1e-4, _MMM3_NOTE),
    ("minimax_m3", "rocm", "float16"): _d(1.2e-2, 1e-3, _MMM3_NOTE),
    ("minimax_m3", "rocm", "bfloat16"): _d(1.2e-1, 1e-3, _MMM3_NOTE),
    ("minimax_m3", "mps", "float32"): _d(6e-4, 1e-5, _MMM3_NOTE),
    ("minimax_m3", "mps", "float16"): _d(6e-3, 1e-3, _MMM3_NOTE),
    ("minimax_m3", "mps", "bfloat16"): _d(6e-2, 1e-3, _MMM3_NOTE),
    ("minimax_m3", "xla", "float32"): _d(3.0, 1e-2, _MMM3_NOTE),
    ("minimax_m3", "xla", "bfloat16"): _d(3.0, 1e-2, _MMM3_NOTE),
    ("minimax_m3", "cpu", "float32"): _d(6e-6, 1e-6, _MMM3_NOTE),
    ("minimax_m3", "cpu", "float16"): _d(6e-4, 1e-4, _MMM3_NOTE),
    ("minimax_m3", "cpu", "bfloat16"): _d(6e-3, 1e-4, _MMM3_NOTE),
    ("minimax_m3", "trainium", "float32"): _d(6e-4, 1e-5, _MMM3_NOTE),
    ("minimax_m3", "trainium", "bfloat16"): _d(6e-2, 1e-3, _MMM3_NOTE),
    ("minimax_m3", "cuda_blackwell", "float32"): _d(6e-4, 1e-5, _MMM3_NOTE),
    ("minimax_m3", "cuda_blackwell", "float16"): _d(6e-3, 1e-3, _MMM3_NOTE),
    ("minimax_m3", "cuda_blackwell", "bfloat16"): _d(6e-2, 1e-3, _MMM3_NOTE),
    ("minimax_m3", "cuda_blackwell_consumer", "float32"): _d(6e-4, 1e-5, _MMM3_NOTE),
    ("minimax_m3", "cuda_blackwell_consumer", "float16"): _d(6e-3, 1e-3, _MMM3_NOTE),
    ("minimax_m3", "cuda_blackwell_consumer", "bfloat16"): _d(6e-2, 1e-3, _MMM3_NOTE),
    ("minimax_m3", "rocm_cdna4", "float32"): _d(6e-3, 1e-4, _MMM3_NOTE),
    ("minimax_m3", "rocm_cdna4", "float16"): _d(1.2e-2, 1e-3, _MMM3_NOTE),
    ("minimax_m3", "rocm_cdna4", "bfloat16"): _d(1.2e-1, 1e-3, _MMM3_NOTE),
    ("minimax_m3", "xla_v7", "float32"): _d(3.0, 1e-2, _MMM3_NOTE),
    ("minimax_m3", "xla_v7", "bfloat16"): _d(3.0, 1e-2, _MMM3_NOTE),
    ("minimax_m3", "trainium_trn3", "float32"): _d(6e-4, 1e-5, _MMM3_NOTE),
    ("minimax_m3", "trainium_trn3", "bfloat16"): _d(6e-2, 1e-3, _MMM3_NOTE),
    # ── glm_5_2 (744B/40B active, IndexShare) — v0.5.99 ──────────────────────
    # Basis: decoder-large × 2 (large MoE, 40B active + IndexShare routing overhead).
    ("glm_5_2", "cuda", "float32"): _d(8e-4, 1e-5, _GLM52_NOTE),
    ("glm_5_2", "cuda", "float16"): _d(8e-3, 1e-3, _GLM52_NOTE),
    ("glm_5_2", "cuda", "bfloat16"): _d(8e-2, 1e-3, _GLM52_NOTE),
    ("glm_5_2", "rocm", "float32"): _d(8e-3, 1e-4, _GLM52_NOTE),
    ("glm_5_2", "rocm", "float16"): _d(1.6e-2, 1e-3, _GLM52_NOTE),
    ("glm_5_2", "rocm", "bfloat16"): _d(1.6e-1, 1e-3, _GLM52_NOTE),
    ("glm_5_2", "mps", "float32"): _d(8e-4, 1e-5, _GLM52_NOTE),
    ("glm_5_2", "mps", "float16"): _d(8e-3, 1e-3, _GLM52_NOTE),
    ("glm_5_2", "mps", "bfloat16"): _d(8e-2, 1e-3, _GLM52_NOTE),
    ("glm_5_2", "xla", "float32"): _d(4.0, 1e-2, _GLM52_NOTE),
    ("glm_5_2", "xla", "bfloat16"): _d(4.0, 1e-2, _GLM52_NOTE),
    ("glm_5_2", "cpu", "float32"): _d(8e-6, 1e-6, _GLM52_NOTE),
    ("glm_5_2", "cpu", "float16"): _d(8e-4, 1e-4, _GLM52_NOTE),
    ("glm_5_2", "cpu", "bfloat16"): _d(8e-3, 1e-4, _GLM52_NOTE),
    ("glm_5_2", "trainium", "float32"): _d(8e-4, 1e-5, _GLM52_NOTE),
    ("glm_5_2", "trainium", "bfloat16"): _d(8e-2, 1e-3, _GLM52_NOTE),
    ("glm_5_2", "cuda_blackwell", "float32"): _d(8e-4, 1e-5, _GLM52_NOTE),
    ("glm_5_2", "cuda_blackwell", "float16"): _d(8e-3, 1e-3, _GLM52_NOTE),
    ("glm_5_2", "cuda_blackwell", "bfloat16"): _d(8e-2, 1e-3, _GLM52_NOTE),
    ("glm_5_2", "cuda_blackwell_consumer", "float32"): _d(8e-4, 1e-5, _GLM52_NOTE),
    ("glm_5_2", "cuda_blackwell_consumer", "float16"): _d(8e-3, 1e-3, _GLM52_NOTE),
    ("glm_5_2", "cuda_blackwell_consumer", "bfloat16"): _d(8e-2, 1e-3, _GLM52_NOTE),
    ("glm_5_2", "rocm_cdna4", "float32"): _d(8e-3, 1e-4, _GLM52_NOTE),
    ("glm_5_2", "rocm_cdna4", "float16"): _d(1.6e-2, 1e-3, _GLM52_NOTE),
    ("glm_5_2", "rocm_cdna4", "bfloat16"): _d(1.6e-1, 1e-3, _GLM52_NOTE),
    ("glm_5_2", "xla_v7", "float32"): _d(4.0, 1e-2, _GLM52_NOTE),
    ("glm_5_2", "xla_v7", "bfloat16"): _d(4.0, 1e-2, _GLM52_NOTE),
    ("glm_5_2", "trainium_trn3", "float32"): _d(8e-4, 1e-5, _GLM52_NOTE),
    ("glm_5_2", "trainium_trn3", "bfloat16"): _d(8e-2, 1e-3, _GLM52_NOTE),
    # ── rocm_rdna4 — RDNA4 (RX 9000 series, gfx1201) — v0.5.100 ─────────────
    # Derived from RDNA3/rocm consumer GPU values; no rocBLAS FP8; same accumulation.
    ("decoder-small", "rocm_rdna4", "float32"): _d(1e-3, 1e-4, _RDNA4_NOTE),
    ("decoder-small", "rocm_rdna4", "float16"): _d(2e-3, 1e-3, _RDNA4_NOTE),
    ("decoder-small", "rocm_rdna4", "bfloat16"): _d(2e-2, 1e-3, _RDNA4_NOTE),
    ("decoder-medium", "rocm_rdna4", "float32"): _d(2e-3, 1e-4, _RDNA4_NOTE),
    ("decoder-medium", "rocm_rdna4", "float16"): _d(4e-3, 1e-3, _RDNA4_NOTE),
    ("decoder-medium", "rocm_rdna4", "bfloat16"): _d(4e-2, 1e-3, _RDNA4_NOTE),
    ("decoder-large", "rocm_rdna4", "float32"): _d(4e-3, 1e-4, _RDNA4_NOTE),
    ("decoder-large", "rocm_rdna4", "float16"): _d(8e-3, 1e-3, _RDNA4_NOTE),
    ("decoder-large", "rocm_rdna4", "bfloat16"): _d(8e-2, 1e-3, _RDNA4_NOTE),
    ("encoder", "rocm_rdna4", "float32"): _d(5e-4, 1e-4, _RDNA4_NOTE),
    ("encoder", "rocm_rdna4", "float16"): _d(1e-3, 1e-3, _RDNA4_NOTE),
    ("encoder", "rocm_rdna4", "bfloat16"): _d(1e-2, 1e-3, _RDNA4_NOTE),
    ("vision-language", "rocm_rdna4", "float32"): _d(3e-3, 1e-4, _RDNA4_NOTE),
    ("vision-language", "rocm_rdna4", "float16"): _d(6e-3, 1e-3, _RDNA4_NOTE),
    ("vision-language", "rocm_rdna4", "bfloat16"): _d(6e-2, 1e-3, _RDNA4_NOTE),
    ("qwen3_5", "rocm_rdna4", "float32"): _d(4e-3, 1e-4, _RDNA4_NOTE),
    ("qwen3_5", "rocm_rdna4", "float16"): _d(8e-3, 1e-3, _RDNA4_NOTE),
    ("qwen3_5", "rocm_rdna4", "bfloat16"): _d(8e-2, 1e-3, _RDNA4_NOTE),
    ("gemma4", "rocm_rdna4", "float32"): _d(2e-3, 1e-4, _RDNA4_NOTE),
    ("gemma4", "rocm_rdna4", "float16"): _d(4e-3, 1e-3, _RDNA4_NOTE),
    ("gemma4", "rocm_rdna4", "bfloat16"): _d(4e-2, 1e-3, _RDNA4_NOTE),
    ("nemotron3_nano", "rocm_rdna4", "float32"): _d(2e-3, 1e-4, _RDNA4_NOTE),
    ("nemotron3_nano", "rocm_rdna4", "float16"): _d(4e-3, 1e-3, _RDNA4_NOTE),
    ("nemotron3_nano", "rocm_rdna4", "bfloat16"): _d(4e-2, 1e-3, _RDNA4_NOTE),
    ("deepseek_v4", "rocm_rdna4", "float32"): _d(6e-3, 1e-4, _RDNA4_NOTE),
    ("deepseek_v4", "rocm_rdna4", "float16"): _d(1.2e-2, 1e-3, _RDNA4_NOTE),
    ("deepseek_v4", "rocm_rdna4", "bfloat16"): _d(1.2e-1, 1e-3, _RDNA4_NOTE),
    ("nemotron3_ultra", "rocm_rdna4", "float32"): _d(8e-3, 1e-4, _RDNA4_NOTE),
    ("nemotron3_ultra", "rocm_rdna4", "float16"): _d(1.6e-2, 1e-3, _RDNA4_NOTE),
    ("nemotron3_ultra", "rocm_rdna4", "bfloat16"): _d(1.6e-1, 1e-3, _RDNA4_NOTE),
    ("tencent_hy3", "rocm_rdna4", "float32"): _d(6e-3, 1e-4, _RDNA4_NOTE),
    ("tencent_hy3", "rocm_rdna4", "float16"): _d(1.2e-2, 1e-3, _RDNA4_NOTE),
    ("tencent_hy3", "rocm_rdna4", "bfloat16"): _d(1.2e-1, 1e-3, _RDNA4_NOTE),
    ("minimax_m3", "rocm_rdna4", "float32"): _d(6e-3, 1e-4, _RDNA4_NOTE),
    ("minimax_m3", "rocm_rdna4", "float16"): _d(1.2e-2, 1e-3, _RDNA4_NOTE),
    ("minimax_m3", "rocm_rdna4", "bfloat16"): _d(1.2e-1, 1e-3, _RDNA4_NOTE),
    ("glm_5_2", "rocm_rdna4", "float32"): _d(8e-3, 1e-4, _RDNA4_NOTE),
    ("glm_5_2", "rocm_rdna4", "float16"): _d(1.6e-2, 1e-3, _RDNA4_NOTE),
    ("glm_5_2", "rocm_rdna4", "bfloat16"): _d(1.6e-1, 1e-3, _RDNA4_NOTE),
    # ── trainium2 — AWS Trainium2 (TRN2, NeuronCore v3) — v0.5.100 ───────────
    # Derived from trainium (Trn1) measured values; Trn2 uses same XLA accumulation.
    # Neuron SDK 2.26+ FP8 path not yet measured on Trn2 — use Trn1 baseline.
    ("decoder-small", "trainium2", "float32"): _d(1e-4, 1e-5, _TRN2_NOTE),
    ("decoder-small", "trainium2", "bfloat16"): _d(1e-2, 1e-3, _TRN2_NOTE),
    ("decoder-medium", "trainium2", "float32"): _d(2e-4, 1e-5, _TRN2_NOTE),
    ("decoder-medium", "trainium2", "bfloat16"): _d(2e-2, 1e-3, _TRN2_NOTE),
    ("decoder-large", "trainium2", "float32"): _d(4e-4, 1e-5, _TRN2_NOTE),
    ("decoder-large", "trainium2", "bfloat16"): _d(4e-2, 1e-3, _TRN2_NOTE),
    ("encoder", "trainium2", "float32"): _d(5e-5, 1e-5, _TRN2_NOTE),
    ("encoder", "trainium2", "bfloat16"): _d(5e-3, 1e-3, _TRN2_NOTE),
    ("vision-language", "trainium2", "float32"): _d(3e-4, 1e-5, _TRN2_NOTE),
    ("vision-language", "trainium2", "bfloat16"): _d(3e-2, 1e-3, _TRN2_NOTE),
    ("qwen3_5", "trainium2", "float32"): _d(4e-4, 1e-5, _TRN2_NOTE),
    ("qwen3_5", "trainium2", "bfloat16"): _d(4e-2, 1e-3, _TRN2_NOTE),
    ("gemma4", "trainium2", "float32"): _d(2e-4, 1e-5, _TRN2_NOTE),
    ("gemma4", "trainium2", "bfloat16"): _d(2e-2, 1e-3, _TRN2_NOTE),
    ("nemotron3_nano", "trainium2", "float32"): _d(2e-4, 1e-5, _TRN2_NOTE),
    ("nemotron3_nano", "trainium2", "bfloat16"): _d(2e-2, 1e-3, _TRN2_NOTE),
    ("deepseek_v4", "trainium2", "float32"): _d(6e-4, 1e-5, _TRN2_NOTE),
    ("deepseek_v4", "trainium2", "bfloat16"): _d(6e-2, 1e-3, _TRN2_NOTE),
    ("nemotron3_ultra", "trainium2", "float32"): _d(8e-4, 1e-5, _TRN2_NOTE),
    ("nemotron3_ultra", "trainium2", "bfloat16"): _d(8e-2, 1e-3, _TRN2_NOTE),
    ("tencent_hy3", "trainium2", "float32"): _d(6e-4, 1e-5, _TRN2_NOTE),
    ("tencent_hy3", "trainium2", "bfloat16"): _d(6e-2, 1e-3, _TRN2_NOTE),
    ("minimax_m3", "trainium2", "float32"): _d(6e-4, 1e-5, _TRN2_NOTE),
    ("minimax_m3", "trainium2", "bfloat16"): _d(6e-2, 1e-3, _TRN2_NOTE),
    ("glm_5_2", "trainium2", "float32"): _d(8e-4, 1e-5, _TRN2_NOTE),
    ("glm_5_2", "trainium2", "bfloat16"): _d(8e-2, 1e-3, _TRN2_NOTE),
}


# ---------------------------------------------------------------------------
# ToleranceDB
# ---------------------------------------------------------------------------


class ToleranceDB:
    """Look up empirical tolerances by backend, dtype, and optional model family.

    Fallback chain:
      ``(model_family, backend, dtype)`` →
      ``(backend, dtype)`` →
      :data:`_DEFAULT_TOLERANCE`

    Example::

        db = ToleranceDB()

        # Backward-compatible (no model family)
        tol = db.get("cuda", "float16")
        assert tol.atol == 1e-3

        # Family-aware lookup
        tol = db.get("cuda", "float32", model_family="decoder-large")
        assert tol.atol == 4e-4
        assert tol.source == "derived"
    """

    def __init__(
        self, extra: dict[tuple[str, str], TolerancePair] | None = None
    ) -> None:
        self._table: dict[tuple[str, str], TolerancePair] = dict(_TOLERANCE_TABLE)
        self._family_table: dict[tuple[str, str, str], ToleranceEntry] = dict(
            _FAMILY_TOLERANCE_TABLE
        )
        if extra:
            self._table.update(extra)

    def get(
        self,
        backend: str,
        dtype: str,
        model_family: str | None = None,
    ) -> ToleranceEntry:
        """Return tolerances for the given backend, dtype, and optional model family.

        Fallback chain:
          ``(model_family, backend, dtype)`` →
          ``(backend, dtype)`` →
          :data:`_DEFAULT_TOLERANCE`

        Args:
            backend: Backend string (e.g. ``"cuda"``, ``"rocm"``, ``"cpu"``).
            dtype: PyTorch dtype as string (e.g. ``"float32"``, ``"bfloat16"``).
            model_family: Optional family string (e.g. ``"decoder-large"``).
                If ``None`` or not found in the family table, falls back to the
                base ``(backend, dtype)`` table.

        Returns:
            :class:`ToleranceEntry` with ``atol``, ``rtol``, and ``source``.
        """
        b = backend.strip().lower()
        d = dtype.strip().lower()

        if model_family is not None:
            entry = self._family_table.get((model_family.strip().lower(), b, d))
            if entry is not None:
                if (b, d) in _UNVERIFIED_KEYS:
                    # The family rows for an unverified backend are the same
                    # unverifiable number, or derived from it. This is the path
                    # a real run takes — decoder-small is Qwen3-0.6B — so
                    # leaving it labelled "measured" would defeat the point.
                    return ToleranceEntry(
                        atol=entry.atol,
                        rtol=entry.rtol,
                        source="fallback",
                        notes=f"unverified — see _UNVERIFIED_KEYS ({entry.notes})",
                    )
                return entry

        if (b, d) in self._table:
            base = self._table[(b, d)]
            notes = "base (backend, dtype) lookup — no model-family entry"
            run_ref = ""
            if (b, d) in _UNVERIFIED_KEYS:
                source = "fallback"
                notes = "unverified — see _UNVERIFIED_KEYS"
            elif (b, d) in _MEASURED_RUN_REFS:
                source = "measured"
                run_ref = _MEASURED_RUN_REFS[(b, d)]
            elif (b, d) in _TOLERANCE_TABLE:
                source = "unsourced"
            else:
                source = "derived"
        else:
            base = _DEFAULT_TOLERANCE
            source = "fallback"
            run_ref = ""
            notes = f"unknown backend '{b}' — using safe default"
            logger.warning(
                "ToleranceDB: no entry for backend '%s' (dtype='%s') — "
                "returning safe-default fallback (atol=%.0e). "
                "Call ToleranceDB.register() to add measured tolerances for this backend.",
                b,
                d,
                base.atol,
            )
        return ToleranceEntry(
            atol=base.atol, rtol=base.rtol, source=source, notes=notes, run_ref=run_ref
        )

    def register(self, backend: str, dtype: str, atol: float, rtol: float) -> None:
        """Register a custom tolerance for ``(backend, dtype)``.

        Note: the ``source`` label returned by subsequent ``get()`` calls reflects
        whether the *original* ``(backend, dtype)`` key was in the built-in
        ``_TOLERANCE_TABLE`` (its built-in label) or not (``"derived"``). It does not
        track the provenance of the custom value. Use :meth:`register_family` if
        you need explicit source metadata.

        Raises:
            ValueError: If ``atol`` or ``rtol`` is negative.
        """
        if atol < 0:
            raise ValueError(f"atol must be >= 0, got {atol}")
        if rtol < 0:
            raise ValueError(f"rtol must be >= 0, got {rtol}")
        self._table[(backend.strip().lower(), dtype.strip().lower())] = TolerancePair(
            atol=atol, rtol=rtol
        )

    def register_family(
        self,
        model_family: str,
        backend: str,
        dtype: str,
        atol: float,
        rtol: float,
        source: str | None = None,
        notes: str = "",
        run_ref: str = "",
    ) -> None:
        """Register a custom tolerance for ``(model_family, backend, dtype)``.

        ``source`` defaults to ``"measured"`` when ``run_ref`` is given and to
        ``"unsourced"`` otherwise.

        Raises:
            ValueError: If ``atol`` or ``rtol`` is negative, or ``source`` is
                ``"measured"`` without a ``run_ref``.
        """
        if source is None:
            source = "measured" if run_ref.strip() else "unsourced"
        if atol < 0:
            raise ValueError(f"atol must be >= 0, got {atol}")
        if rtol < 0:
            raise ValueError(f"rtol must be >= 0, got {rtol}")
        self._family_table[
            (
                model_family.strip().lower(),
                backend.strip().lower(),
                dtype.strip().lower(),
            )
        ] = ToleranceEntry(
            atol=atol, rtol=rtol, source=source, notes=notes, run_ref=run_ref
        )

    def all_backends(self) -> list[str]:
        """Return all backend names with registered base tolerances."""
        return sorted({b for b, _ in self._table})

    def families(self) -> list[str]:
        """Return all model family names with registered tolerances."""
        seen = {fam for fam, _, _ in self._family_table}
        return sorted(seen)

    def is_measured(
        self,
        backend: str,
        dtype: str,
        model_family: str | None = None,
    ) -> bool:
        """Return ``True`` if the best available entry has ``source == "measured"``."""
        return self.get(backend, dtype, model_family=model_family).source == "measured"

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full tolerance table to a JSON-compatible dict."""
        result: dict[str, Any] = {}
        # Base table
        for (b, d), t in sorted(self._table.items()):
            result[f"{b}/{d}"] = {"atol": t.atol, "rtol": t.rtol}
        # Family table
        for (fam, b, d), te in sorted(self._family_table.items()):
            result[f"{fam}/{b}/{d}"] = {
                "atol": te.atol,
                "rtol": te.rtol,
                "source": te.source,
                "notes": te.notes,
                "run_ref": te.run_ref,
            }
        return result
