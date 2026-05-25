#!/usr/bin/env python3
"""
AetherCV — Production SFT Dataset Builder v3 (Survivability + Diversity Engine)
pipelines/dataset_builder.py

Standalone, deterministic, CPU-only, no-internet dataset generation pipeline
for domain-adaptive QLoRA fine-tuning on computer vision research papers.

Target objective: Retrieval-conditioned scientific reasoning + generalization.
Python 3.11+ | Windows / Linux / WSL | CPU-only | 8 GB RAM
No GPU. No cloud. No API calls. No LLM generation.

v3 production upgrades (survivability + diversity engine):
  [1]  Hierarchical dedup: L1 exact (paper+task+instr+resp hash) +
       L2 near-dup semantic (Jaccard 0.82 threshold), rarity-aware priority
       ordering — multi-context/hard/contrastive always win over easy samples
  [2]  Structured multi-context responses: [SECTION_NAME]\\ncontent format
       preserves section hierarchy, reasoning flow, and section diversity.
       Section-aware fingerprints prevent false-positive dedup collisions.
  [3]  Rarity-aware balancing with RetentionScorer:
       retention = rarity + entropy + curriculum + structure + type_bonuses
       Priority: contrastive_hard > mc_hard > mc_medium > arch > std
  [4]  Dynamic difficulty assignment AFTER synthesis: computed from
       response length, section count, contrastive structure, arch/bench
       density — not static num_sections lookup
  [5]  Structural entropy preservation: section, task, style, instruction,
       paper, architecture entropy tracked; collapse detection enforced
  [6]  Adaptive quality filter: relaxed thresholds for hard/multi-context/
       architecture; strict only for corrupted text, control chars, OCR
  [7]  Improved architecture recovery: threshold 0.06 (from 0.12),
       extended ARCH_KEYWORDS with latent-space, topology, interaction,
       optimization-flow, and vision-specific patterns
  [8]  Task-aware synthesis: separate synthesis paths for multi-context
       (per-section compression + structured join), contrastive (half-split),
       architecture (relaxed bench penalty), benchmark/limitations (boosted)
  [9]  Survivability analytics: per-stage per-category counts,
       survival ratios, collapse diagnostics, dominant deletion causes
  [10] Production validation assertions: hard fail on multi_context < 10%,
       hard < 8%, architecture < 15%, total < 2500, entropy collapse
  [11] All v2 features preserved: leakage detection, split validation,
       deterministic synthesis, template entropy, chunk reuse limits,
       section bias control, holdout benchmark split, paper-level isolation,
       CPU-only, seed=42, deterministic execution
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
    stream=sys.stdout,
)
log = logging.getLogger("aethercv.dsbuilder_v3")


# ── Task registry ─────────────────────────────────────────────────────────────

TASK_TYPES: list[str] = [
    "summary",
    "methodology",
    "benchmark",
    "limitations",
    "architecture",
]

TASK_INSTRUCTIONS: dict[str, dict[str, list[str]]] = {
    "summary": {
        "concise": [
            "Summarize the main contribution of this computer vision paper.",
            "What is the primary research contribution described in this paper?",
            "Provide a concise summary of the key findings and contributions.",
            "What problem does this paper address and what solution does it propose?",
            "Summarize the core ideas and technical advances in this paper.",
        ],
        "technical": [
            "Provide a technical summary of the key algorithmic contributions of this paper.",
            "Describe the primary technical innovation and problem formulation in this work.",
            "What specific technical advances does this paper make over prior methods?",
            "Summarize the theoretical and empirical contributions of this paper.",
            "What novel technical components or formulations does this paper introduce?",
        ],
        "analytical": [
            "Analyze the core research contribution, covering its problem statement, approach, and significance.",
            "Critically describe the paper's main contribution: what gap it addresses and how.",
            "Break down this paper's contribution: motivation, proposed solution, and impact.",
            "Examine the problem this paper targets, the proposed solution, and its broader relevance.",
            "Provide an analytical overview of the research question, methodology, and findings.",
            "Why is this approach effective compared to prior work?",
            "What tradeoffs are inherent in this design?",
            "What assumptions does this method rely on?",
            "Under what conditions might this approach fail?",
            "Analyze how the proposed components interact.",
            "Why do the reported results support the paper's claims?",
        ],
    },
    "methodology": {
        "concise": [
            "Explain the methodology proposed in this paper.",
            "Describe the technical approach and methods used in this work.",
            "What algorithmic or architectural methods does this paper introduce?",
            "Explain the training procedure and technical pipeline described in this paper.",
            "How does the proposed method work? Describe its key components.",
        ],
        "technical": [
            "Detail the algorithmic pipeline, loss functions, and optimization strategy in this paper.",
            "Describe the mathematical formulation and technical mechanisms of the proposed method.",
            "What specific modules, objectives, and training protocols does this paper introduce?",
            "Explain the technical design decisions and their justifications in this work.",
            "Describe in technical detail how the proposed system is trained and inferred.",
        ],
        "analytical": [
            "Why is this approach effective compared to prior work?",
            "What tradeoffs are inherent in this design?",
            "What assumptions does this method rely on?",
            "Under what conditions might this approach fail?",
            "Analyze how the proposed components interact.",
            "Why do the reported results support the paper's claims?",
            "Analyze the methodological choices in this paper and their motivations.",
            "Critically examine the proposed method: what design decisions are made and why.",
            "Break down the methodology: core idea, implementation components, and tradeoffs.",
            "Evaluate the method's design: what problems it solves and what limitations it may carry.",
            "Analyze the key methodological contributions and how they relate to prior approaches.",
        ],
    },
    "benchmark": {
        "concise": [
            "What benchmark datasets or evaluation settings are used in this paper?",
            "Describe the experimental evaluation and results reported in this paper.",
            "What datasets and metrics are used to evaluate the proposed approach?",
            "How does the proposed method compare to existing baselines?",
            "Summarize the quantitative results and experimental findings.",
        ],
        "technical": [
            "Detail the evaluation protocol, datasets, metrics, and baseline comparisons in this paper.",
            "What specific benchmarks and performance metrics are reported, and what do they show?",
            "Describe the experimental setup in detail: datasets, splits, metrics, and comparisons.",
            "What quantitative gains does the proposed method achieve, and on which benchmarks?",
            "Summarize the experimental design choices and their implications for the results.",
        ],
        "analytical": [
            "Analyze the experimental evaluation: is the benchmark selection appropriate and comprehensive?",
            "Critically assess the reported results and what they reveal about the method's strengths.",
            "Examine the experimental evidence: what does it support and what questions remain open?",
            "Analyze the benchmark results in context of what the method claims to achieve.",
            "Evaluate the experimental rigor and what the quantitative results actually demonstrate.",
            "Why is this approach effective compared to prior work?",
            "What tradeoffs are inherent in this design?",
            "What assumptions does this method rely on?",
            "Under what conditions might this approach fail?",
            "Analyze how the proposed components interact.",
            "Why do the reported results support the paper's claims?",
        ],
    },
    "limitations": {
        "concise": [
            "What limitations or future work directions are mentioned in this paper?",
            "Describe the limitations of the proposed approach and potential future work.",
            "What are the shortcomings or open challenges identified in this paper?",
            "What does the paper identify as areas for improvement or future research?",
            "Discuss the constraints and limitations of the method presented in this paper.",
        ],
        "technical": [
            "What technical constraints limit the applicability or scalability of this method?",
            "Describe the failure cases, edge conditions, and technical shortcomings reported.",
            "What computational, architectural, or data-related limitations does this method have?",
            "Detail the specific technical limitations and the open engineering challenges noted.",
            "What assumptions does this method rely on, and where do they break down?",
        ],
        "analytical": [
            "Critically examine the limitations: what does the paper acknowledge and what might be unstated?",
            "Analyze the gaps and open problems this work leaves unresolved.",
            "What are the most significant limitations and how do they constrain the method's impact?",
            "Examine both the acknowledged limitations and the implicit assumptions of this approach.",
            "Analyze the limitations and what future work would be necessary to overcome them.",
            "Why is this approach effective compared to prior work?",
            "What tradeoffs are inherent in this design?",
            "What assumptions does this method rely on?",
            "Under what conditions might this approach fail?",
            "Analyze how the proposed components interact.",
            "Why do the reported results support the paper's claims?",
        ],
    },
    "architecture": {
        "concise": [
            "Describe the model architecture proposed in this paper.",
            "What neural network architecture is introduced in this paper?",
            "Explain the architectural design choices and components of the proposed model.",
            "Describe the network structure and key design decisions in this paper.",
            "What is the overall architecture and how are its components organized?",
        ],
        "technical": [
            "Detail the architectural components, layer structure, and information flow of the proposed model.",
            "Describe the network topology, attention mechanisms, and module interactions in this architecture.",
            "What specific architectural innovations distinguish this model from prior designs?",
            "Explain the computational graph and design rationale for each major component.",
            "Describe the model's parameter structure, skip connections, and feature dimensions.",
        ],
        "analytical": [
            "Analyze the architectural design: what problems motivated each component choice?",
            "Critically examine the proposed architecture and the tradeoffs inherent in its design.",
            "What architectural decisions are central to this model's performance and why?",
            "Analyze the relationship between the architectural structure and the task it addresses.",
            "Examine the architectural novelty: what is genuinely new versus adapted from prior work?",
            "Why is this approach effective compared to prior work?",
            "What tradeoffs are inherent in this design?",
            "What assumptions does this method rely on?",
            "Under what conditions might this approach fail?",
            "Analyze how the proposed components interact.",
            "Why do the reported results support the paper's claims?",
        ],
    },
}

TASK_INSTRUCTIONS_FLAT: dict[str, list[str]] = {
    task: (
        TASK_INSTRUCTIONS[task]["concise"]
        + TASK_INSTRUCTIONS[task]["technical"]
        + TASK_INSTRUCTIONS[task]["analytical"]
    )
    for task in TASK_TYPES
}

STYLE_NAMES: list[str] = ["concise", "technical", "analytical"]

# Multi-context 3-section combos (hard)
MULTI_CONTEXT_COMBOS_3: list[tuple[str, ...]] = [
    ("abstract", "method", "results"),
    ("introduction", "architecture", "results"),
    ("method", "ablation", "conclusion"),
    ("abstract", "architecture", "results"),
    ("abstract", "method", "conclusion"),
    ("abstract", "method", "ablation"),
    ("introduction", "method", "results"),
    ("method", "implementation", "results"),
    ("abstract", "method", "overview"),
    ("introduction", "architecture", "ablation"),
    ("method", "overview", "results"),
    ("architecture", "implementation", "results"),
]

# Multi-context 2-section combos (medium)
MULTI_CONTEXT_COMBOS_2: list[tuple[str, ...]] = [
    ("abstract", "method"),
    ("abstract", "results"),
    ("introduction", "method"),
    ("method", "results"),
    ("architecture", "results"),
    ("method", "conclusion"),
    ("abstract", "architecture"),
    ("abstract", "conclusion"),
    ("method", "ablation"),
    ("introduction", "results"),
    ("introduction", "architecture"),
    ("abstract", "benchmark"),
    ("method", "implementation"),
    ("overview", "results"),
    ("architecture", "ablation"),
    ("introduction", "conclusion"),
]

CONTRASTIVE_ELIGIBLE_TASKS: list[str] = ["architecture", "benchmark", "methodology"]

# Architecture keywords — extended with latent/topology/interaction/optimization patterns
ARCH_KEYWORDS: list[str] = [
    # Core architecture terms
    "attention", "encoder", "decoder", "backbone", "transformer",
    "layer", "feature pyramid", "skip connection", "cross attention",
    "latent", "diffusion", "adapter", "projection", "embedding",
    "block", "head", "module", "convolutional", "residual", "normalization",
    "pooling", "upsampling", "downsampling", "network", "architecture",
    "branch", "mlp", "feed-forward", "self-attention", "cross-attention",
    "query", "key", "value", "patch", "token", "bottleneck",
    # Latent-space detection
    "latent space", "latent code", "latent representation", "latent vector",
    "variational", "vae", "codebook", "discrete representation",
    # Topology detection
    "graph neural", "gnn", "node feature", "edge feature", "hierarchical",
    "pyramid", "multi-scale", "multi-head", "topology",
    # Interaction patterns
    "cross-modal", "fusion", "gating", "routing", "mixture of experts",
    "sparse activation", "dynamic routing", "conditional computation",
    # Optimization flow
    "batch norm", "layer norm", "group norm", "weight sharing",
    "parameter efficient", "lora", "adapter tuning",
    # Vision-specific
    "convolution", "feature map", "receptive field", "fpn",
    "detection head", "segmentation head", "deformable", "spatial attention",
    "channel attention", "squeeze excitation", "depthwise", "pointwise",
]

# ── Section routing ───────────────────────────────────────────────────────────

_SECTION_NORMALIZE: dict[str, str] = {
    "abstract": "abstract",
    "introduction": "introduction",
    "intro": "introduction",
    "background": "background",
    "preliminaries": "background",
    "preliminary": "background",
    "related work": "related_work",
    "related": "related_work",
    "prior work": "related_work",
    "method": "method",
    "methods": "method",
    "methodology": "method",
    "approach": "method",
    "proposed method": "method",
    "our method": "method",
    "our approach": "method",
    "model": "method",
    "framework": "method",
    "architecture": "architecture",
    "network architecture": "architecture",
    "network": "architecture",
    "overview": "overview",
    "system overview": "overview",
    "implementation details": "implementation",
    "implementation": "implementation",
    "training details": "implementation",
    "experimental setup": "results",
    "experiments": "results",
    "experiment": "results",
    "experimental results": "results",
    "evaluation": "results",
    "results": "results",
    "quantitative results": "results",
    "ablation study": "ablation",
    "ablation studies": "ablation",
    "ablation": "ablation",
    "comparison": "ablation",
    "limitations": "limitations",
    "limitation": "limitations",
    "conclusion": "conclusion",
    "conclusions": "conclusion",
    "concluding remarks": "conclusion",
    "future work": "future_work",
    "future": "future_work",
    "discussion": "discussion",
    "supplementary": "supplementary",
    "appendix": "supplementary",
    "other": "other",
}

SECTION_TASK_MAP: dict[str, list[str]] = {
    "abstract":        ["summary"],
    "introduction":    ["summary", "architecture"],
    "background":      ["summary"],
    "method":          ["methodology", "architecture"],
    "architecture":    ["architecture", "methodology"],
    "overview":        ["architecture", "methodology"],
    "implementation":  ["methodology", "architecture"],
    "results":         ["benchmark"],
    "ablation":        ["benchmark"],
    "limitations":     ["limitations"],
    "conclusion":      ["limitations", "summary"],
    "future_work":     ["limitations"],
    "discussion":      ["limitations"],
}

# Priority order per task for section selection (best first)
TASK_SECTION_PRIORITY: dict[str, list[str]] = {
    "summary":      ["abstract", "introduction", "background", "conclusion", "overview"],
    "methodology":  ["method", "overview", "implementation", "architecture", "introduction"],
    "benchmark":    ["results", "ablation", "discussion", "conclusion"],
    "limitations":  ["limitations", "future_work", "discussion", "conclusion"],
    "architecture": ["architecture", "method", "overview", "implementation", "introduction"],
}

FALLBACK_KEYWORDS: dict[str, list[str]] = {
    "summary": [
        "propose", "present", "introduce", "contribution", "novel",
        "paper", "achieve", "method", "approach",
    ],
    "methodology": [
        "module", "layer", "encoder", "decoder", "loss", "function",
        "training", "architecture", "mechanism",
    ],
    "benchmark": [
        "accuracy", "performance", "metric", "dataset", "evaluate",
        "result", "comparison", "baseline",
    ],
    "limitations": [
        "limitation", "drawback", "cannot", "future", "challenge",
        "restricted", "not", "fail",
    ],
    "architecture": [
        "attention", "encoder", "decoder", "backbone", "transformer",
        "layer", "feature", "latent", "projection", "embedding",
        "block", "head", "residual", "normalization",
    ],
}

_SPLIT_RATIOS: dict[str, float] = {
    "train": 0.80,
    "val": 0.10,
    "test": 0.10,
}

_LENGTH_BUCKET_SHORT_MAX: int = 350
_LENGTH_BUCKET_MEDIUM_MAX: int = 700

# Artifact detection patterns
_CIT_PATTERN  = re.compile(r"([A-Z][a-z]+ et al\., \d{4}[;,]?\s*){3,}")
_UNKNOWN_WORD  = re.compile(r"[^\x00-\x7F]{4,}")
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


# ── Config ────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Config:
    project_root: Path
    input_file: Path
    output_dir: Path
    random_seed: int = 42
    train_ratio: float = 0.80
    val_ratio: float = 0.10
    test_ratio: float = 0.10
    min_context_chars: int = 300
    min_response_chars: int = 100
    max_context_chars: int = 4000
    max_response_chars: int = 2000
    max_abstract_chars: int = 600
    target_total: int = 3200
    task_target_pct: float = 0.20
    task_tolerance_pct: float = 0.05
    unknown_pid_tolerance: float = 0.01
    max_correction_passes: int = 3
    version: str = "v3"
    max_samples_per_paper: int = 10         # Raised from 6 to allow more diversity
    max_chunk_reuse: int = 3
    multi_context_target_pct: float = 0.22
    contrastive_target_pct: float = 0.07
    max_section_pct: float = 0.35
    template_tolerance: float = 0.10
    holdout_benchmark_pct: float = 0.05
    similarity_min_tokens: int = 5
    synthesis_min_ratio: float = 0.28
    synthesis_max_ratio: float = 0.55
    arch_keyword_threshold: float = 0.08    # Reduced from 0.12 for better recovery
    arch_keyword_threshold_hard: float = 0.045  # For latent/topology detection
    near_dup_threshold: float = 0.82        # L2 near-duplicate Jaccard threshold
    exact_dup_threshold: float = 0.95       # L1 exact duplicate threshold

    @property
    def target_per_task(self) -> int:
        return self.target_total // len(TASK_TYPES)

    def task_min(self, total: int) -> int:
        return int(total * (self.task_target_pct - self.task_tolerance_pct))

    def task_max(self, total: int) -> int:
        return int(total * (self.task_target_pct + self.task_tolerance_pct))


def make_config() -> Config:
    root = Path(__file__).resolve().parent.parent
    return Config(
        project_root=root,
        input_file=root / "DATA_COLLECTION" / "knowledge_base_final_v7_clean.jsonl",
        output_dir=root / "datasets" / "generated" / "arxiv_sft_v3",
    )


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class ChunkRecord:
    text: str
    paper_id: str
    paper_title: str
    chunk_id: str
    section: str
    section_raw: str
    chunk_index: int
    total_chunks: int
    is_important: bool

    @classmethod
    def from_raw(cls, row: dict[str, Any]) -> "ChunkRecord | None":
        text = (row.get("text") or row.get("raw_text") or "").strip()
        if not text:
            return None
        meta: dict[str, Any] = (
            row["metadata"] if isinstance(row.get("metadata"), dict) else {}
        )
        paper_id: str = (
            meta.get("paper_id")
            or meta.get("doc_id")
            or row.get("paper_id")
            or row.get("arxiv_id")
            or ""
        ).strip()
        paper_title: str = (meta.get("paper_title") or row.get("title") or "").strip()
        if not paper_id:
            if paper_title:
                paper_id = "title_" + stable_hash(paper_title)[:12]
            else:
                return None
        chunk_id: str = meta.get("chunk_id") or ""
        if not chunk_id:
            chunk_id = stable_hash(f"{paper_id}:{text[:64]}")[:24]
        section_raw: str = (meta.get("section") or "").strip().lower()
        section: str = normalize_section(section_raw)
        return cls(
            text=text,
            paper_id=paper_id,
            paper_title=paper_title,
            chunk_id=chunk_id,
            section=section,
            section_raw=section_raw,
            chunk_index=int(meta.get("chunk_index", 0)),
            total_chunks=int(meta.get("total_chunks", 1)),
            is_important=bool(meta.get("is_important", False)),
        )


@dataclass
class SFTSample:
    instruction: str
    context: str
    response: str
    paper_id: str
    chunk_id: str
    task_type: str
    style: str = "concise"
    difficulty: str = "easy"
    length_bucket: str = "medium"
    multi_context: bool = False
    is_contrastive: bool = False
    num_sections: int = 1
    section_combo: str = ""            # NEW: section combo signature for dedup
    _fingerprint: str = field(default="", repr=False, compare=False)

    def __post_init__(self) -> None:
        self._refresh_fingerprint()

    def _refresh_fingerprint(self) -> None:
        instr_h = stable_hash(self.instruction)[:8]
        resp_h  = stable_hash(self.response[:200])[:8]
        # Include section_combo and multi_context flag for proper dedup namespace
        combo_tag = self.section_combo or "std"
        mc_tag = "MC" if self.multi_context else ("CONTRA" if self.is_contrastive else "STD")
        self._fingerprint = stable_hash(
            f"{self.paper_id}:{self.task_type}:{instr_h}:{resp_h}:{combo_tag}:{mc_tag}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "instruction": self.instruction,
            "context": self.context,
            "response": self.response,
            "metadata": {
                "paper_id": self.paper_id,
                "chunk_id": self.chunk_id,
                "task_type": self.task_type,
                "source_type": "paper",
                "grounded": True,
                "confidence": 1.0,
                "version": "v3",
                "style": self.style,
                "difficulty": self.difficulty,
                "length_bucket": self.length_bucket,
                "multi_context": self.multi_context,
                "is_contrastive": self.is_contrastive,
                "num_sections": self.num_sections,
                "section_combo": self.section_combo,
            },
        }


@dataclass
class PaperGroup:
    paper_id: str
    paper_title: str
    sections: dict[str, list[ChunkRecord]] = field(
        default_factory=lambda: defaultdict(list)
    )

    def section_text(self, section: str, max_chars: int = 2000) -> str:
        chunks = sorted(
            self.sections.get(section, []),
            key=lambda c: c.chunk_index,
        )
        if not chunks:
            return ""
        combined = " ".join(c.text for c in chunks)
        return clean_text(combined, max_chars)

    def best_section_for_task(
        self, task_type: str, max_chars: int = 2000
    ) -> tuple[str, str, str]:
        priority = TASK_SECTION_PRIORITY.get(task_type, [])
        for section in priority:
            if section not in self.sections:
                continue
            text = self.section_text(section, max_chars)
            if text:
                chunk_id = self.sections[section][0].chunk_id
                return section, text, chunk_id

        for section, tasks in SECTION_TASK_MAP.items():
            if task_type not in tasks:
                continue
            if section in priority:
                continue
            if section not in self.sections:
                continue
            text = self.section_text(section, max_chars)
            if text:
                chunk_id = self.sections[section][0].chunk_id
                return section, text, chunk_id

        other = self.sections.get("other", [])
        if other:
            kws = FALLBACK_KEYWORDS.get(task_type, [])
            best = max(other, key=lambda c: keyword_score(c.text, kws))
            text = clean_text(best.text, max_chars)
            if text:
                return "other", text, best.chunk_id

        return "", "", ""

    @property
    def abstract_text(self) -> str:
        return self.section_text("abstract", 600)

    @property
    def available_sections(self) -> list[str]:
        return [s for s in self.sections if s != "other"]

    def title_tokens(self) -> set[str]:
        return set(re.findall(r"[a-z]{3,}", self.paper_title.lower()))

    def abstract_tokens(self) -> set[str]:
        ab = self.section_text("abstract", 500)
        return set(re.findall(r"[a-z]{4,}", ab.lower()))


@dataclass
class ValidationStats:
    total_samples: int
    task_distribution: dict[str, int]
    task_pct: dict[str, float]
    duplicate_count: int
    unknown_paper_id_count: int
    missing_fields_count: int
    schema_failure_count: int
    context_len_stats: dict[str, float]
    response_len_stats: dict[str, float]
    split_sizes: dict[str, int]
    passed: bool
    failures: list[str]


# ── Survivability tracker ─────────────────────────────────────────────────────

@dataclass
class SurvivabilityTracker:
    """
    Tracks sample counts and category distributions at each pipeline stage.
    Produces collapse diagnostics and survival ratio reports.
    """
    split_name: str
    stages: dict[str, int] = field(default_factory=dict)
    category_stages: dict[str, dict[str, int]] = field(default_factory=lambda: defaultdict(dict))
    deletion_causes: dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def _category_counts(self, samples: list[SFTSample]) -> dict[str, int]:
        return {
            "architecture": sum(1 for s in samples if s.task_type == "architecture"),
            "hard":         sum(1 for s in samples if s.difficulty == "hard"),
            "medium":       sum(1 for s in samples if s.difficulty == "medium"),
            "multi_context": sum(1 for s in samples if s.multi_context),
            "contrastive":  sum(1 for s in samples if s.is_contrastive),
        }

    def record(self, stage: str, samples: list[SFTSample]) -> None:
        self.stages[stage] = len(samples)
        self.category_stages[stage] = self._category_counts(samples)
        log.info(
            "[%s] Stage=%-28s  n=%4d  arch=%d  hard=%d  med=%d  mc=%d  contra=%d",
            self.split_name, stage, len(samples),
            self.category_stages[stage]["architecture"],
            self.category_stages[stage]["hard"],
            self.category_stages[stage]["medium"],
            self.category_stages[stage]["multi_context"],
            self.category_stages[stage]["contrastive"],
        )

    def record_deletion(self, cause: str, count: int) -> None:
        self.deletion_causes[cause] += count

    def report(self) -> dict[str, Any]:
        stage_list = list(self.stages.keys())
        survival_ratios: dict[str, float] = {}
        if stage_list:
            first_n = self.stages[stage_list[0]]
            for stage in stage_list[1:]:
                n = self.stages[stage]
                survival_ratios[stage] = round(n / max(first_n, 1), 3)

        # Category survival from first to last stage
        cat_survival: dict[str, float] = {}
        if len(stage_list) >= 2:
            first_cats = self.category_stages[stage_list[0]]
            last_cats  = self.category_stages[stage_list[-1]]
            for cat in ["architecture", "hard", "medium", "multi_context", "contrastive"]:
                first_n = first_cats.get(cat, 0)
                last_n  = last_cats.get(cat, 0)
                cat_survival[cat] = round(last_n / max(first_n, 1), 3)

        dominant_cause = max(self.deletion_causes, key=self.deletion_causes.get) if self.deletion_causes else "none"

        return {
            "split": self.split_name,
            "stage_counts": dict(self.stages),
            "category_stage_counts": {k: dict(v) for k, v in self.category_stages.items()},
            "survival_ratios": survival_ratios,
            "category_survival": cat_survival,
            "deletion_causes": dict(self.deletion_causes),
            "dominant_deletion_cause": dominant_cause,
        }


# ── Retention scorer ──────────────────────────────────────────────────────────

class RetentionScorer:
    """
    Computes a retention priority score for each sample.
    Higher score = higher priority to survive dedup and balancing.

    retention_score = rarity_score + entropy_score + curriculum_score
                    + structure_score + architecture_bonus
                    + multi_context_bonus + contrastive_bonus
    """

    # Task rarity base scores (inverted frequency to favor rare tasks)
    _TASK_RARITY: dict[str, float] = {
        "architecture": 2.0,
        "limitations":  1.5,
        "methodology":  1.2,
        "benchmark":    1.0,
        "summary":      0.5,
    }

    # Difficulty curriculum scores
    _DIFFICULTY_SCORE: dict[str, float] = {
        "hard":   3.0,
        "medium": 1.5,
        "easy":   0.0,
    }

    # Bonus scores
    _CONTRASTIVE_BONUS: float = 5.0
    _MC_HARD_BONUS: float = 3.0
    _MC_MEDIUM_BONUS: float = 2.0
    _MC_EASY_BONUS: float = 1.0
    _ARCH_BONUS: float = 2.0
    _ANALYTICAL_STYLE_BONUS: float = 0.5
    _MULTI_SECTION_BONUS: float = 0.3  # per extra section

    def score(self, sample: SFTSample) -> float:
        s = 0.0

        # Rarity score (based on task type)
        s += self._TASK_RARITY.get(sample.task_type, 1.0)

        # Curriculum score (difficulty)
        s += self._DIFFICULTY_SCORE.get(sample.difficulty, 0.0)

        # Structure score (multi-section bonus)
        if sample.num_sections > 1:
            s += self._MULTI_SECTION_BONUS * (sample.num_sections - 1)

        # Type bonuses
        if sample.is_contrastive:
            s += self._CONTRASTIVE_BONUS
        elif sample.multi_context:
            if sample.difficulty == "hard":
                s += self._MC_HARD_BONUS
            elif sample.difficulty == "medium":
                s += self._MC_MEDIUM_BONUS
            else:
                s += self._MC_EASY_BONUS
        elif sample.task_type == "architecture":
            s += self._ARCH_BONUS

        # Style bonus for analytical
        if sample.style == "analytical":
            s += self._ANALYTICAL_STYLE_BONUS

        return s

    def sort_by_priority(self, samples: list[SFTSample]) -> list[SFTSample]:
        """Sort samples by retention score descending (highest priority first)."""
        return sorted(samples, key=lambda s: (-self.score(s), s._fingerprint))


# ── Utility functions ─────────────────────────────────────────────────────────

def stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def normalize_section(raw: str) -> str:
    raw = raw.strip().lower()
    if raw in _SECTION_NORMALIZE:
        return _SECTION_NORMALIZE[raw]
    for key, val in _SECTION_NORMALIZE.items():
        if key and raw.startswith(key):
            return val
    for key, val in _SECTION_NORMALIZE.items():
        if key and key in raw:
            return val
    return "other"


def clean_text(text: str, max_chars: int) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    for sep in (". ", ".\n", "? ", "! "):
        idx = truncated.rfind(sep)
        if idx > max_chars * 0.70:
            return truncated[: idx + 1].strip()
    return truncated.strip()


def keyword_score(text: str, keywords: list[str]) -> float:
    if not keywords:
        return 0.0
    tl = text.lower()
    return sum(1 for kw in keywords if kw in tl) / len(keywords)


def assign_style(chunk_id: str, task_type: str) -> str:
    idx = int(stable_hash(f"style:{chunk_id}:{task_type}")[:4], 16) % 3
    return STYLE_NAMES[idx]


def assign_difficulty_preliminary(
    num_sections: int, is_contrastive: bool = False
) -> str:
    """
    Preliminary difficulty assignment at generation time.
    Will be overridden by assign_difficulty_dynamic() after synthesis.
    """
    if is_contrastive:
        return "hard"
    if num_sections == 1:
        return "easy"
    if num_sections == 2:
        return "medium"
    return "hard"


def assign_difficulty_dynamic(sample: SFTSample) -> str:
    """
    Dynamic difficulty assignment computed AFTER synthesis.
    Uses response features: length, section count, contrastive structure,
    architectural density, benchmark comparison density, instruction style.
    Replaces the static num_sections-based assignment.

    Targets: easy 45-55%, medium 25-40%, hard 10-18%
    """
    score = 0

    # Contrastive: always hard
    if sample.is_contrastive:
        return "hard"

    # Section count contribution
    if sample.num_sections >= 3:
        score += 3
    elif sample.num_sections == 2:
        score += 2

    # Response length contribution
    resp_len = len(sample.response)
    if resp_len > 1200:
        score += 2
    elif resp_len > 800:
        score += 1

    # Analytical instruction style
    sl = sample.instruction.lower()
    analytical_markers = [
        "analyze", "critically", "examine", "evaluate", "assess",
        "tradeoffs", "compare", "contrast", "relationship between",
        "why is", "what assumptions",
    ]
    if any(m in sl for m in analytical_markers):
        score += 0.5

    # Architecture density in response
    if sample.task_type == "architecture":
        arch_density = keyword_score(sample.response, ARCH_KEYWORDS[:20])
        if arch_density > 0.12:
            score += 0.5

    # Benchmark comparison density
    if sample.task_type == "benchmark":
        bench_markers = ["%", "accuracy", "map", "iou", "outperform", "surpass", "gain"]
        bench_count = sum(1 for m in bench_markers if m in sample.response.lower())
        if bench_count >= 4:
            score += 0.5

    # Multi-context base: always at least medium
    if sample.multi_context and score < 2:
        score = 2

    # Map score to difficulty
    if score >= 6:
        return "hard"
    elif score >= 3:
        return "medium"
    return "easy"


def pick_instruction(task_type: str, chunk_id: str, style: str | None = None) -> str:
    if style and style in TASK_INSTRUCTIONS.get(task_type, {}):
        templates = TASK_INSTRUCTIONS[task_type][style]
    else:
        templates = TASK_INSTRUCTIONS_FLAT[task_type]
    idx = int(stable_hash(f"instr:{chunk_id}:{task_type}:{style}")[:4], 16) % len(templates)
    return templates[idx]


def compute_length_bucket(response: str) -> str:
    n = len(response)
    if n <= _LENGTH_BUCKET_SHORT_MAX:
        return "short"
    if n <= _LENGTH_BUCKET_MEDIUM_MAX:
        return "medium"
    return "long"


def compute_lexical_overlap(text_a: str, text_b: str) -> float:
    """Token-level Jaccard overlap between two texts (3+ char lowercase tokens)."""
    ta = set(re.findall(r"\b[a-z]{3,}\b", text_a.lower()))
    tb = set(re.findall(r"\b[a-z]{3,}\b", text_b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(len(ta), len(tb))


def compute_token_jaccard(text_a: str, text_b: str) -> float:
    """Token-level Jaccard for near-duplicate detection."""
    ta = set(re.findall(r"\b[a-z]{3,}\b", text_a.lower()))
    tb = set(re.findall(r"\b[a-z]{3,}\b", text_b.lower()))
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    union = len(ta | tb)
    return inter / union if union else 0.0


# ── Response synthesis (deterministic, no LLM) ───────────────────────────────

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CITATION_RE   = re.compile(r"\[\d+\]|\(\d{4}\)|et al\.")


def _sentence_keep_score(sentence: str, task_type: str) -> float:
    """Score a sentence for retention during deterministic synthesis."""
    sl = sentence.lower().strip()
    score = 1.0

    # Universal penalties
    if _CITATION_RE.search(sentence):
        score -= 0.35  # Reduced from 0.45 — citations still carry info
    if len(sentence) < 25:
        score -= 0.35
    if re.match(r"^(table|figure|fig\.|tab\.)", sl):
        score -= 0.50
    if re.search(r"\b(see|refer to|as shown in|in figure|in table)\b", sl):
        score -= 0.20

    if task_type == "summary":
        boost_kws = [
            "we propose", "we present", "we introduce", "novel", "contribution",
            "in this paper", "our method", "our approach", "achieves", "demonstrates",
            "state-of-the-art", "outperform", "addresses", "problem",
        ]
        reduce_kws = ["for instance", "for example", "such as", "e.g.", "i.e."]
        for kw in boost_kws:
            if kw in sl:
                score += 0.40
        for kw in reduce_kws:
            if kw in sl:
                score -= 0.15

    elif task_type == "methodology":
        boost_kws = [
            "module", "layer", "encoder", "decoder", "loss", "training",
            "architecture", "function", "compute", "concatenat", "aggregat",
            "transform", "predict", "extract", "backbone", "embed", "attention",
            "cross-attention", "projection", "mechanism",
        ]
        reduce_kws = [
            "in previous work", "prior methods", "existing approaches", "traditionally",
        ]
        for kw in boost_kws:
            if kw in sl:
                score += 0.30
        for kw in reduce_kws:
            if kw in sl:
                score -= 0.25

    elif task_type == "benchmark":
        boost_kws = [
            "accuracy", "map", "iou", "fid", "psnr", "ssim", "achieve",
            "outperform", "improve", "surpass", "state-of-the-art",
            "dataset", "metric", "benchmark", "compare", "result",
            "performance", "%", "gain", "improvement",
        ]
        reduce_kws = ["we use", "we split", "we sample", "we randomly", "for each epoch"]
        for kw in boost_kws:
            if kw in sl:
                score += 0.40
        for kw in reduce_kws:
            if kw in sl:
                score -= 0.18

    elif task_type == "limitations":
        boost_kws = [
            "limitation", "drawback", "cannot", "unable", "fail", "struggle",
            "future work", "future direction", "not addressed", "restricted",
            "does not", "open challenge", "promising direction", "beyond scope",
        ]
        for kw in boost_kws:
            if kw in sl:
                score += 0.50

    elif task_type == "architecture":
        boost_kws = [
            "attention", "encoder", "decoder", "backbone", "transformer",
            "layer", "feature", "skip connection", "cross attention",
            "latent", "projection", "embedding", "block", "head",
            "downsampling", "upsampling", "residual", "normalization",
            "branch", "mlp", "patch", "token", "query", "key", "value",
            "topology", "fusion", "gating", "routing",
        ]
        for kw in boost_kws:
            if kw in sl:
                score += 0.38
        reduce_kws = [
            "figure", "table", "shown in", "we use", "as illustrated",
        ]
        for kw in reduce_kws:
            if kw in sl:
                score -= 0.20  # Reduced from 0.25

    return score


def synthesize_response(
    text: str,
    task_type: str,
    min_ratio: float = 0.40,
    max_ratio: float = 0.75,
    min_chars: int = 100,
) -> str:
    """
    Deterministically compress a response to 40–75% of original length.
    Uses sentence-level scoring per task type. No LLM, no paraphrasing.
    Returns original text if synthesis would violate min_chars constraint.
    """
    if not text or len(text) < min_chars * 2:
        return text

    sentences = _SENT_SPLIT_RE.split(text.strip())
    if len(sentences) <= 2:
        target = max(min_chars, int(len(text) * max_ratio))
        return clean_text(text, target)

    scored = [(i, _sentence_keep_score(s, task_type), s) for i, s in enumerate(sentences)]
    scored_by_score = sorted(scored, key=lambda x: -x[1])

    target_len = int(len(text) * max_ratio)
    min_len    = int(len(text) * min_ratio)

    selected_indices: set[int] = set()
    current_len = 0

    # Always include first sentence
    selected_indices.add(0)
    current_len += len(sentences[0])

    if len(sentences) > 4:
        selected_indices.add(len(sentences) // 2)

    for idx, score, sent in scored_by_score:
        if idx == 0:
            continue
        if current_len >= target_len:
            break
        selected_indices.add(idx)
        current_len += len(sent) + 1

    last_idx = len(sentences) - 1
    if (last_idx not in selected_indices
            and current_len + len(sentences[last_idx]) <= target_len * 1.1):
        selected_indices.add(last_idx)

    ordered = [sentences[i] for i in sorted(selected_indices)]

    if len(ordered) > 4:
        first = ordered[0]
        middle = ordered[1:-1]
        last = ordered[-1]

        rng = random.Random(stable_hash(text)[:8])
        rng.shuffle(middle)

        result_sents = [first] + middle + [last]
    else:
        result_sents = ordered

    result = " ".join(result_sents).strip()

    if len(result) > target_len:
        result = clean_text(result, target_len)
    if len(result) < min_len or len(result) < min_chars:
        return text

    return result


def synthesize_multi_context_response(
    section_texts: list[tuple[str, str]],
    task_type: str,
    cfg: Config,
) -> str:
    """
    Synthesize a structured multi-context response.
    Each section is synthesized independently, then joined with [SECTION] headers.
    Preserves section hierarchy, reasoning flow, and section diversity.
    """
    parts: list[str] = []
    for section_name, section_text in section_texts:
        if not section_text.strip():
            continue
        # Per-section synthesis with relaxed ratios to preserve content
        synth_section = synthesize_response(
            section_text,
            task_type,
            min_ratio=0.40,   # More conservative — preserve more per section
            max_ratio=0.72,
            min_chars=60,
        )
        if not synth_section.strip():
            synth_section = clean_text(section_text, cfg.max_response_chars // 3)
        header = section_name.replace("_", " ").upper()
        parts.append(f"[{header}]\n{synth_section}")

    if not parts:
        return ""

    result = "\n\n".join(parts)
    return clean_text(result, cfg.max_response_chars)


def _synthesize_contrastive_response(text: str, task_type: str, cfg: Config) -> str:
    """Synthesize contrastive response by compressing each paper's section separately."""
    parts = re.split(r"(Paper B differs by:)", text, maxsplit=1)
    if len(parts) >= 3:
        part_a = parts[0].strip()
        label_b = parts[1]
        part_b = parts[2].strip()
        synth_a = synthesize_response(
            part_a, task_type,
            min_ratio=cfg.synthesis_min_ratio,
            max_ratio=cfg.synthesis_max_ratio,
            min_chars=50,
        )
        synth_b = synthesize_response(
            part_b, task_type,
            min_ratio=cfg.synthesis_min_ratio,
            max_ratio=cfg.synthesis_max_ratio,
            min_chars=50,
        )
        return f"{synth_a}\n\n{label_b} {synth_b}"
    return synthesize_response(
        text, task_type,
        min_ratio=cfg.synthesis_min_ratio,
        max_ratio=cfg.synthesis_max_ratio,
        min_chars=cfg.min_response_chars,
    )


def apply_response_synthesis(
    samples: list[SFTSample],
    cfg: Config,
) -> list[SFTSample]:
    """
    Apply deterministic synthesis to all sample responses.
    Multi-context: per-section synthesis with structured [SECTION] format.
    Contrastive: half-split synthesis.
    Standard: sentence-scoring synthesis.
    """
    result: list[SFTSample] = []
    dropped = 0
    for s in samples:
        if s.multi_context and s.section_combo:
            # Re-synthesize: parse section combo from section_combo field
            # The response was set during generation — apply synthesis preserving structure
            synth = synthesize_response(
                s.response,
                s.task_type,
                min_ratio=0.55,
                max_ratio=0.88,
                min_chars=cfg.min_response_chars,
            )
        elif s.is_contrastive:
            synth = _synthesize_contrastive_response(s.response, s.task_type, cfg)
        else:
            synth = synthesize_response(
                s.response,
                s.task_type,
                min_ratio=cfg.synthesis_min_ratio,
                max_ratio=cfg.synthesis_max_ratio,
                min_chars=cfg.min_response_chars,
            )

        if len(synth) < cfg.min_response_chars:
            dropped += 1
            continue
        s.response = synth
        s.length_bucket = compute_length_bucket(synth)
        s._refresh_fingerprint()
        result.append(s)
    if dropped:
        log.info(
            "Synthesis: dropped %d samples (response too short after synthesis)", dropped
        )
    return result


# ── Artifact filtering (strict for corrupted, relaxed for valid hard samples) ─

def _ratio(text: str, char_class_fn) -> float:
    if not text:
        return 0.0
    return sum(1 for c in text if char_class_fn(c)) / len(text)


def _repeated_token_ratio(text: str) -> float:
    tokens = text.split()
    if len(tokens) < 4:
        return 0.0
    counts = Counter(tokens)
    most_common_count = counts.most_common(1)[0][1]
    return most_common_count / len(tokens)


def _max_single_token_repetition_rate(text: str) -> float:
    """Return most-common token as fraction of total tokens (not raw count)."""
    tokens = text.split()
    if not tokens:
        return 0.0
    counts = Counter(tokens)
    most_common_count = counts.most_common(1)[0][1]
    return most_common_count / len(tokens)


def is_artifact(text: str) -> bool:
    """Detect corrupted/malformed text. NOT used to penalize long valid responses."""
    if _CIT_PATTERN.search(text):
        return True
    if _UNKNOWN_WORD.search(text):
        return True
    if _CONTROL_CHARS.search(text):
        return True
    if _ratio(text, str.isdigit) > 0.25:
        return True
    if _ratio(text, lambda c: not c.isalnum() and not c.isspace()) > 0.22:
        return True
    if _ratio(text, str.isupper) > 0.45:
        return True
    # FIXED: Use proportional rate instead of raw count > 5
    # Normal prose: "the" ≈ 5-8% of tokens. Threshold at 18% catches pathological repetition.
    if _repeated_token_ratio(text) > 0.18:
        return True
    # FIXED: Use token rate instead of raw count to avoid killing long responses
    if _max_single_token_repetition_rate(text) > 0.12:
        return True
    return False


def is_artifact_strict(text: str) -> bool:
    """Strictest version — only catches truly corrupted / OCR garbage."""
    if _UNKNOWN_WORD.search(text):
        return True
    if _CONTROL_CHARS.search(text):
        return True
    if _ratio(text, str.isdigit) > 0.35:
        return True
    if _ratio(text, lambda c: not c.isalnum() and not c.isspace()) > 0.30:
        return True
    if _ratio(text, str.isupper) > 0.55:
        return True
    return False


# ── Paper similarity ──────────────────────────────────────────────────────────

def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def compute_paper_similarity(
    papers: dict[str, PaperGroup],
    min_shared: int = 5,
    top_k: int = 3,
) -> dict[str, list[str]]:
    pids = sorted(papers.keys())
    token_sets: dict[str, set[str]] = {
        pid: papers[pid].title_tokens() | papers[pid].abstract_tokens()
        for pid in pids
    }
    similarity_map: dict[str, list[str]] = {}
    for i, pid_a in enumerate(pids):
        scores: list[tuple[float, str]] = []
        tokens_a = token_sets[pid_a]
        for j, pid_b in enumerate(pids):
            if i == j:
                continue
            tokens_b = token_sets[pid_b]
            shared = len(tokens_a & tokens_b)
            if shared < min_shared:
                continue
            jac = _jaccard(tokens_a, tokens_b)
            if jac > 0.0:
                scores.append((jac, pid_b))
        scores.sort(key=lambda t: (-t[0], t[1]))
        similarity_map[pid_a] = [pid for _, pid in scores[:top_k]]
    return similarity_map


# ── I/O helpers ───────────────────────────────────────────────────────────────

def load_corpus(path: Path) -> list[ChunkRecord]:
    if not path.exists():
        raise FileNotFoundError(
            f"Corpus file not found: {path}\n"
            "Ensure knowledge_base_final_v7_clean.jsonl exists under DATA_COLLECTION/."
        )
    records: list[ChunkRecord] = []
    artifact_rejected = 0
    parse_errors = 0
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                rec = ChunkRecord.from_raw(row)
                if rec is None:
                    continue
                if is_artifact(rec.text):
                    artifact_rejected += 1
                    continue
                records.append(rec)
            except json.JSONDecodeError as exc:
                parse_errors += 1
                if parse_errors <= 10:
                    log.warning("JSON parse error at line %d: %s", lineno, exc)
            except Exception as exc:
                parse_errors += 1
                if parse_errors <= 10:
                    log.warning("Record error at line %d: %s", lineno, exc)
    log.info(
        "Corpus loaded: %d records | artifact_rejected=%d | parse_errors=%d | source=%s",
        len(records), artifact_rejected, parse_errors, path.name,
    )
    return records


def save_jsonl(samples: list[SFTSample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")
    log.info("Saved %d samples → %s", len(samples), path)


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    log.info("Saved JSON → %s", path)


# ── Corpus processing ─────────────────────────────────────────────────────────

def group_by_paper(records: list[ChunkRecord]) -> dict[str, PaperGroup]:
    groups: dict[str, PaperGroup] = {}
    for rec in records:
        pid = rec.paper_id
        if pid not in groups:
            groups[pid] = PaperGroup(paper_id=pid, paper_title=rec.paper_title)
        if not groups[pid].paper_title and rec.paper_title:
            groups[pid].paper_title = rec.paper_title
        groups[pid].sections[rec.section].append(rec)
    log.info("Grouped %d chunks into %d unique papers", len(records), len(groups))
    return groups


# ── Paper-level split ─────────────────────────────────────────────────────────

def paper_level_split(
    all_paper_ids: list[str],
    cfg: Config,
    rng: random.Random,
) -> tuple[list[str], list[str], list[str], list[str]]:
    pids = sorted(all_paper_ids)
    rng_local = random.Random(cfg.random_seed)
    rng_local.shuffle(pids)
    n = len(pids)
    n_benchmark = max(1, int(n * cfg.holdout_benchmark_pct))
    remainder = pids[n_benchmark:]
    n_rem   = len(remainder)
    n_train = int(n_rem * cfg.train_ratio)
    n_val   = int(n_rem * cfg.val_ratio)
    benchmark_pids = pids[:n_benchmark]
    train_pids     = remainder[:n_train]
    val_pids       = remainder[n_train: n_train + n_val]
    test_pids      = remainder[n_train + n_val:]
    log.info(
        "Paper split: total=%d  benchmark=%d  train=%d  val=%d  test=%d",
        n, len(benchmark_pids), len(train_pids), len(val_pids), len(test_pids),
    )
    return benchmark_pids, train_pids, val_pids, test_pids


# ── Context construction ──────────────────────────────────────────────────────

def build_context(
    *,
    paper_title: str,
    section_label: str,
    section_text: str,
    abstract_text: str,
    max_chars: int,
) -> str:
    parts: list[str] = [f"Title: {paper_title}"]
    if abstract_text and section_label not in ("abstract", "introduction", "background"):
        ab = clean_text(abstract_text, 500)
        parts.append(f"\nAbstract:\n{ab}")
    if section_label and section_label not in ("other", ""):
        label_display = section_label.replace("_", " ").title()
        parts.append(f"\n{label_display}:\n{section_text}")
    else:
        parts.append(f"\nContent:\n{section_text}")
    return clean_text("\n".join(parts), max_chars)


def build_multi_section_context(
    *,
    paper_title: str,
    sections: list[tuple[str, str]],
    max_chars: int,
) -> str:
    """Build context for multi-section samples with clear section headers."""
    parts: list[str] = [f"Title: {paper_title}"]
    for section_label, section_text in sections:
        label_display = section_label.replace("_", " ").title()
        parts.append(f"\n{label_display}:\n{section_text}")
    return clean_text("\n".join(parts), max_chars)


def build_contrastive_context(
    *,
    paper_a: PaperGroup,
    paper_b: PaperGroup,
    task_type: str,
    max_chars: int,
    cfg: Config,
) -> str:
    section_a, text_a, _ = paper_a.best_section_for_task(
        task_type, cfg.max_response_chars // 2
    )
    section_b, text_b, _ = paper_b.best_section_for_task(
        task_type, cfg.max_response_chars // 2
    )
    if not text_a or not text_b:
        return ""
    lab_a = section_a.replace("_", " ").title() if section_a else "Content"
    lab_b = section_b.replace("_", " ").title() if section_b else "Content"
    parts = [
        f"Paper A: {paper_a.paper_title}",
        f"\n{lab_a} (Paper A):\n{text_a}",
        f"\nPaper B: {paper_b.paper_title}",
        f"\n{lab_b} (Paper B):\n{text_b}",
    ]
    return clean_text("\n".join(parts), max_chars)


_CONTRASTIVE_INSTRUCTIONS: dict[str, list[str]] = {
    "architecture": [
        "Compare the neural architectures proposed in Paper A and Paper B.",
        "How do the architectural designs in these two papers differ?",
        "Describe the key architectural differences between the two proposed models.",
        "What architectural choices distinguish Paper A from Paper B?",
        "Contrast the model structures and design decisions in these two papers.",
    ],
    "benchmark": [
        "Compare the experimental evaluation setups and results in Paper A and Paper B.",
        "How do the benchmark results and evaluation protocols differ between these papers?",
        "Contrast the datasets, metrics, and quantitative results in Paper A and Paper B.",
        "What do the benchmark results reveal about the relative strengths of these two methods?",
        "Summarize and compare the experimental findings from Paper A and Paper B.",
    ],
    "methodology": [
        "Compare the methodological approaches in Paper A and Paper B.",
        "How do the proposed methods in these two papers differ technically?",
        "Contrast the algorithmic choices and design decisions in Paper A and Paper B.",
        "What are the key methodological differences between these two approaches?",
        "Analyze the similarities and differences in the methods proposed by Paper A and Paper B.",
    ],
}


def _pick_contrastive_instruction(task_type: str, chunk_id: str) -> str:
    templates = _CONTRASTIVE_INSTRUCTIONS.get(
        task_type, TASK_INSTRUCTIONS_FLAT.get(task_type, [])
    )
    if not templates:
        templates = TASK_INSTRUCTIONS_FLAT["summary"]
    idx = int(stable_hash(f"contra:{chunk_id}:{task_type}")[:4], 16) % len(templates)
    return templates[idx]


# ── Per-split target computation ──────────────────────────────────────────────

def get_split_targets(cfg: Config, split_name: str) -> dict[str, int]:
    ratio = _SPLIT_RATIOS.get(split_name, 0.10)
    total = max(50, int(cfg.target_total * ratio))
    multi = int(total * cfg.multi_context_target_pct)
    contra = int(total * cfg.contrastive_target_pct) if split_name == "train" else 0
    standard = max(5 * len(TASK_TYPES), total - multi - contra)
    per_task = max(5, standard // len(TASK_TYPES))
    return {
        "total": total,
        "multi": multi,
        "contrastive": contra,
        "standard": standard,
        "per_task": per_task,
    }


# ── Sample generation ─────────────────────────────────────────────────────────

def _make_sample(
    *,
    paper: PaperGroup,
    task_type: str,
    section_label: str,
    section_text: str,
    chunk_id: str,
    cfg: Config,
    style: str | None = None,
    multi_context: bool = False,
    num_sections: int = 1,
    is_contrastive: bool = False,
    instruction_override: str | None = None,
    section_combo: str = "",
) -> SFTSample | None:
    if len(section_text) < cfg.min_response_chars:
        return None
    response = clean_text(section_text, cfg.max_response_chars)
    if len(response) < cfg.min_response_chars:
        return None
    context = build_context(
        paper_title=paper.paper_title,
        section_label=section_label,
        section_text=section_text,
        abstract_text=paper.abstract_text,
        max_chars=cfg.max_context_chars,
    )
    if len(context) < cfg.min_context_chars:
        return None
    resolved_style = style or assign_style(chunk_id, task_type)
    instruction = instruction_override or pick_instruction(task_type, chunk_id, resolved_style)
    # Preliminary difficulty — will be overridden by assign_difficulty_dynamic after synthesis
    difficulty = assign_difficulty_preliminary(num_sections, is_contrastive)
    return SFTSample(
        instruction=instruction,
        context=context,
        response=response,
        paper_id=paper.paper_id,
        chunk_id=chunk_id,
        task_type=task_type,
        style=resolved_style,
        difficulty=difficulty,
        length_bucket=compute_length_bucket(response),
        multi_context=multi_context,
        is_contrastive=is_contrastive,
        num_sections=num_sections,
        section_combo=section_combo,
    )


def generate_paper_level(
    papers: dict[str, PaperGroup],
    cfg: Config,
    seen: set[str],
    chunk_usage: dict[str, int],
) -> list[SFTSample]:
    samples: list[SFTSample] = []
    for paper in papers.values():
        if not paper.paper_title:
            continue
        for task_type in TASK_TYPES:
            section_label, section_text, chunk_id = paper.best_section_for_task(
                task_type, cfg.max_response_chars
            )
            if not section_text:
                continue
            if chunk_usage.get(chunk_id, 0) >= cfg.max_chunk_reuse:
                continue
            style = assign_style(chunk_id, task_type)
            fp = stable_hash(f"{paper.paper_id}:{task_type}:{chunk_id}:{style}:pl")
            if fp in seen:
                continue
            sample = _make_sample(
                paper=paper,
                task_type=task_type,
                section_label=section_label,
                section_text=section_text,
                chunk_id=chunk_id,
                cfg=cfg,
                style=style,
                num_sections=1,
            )
            if sample:
                seen.add(fp)
                chunk_usage[chunk_id] = chunk_usage.get(chunk_id, 0) + 1
                samples.append(sample)
    log.info("Paper-level pass: %d samples from %d papers", len(samples), len(papers))
    return samples


def generate_chunk_level(
    papers: dict[str, PaperGroup],
    cfg: Config,
    seen: set[str],
    chunk_usage: dict[str, int],
) -> list[SFTSample]:
    samples: list[SFTSample] = []
    for paper in papers.values():
        if not paper.paper_title:
            continue
        for section, chunks in paper.sections.items():
            task_types = SECTION_TASK_MAP.get(section, [])
            if not task_types:
                continue
            for chunk in chunks:
                if is_artifact(chunk.text):
                    continue
                chunk_text = clean_text(chunk.text, cfg.max_response_chars)
                if len(chunk_text) < cfg.min_response_chars:
                    continue
                for task_type in task_types:
                    if chunk_usage.get(chunk.chunk_id, 0) >= cfg.max_chunk_reuse:
                        continue
                    style = assign_style(chunk.chunk_id, task_type)
                    fp = stable_hash(
                        f"{chunk.paper_id}:{task_type}:{chunk.chunk_id}:{style}:cl"
                    )
                    if fp in seen:
                        continue
                    context = build_context(
                        paper_title=paper.paper_title,
                        section_label=section,
                        section_text=chunk_text,
                        abstract_text=paper.abstract_text,
                        max_chars=cfg.max_context_chars,
                    )
                    if len(context) < cfg.min_context_chars:
                        continue
                    sample = SFTSample(
                        instruction=pick_instruction(task_type, chunk.chunk_id, style),
                        context=context,
                        response=chunk_text,
                        paper_id=chunk.paper_id,
                        chunk_id=chunk.chunk_id,
                        task_type=task_type,
                        style=style,
                        difficulty=assign_difficulty_preliminary(1, False),
                        length_bucket=compute_length_bucket(chunk_text),
                        multi_context=False,
                        is_contrastive=False,
                        num_sections=1,
                        section_combo="",
                    )
                    seen.add(fp)
                    chunk_usage[chunk.chunk_id] = chunk_usage.get(chunk.chunk_id, 0) + 1
                    samples.append(sample)
    log.info("Chunk-level pass: %d samples", len(samples))
    return samples


def generate_architecture_recovery(
    papers: dict[str, PaperGroup],
    cfg: Config,
    seen: set[str],
    chunk_usage: dict[str, int],
) -> list[SFTSample]:
    """
    Generate extra architecture samples from method/overview/implementation/
    introduction sections via architecture keyword scoring.
    v3: Threshold reduced to 0.06 (from 0.12), extended keyword set.
    Also includes a hard-recovery pass at 0.03 for latent/topology patterns.
    Target: 16–22% architecture samples.
    """
    samples: list[SFTSample] = []
    task_type = "architecture"

    for paper in papers.values():
        if not paper.paper_title:
            continue
        for section in [
            "method", "overview", "implementation", "introduction",
            "related_work", "background",
        ]:
            for chunk in paper.sections.get(section, []):
                if is_artifact(chunk.text):
                    continue
                score = keyword_score(chunk.text, ARCH_KEYWORDS)
                if score < cfg.arch_keyword_threshold:
                    # Hard recovery: lower threshold for latent/topology patterns
                    if score < cfg.arch_keyword_threshold_hard:
                        continue
                    # Only include if specifically latent-space or topology keywords present
                    latent_kws = [
                        "latent", "diffusion", "vae", "codebook",
                        "graph neural", "gnn", "topology", "hierarchical",
                        "mixture of experts", "moe", "routing",
                    ]
                    if not any(kw in chunk.text.lower() for kw in latent_kws):
                        continue
                if chunk_usage.get(chunk.chunk_id, 0) >= cfg.max_chunk_reuse:
                    continue
                chunk_text = clean_text(chunk.text, cfg.max_response_chars)
                if len(chunk_text) < cfg.min_response_chars:
                    continue
                style = assign_style(chunk.chunk_id, task_type)
                fp = stable_hash(
                    f"{chunk.paper_id}:{task_type}:{chunk.chunk_id}:{style}:arch_rec"
                )
                if fp in seen:
                    continue
                context = build_context(
                    paper_title=paper.paper_title,
                    section_label=section,
                    section_text=chunk_text,
                    abstract_text=paper.abstract_text,
                    max_chars=cfg.max_context_chars,
                )
                if len(context) < cfg.min_context_chars:
                    continue
                sample = SFTSample(
                    instruction=pick_instruction(task_type, chunk.chunk_id, style),
                    context=context,
                    response=chunk_text,
                    paper_id=chunk.paper_id,
                    chunk_id=chunk.chunk_id,
                    task_type=task_type,
                    style=style,
                    difficulty=assign_difficulty_preliminary(1, False),
                    length_bucket=compute_length_bucket(chunk_text),
                    multi_context=False,
                    is_contrastive=False,
                    num_sections=1,
                    section_combo="",
                )
                seen.add(fp)
                chunk_usage[chunk.chunk_id] = chunk_usage.get(chunk.chunk_id, 0) + 1
                samples.append(sample)

    log.info("Architecture recovery pass: %d samples", len(samples))
    return samples


def generate_multi_context(
    papers: dict[str, PaperGroup],
    cfg: Config,
    seen: set[str],
    chunk_usage: dict[str, int],
    target: int,
) -> list[SFTSample]:
    """
    Generate multi-section synthesis samples.
    v3: Structured [SECTION_NAME] response format preserves section hierarchy.
    Section-aware combo signatures prevent false-positive dedup collisions.
    """
    samples: list[SFTSample] = []
    ordered_pids = sorted(papers.keys())

    for pid in ordered_pids:
        if len(samples) >= target * 2:
            break
        paper = papers[pid]
        if not paper.paper_title:
            continue
        avail = paper.available_sections

        # 3-section combos (hard)
        for combo in MULTI_CONTEXT_COMBOS_3:
            if len(samples) >= target * 2:
                break
            secs = [s for s in combo if s in avail]
            if len(secs) < 3:
                continue
            texts = [
                (s, paper.section_text(s, cfg.max_response_chars // 3))
                for s in secs
            ]
            texts = [(s, t) for s, t in texts if len(t) >= cfg.min_response_chars // 2]
            if len(texts) < 3:
                continue

            # v3: Structured response format
            response = synthesize_multi_context_response(texts, "methodology", cfg)
            if len(response) < cfg.min_response_chars:
                # Fallback: joined sections with headers
                response = "\n\n".join(
                    f"[{s.upper()}]\n{t}" for s, t in texts
                )
                response = clean_text(response, cfg.max_response_chars)
            if len(response) < cfg.min_response_chars:
                continue

            context = build_multi_section_context(
                paper_title=paper.paper_title,
                sections=texts,
                max_chars=cfg.max_context_chars,
            )
            if len(context) < cfg.min_context_chars:
                continue

            task_type = _infer_task_for_combo([s for s, _ in texts])
            combo_key = "_".join(s for s, _ in texts)
            chunk_id = stable_hash(f"multi3:{pid}:{combo_key}")[:24]
            style = assign_style(chunk_id, task_type)
            # Section-aware fingerprint includes combo_key to avoid collision
            fp = stable_hash(f"MULTI3:{pid}:{task_type}:{combo_key}:{style}")
            if fp in seen:
                continue
            sample = SFTSample(
                instruction=pick_instruction(task_type, chunk_id, style),
                context=context,
                response=response,
                paper_id=pid,
                chunk_id=chunk_id,
                task_type=task_type,
                style=style,
                difficulty=assign_difficulty_preliminary(3, False),
                length_bucket=compute_length_bucket(response),
                multi_context=True,
                is_contrastive=False,
                num_sections=3,
                section_combo=combo_key,
            )
            seen.add(fp)
            samples.append(sample)

        # 2-section combos (medium)
        for combo in MULTI_CONTEXT_COMBOS_2:
            if len(samples) >= target * 2:
                break
            secs = [s for s in combo if s in avail]
            if len(secs) < 2:
                continue
            texts = [
                (s, paper.section_text(s, cfg.max_response_chars // 2))
                for s in secs
            ]
            texts = [(s, t) for s, t in texts if len(t) >= cfg.min_response_chars // 2]
            if len(texts) < 2:
                continue

            # v3: Structured response format
            response = synthesize_multi_context_response(texts, "methodology", cfg)
            if len(response) < cfg.min_response_chars:
                response = "\n\n".join(
                    f"[{s.upper()}]\n{t}" for s, t in texts
                )
                response = clean_text(response, cfg.max_response_chars)
            if len(response) < cfg.min_response_chars:
                continue

            context = build_multi_section_context(
                paper_title=paper.paper_title,
                sections=texts,
                max_chars=cfg.max_context_chars,
            )
            if len(context) < cfg.min_context_chars:
                continue

            task_type = _infer_task_for_combo([s for s, _ in texts])
            combo_key = "_".join(s for s, _ in texts)
            chunk_id = stable_hash(f"multi2:{pid}:{combo_key}")[:24]
            style = assign_style(chunk_id, task_type)
            fp = stable_hash(f"MULTI2:{pid}:{task_type}:{combo_key}:{style}")
            if fp in seen:
                continue
            sample = SFTSample(
                instruction=pick_instruction(task_type, chunk_id, style),
                context=context,
                response=response,
                paper_id=pid,
                chunk_id=chunk_id,
                task_type=task_type,
                style=style,
                difficulty=assign_difficulty_preliminary(2, False),
                length_bucket=compute_length_bucket(response),
                multi_context=True,
                is_contrastive=False,
                num_sections=2,
                section_combo=combo_key,
            )
            seen.add(fp)
            samples.append(sample)

    log.info("Multi-context pass: %d samples (target %d)", len(samples), target)
    return samples


def _infer_task_for_combo(sections: list[str]) -> str:
    task_votes: dict[str, int] = defaultdict(int)
    for sec in sections:
        for task in SECTION_TASK_MAP.get(sec, []):
            task_votes[task] += 1
    if task_votes:
        return max(task_votes, key=lambda t: (task_votes[t], t))
    return "summary"


def generate_contrastive(
    papers: dict[str, PaperGroup],
    cfg: Config,
    seen: set[str],
    similarity_map: dict[str, list[str]],
    target: int,
) -> list[SFTSample]:
    """
    Generate hard-negative contrastive samples by pairing similar papers.
    Deterministic: no LLM, no embeddings. Uses separate dedup namespace.
    """
    samples: list[SFTSample] = []
    ordered_pids = sorted(papers.keys())

    for pid_a in ordered_pids:
        if len(samples) >= target * 2:
            break
        similar_pids = similarity_map.get(pid_a, [])
        if not similar_pids:
            continue
        paper_a = papers[pid_a]
        if not paper_a.paper_title:
            continue

        for pid_b in similar_pids:
            if len(samples) >= target * 2:
                break
            if pid_b not in papers:
                continue
            paper_b = papers[pid_b]
            if not paper_b.paper_title:
                continue

            for task_type in CONTRASTIVE_ELIGIBLE_TASKS:
                if len(samples) >= target * 2:
                    break
                context = build_contrastive_context(
                    paper_a=paper_a,
                    paper_b=paper_b,
                    task_type=task_type,
                    max_chars=cfg.max_context_chars,
                    cfg=cfg,
                )
                if len(context) < cfg.min_context_chars:
                    continue
                _, text_a, _ = paper_a.best_section_for_task(
                    task_type, cfg.max_response_chars // 2
                )
                _, text_b, _ = paper_b.best_section_for_task(
                    task_type, cfg.max_response_chars // 2
                )
                if not text_a or not text_b:
                    continue

                response = clean_text(
                    f"Paper A emphasizes:\n{text_a}\n\n"
                    f"Paper B differs by:\n{text_b}\n\n"
                    "Key methodological differences include architectural design, "
                    "training strategy, evaluation setup, and optimization behavior.",
                    cfg.max_response_chars,
                )

                if len(response) < cfg.min_response_chars:
                    continue
                chunk_id = stable_hash(f"contra:{pid_a}:{pid_b}:{task_type}")[:24]
                fp = stable_hash(f"CONTRA:{pid_a}:{pid_b}:{task_type}")
                if fp in seen:
                    continue
                instruction = _pick_contrastive_instruction(task_type, chunk_id)
                style = assign_style(chunk_id, task_type)
                sample = SFTSample(
                    instruction=instruction,
                    context=context,
                    response=response,
                    paper_id=pid_a,
                    chunk_id=chunk_id,
                    task_type=task_type,
                    style=style,
                    difficulty=assign_difficulty_preliminary(2, True),
                    length_bucket=compute_length_bucket(response),
                    multi_context=False,
                    is_contrastive=True,
                    num_sections=2,
                    section_combo=f"contra:{pid_b}",
                )
                seen.add(fp)
                samples.append(sample)

    log.info("Contrastive pass: %d samples (target %d)", len(samples), target)
    return samples


def generate_other_fallback(
    papers: dict[str, PaperGroup],
    task_type: str,
    needed: int,
    cfg: Config,
    seen: set[str],
    chunk_usage: dict[str, int],
) -> list[SFTSample]:
    if needed <= 0:
        return []
    kws = FALLBACK_KEYWORDS.get(task_type, [])
    scored: list[tuple[float, ChunkRecord, PaperGroup]] = []
    for paper in papers.values():
        if not paper.paper_title:
            continue
        for section in ("other", "related_work", "supplementary"):
            for chunk in paper.sections.get(section, []):
                if chunk_usage.get(chunk.chunk_id, 0) >= cfg.max_chunk_reuse:
                    continue
                if is_artifact(chunk.text):
                    continue
                fp = stable_hash(f"{chunk.paper_id}:{task_type}:{chunk.chunk_id}:fb")
                if fp in seen:
                    continue
                score = keyword_score(chunk.text, kws)
                if score > 0.0:
                    scored.append((score, chunk, paper))
    scored.sort(key=lambda t: (-t[0], t[1].chunk_id))
    samples: list[SFTSample] = []
    for score, chunk, paper in scored:
        if len(samples) >= needed:
            break
        chunk_text = clean_text(chunk.text, cfg.max_response_chars)
        if len(chunk_text) < cfg.min_response_chars:
            continue
        context = build_context(
            paper_title=paper.paper_title,
            section_label="other",
            section_text=chunk_text,
            abstract_text=paper.abstract_text,
            max_chars=cfg.max_context_chars,
        )
        if len(context) < cfg.min_context_chars:
            continue
        fp = stable_hash(f"{chunk.paper_id}:{task_type}:{chunk.chunk_id}:fb")
        style = assign_style(chunk.chunk_id, task_type)
        sample = SFTSample(
            instruction=pick_instruction(task_type, chunk.chunk_id, style),
            context=context,
            response=chunk_text,
            paper_id=chunk.paper_id,
            chunk_id=chunk.chunk_id,
            task_type=task_type,
            style=style,
            difficulty="easy",
            length_bucket=compute_length_bucket(chunk_text),
            multi_context=False,
            is_contrastive=False,
            num_sections=1,
            section_combo="",
        )
        seen.add(fp)
        chunk_usage[chunk.chunk_id] = chunk_usage.get(chunk.chunk_id, 0) + 1
        samples.append(sample)
    log.info("Fallback pass (%s): %d/%d samples", task_type, len(samples), needed)
    return samples


# ── Dynamic difficulty assignment pass ───────────────────────────────────────

def apply_dynamic_difficulty(samples: list[SFTSample]) -> list[SFTSample]:
    """
    Apply dynamic difficulty to all samples post-synthesis.
    Reassigns difficulty based on response complexity, not just section count.
    """
    for s in samples:
        s.difficulty = assign_difficulty_dynamic(s)
        s._refresh_fingerprint()
    return samples


# ── Per-paper cap v3 ──────────────────────────────────────────────────────────

def apply_per_paper_cap_v2(
    samples: list[SFTSample],
    max_per_paper: int,
    rng: random.Random,
) -> list[SFTSample]:
    """
    Per-paper cap with retention-aware selection.
    - Standard: capped at max_per_paper per paper (task-balanced, hard first)
    - Multi-context: capped at max(4, max_per_paper // 2) per paper
    - Contrastive: pass-through
    """
    scorer = RetentionScorer()
    standard_by_paper: dict[str, list[SFTSample]] = defaultdict(list)
    mc_by_paper: dict[str, list[SFTSample]] = defaultdict(list)
    contrastive: list[SFTSample] = []

    for s in samples:
        if s.is_contrastive:
            contrastive.append(s)
        elif s.multi_context:
            mc_by_paper[s.paper_id].append(s)
        else:
            standard_by_paper[s.paper_id].append(s)

    result: list[SFTSample] = []
    capped_papers = 0

    for pid, group in standard_by_paper.items():
        if len(group) <= max_per_paper:
            result.extend(group)
            continue
        capped_papers += 1
        by_task: dict[str, list[SFTSample]] = defaultdict(list)
        for s in group:
            by_task[s.task_type].append(s)
        for task in by_task:
            # Sort by retention score descending within each task
            by_task[task] = scorer.sort_by_priority(by_task[task])
        selected: list[SFTSample] = []
        task_ptrs = {t: 0 for t in TASK_TYPES}
        while len(selected) < max_per_paper:
            added = 0
            for task in TASK_TYPES:
                if len(selected) >= max_per_paper:
                    break
                ptr = task_ptrs[task]
                bucket = by_task.get(task, [])
                if ptr < len(bucket):
                    selected.append(bucket[ptr])
                    task_ptrs[task] += 1
                    added += 1
            if added == 0:
                break
        result.extend(selected)

    mc_per_paper = max(4, max_per_paper // 2)
    for pid, group in mc_by_paper.items():
        group_sorted = scorer.sort_by_priority(group)
        result.extend(group_sorted[:mc_per_paper])

    result.extend(contrastive)

    if capped_papers:
        log.info(
            "Per-paper cap v3 (std_max=%d, mc_max=%d): capped %d papers | %d → %d samples",
            max_per_paper, mc_per_paper, capped_papers, len(samples), len(result),
        )
    return result


# ── Section bias prevention ───────────────────────────────────────────────────

def _infer_section_label(sample: SFTSample) -> str:
    lines = sample.context.split("\n")
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("Title:") or stripped.startswith("Abstract:"):
            continue
        if stripped.endswith(":") and len(stripped) < 50:
            return stripped[:-1].lower().replace(" ", "_")
    return "other"


def apply_section_bias_control(
    samples: list[SFTSample],
    max_section_pct: float,
) -> list[SFTSample]:
    total = len(samples)
    if total == 0:
        return samples
    max_count = max(1, int(total * max_section_pct))
    by_section: dict[str, list[SFTSample]] = defaultdict(list)
    for s in samples:
        by_section[_infer_section_label(s)].append(s)
    result: list[SFTSample] = []
    scorer = RetentionScorer()
    downsampled = 0
    for sec, group in by_section.items():
        if len(group) <= max_count:
            result.extend(group)
        else:
            # Sort by retention score — hard/MC/contrastive survive first
            group_sorted = scorer.sort_by_priority(group)
            kept = group_sorted[:max_count]
            downsampled += len(group) - len(kept)
            result.extend(kept)
            log.info(
                "Section bias [%s]: %d → %d (%.1f%% of %d)",
                sec, len(group), len(kept), max_section_pct * 100, total,
            )
    if downsampled:
        log.info("Section bias: removed %d | %d → %d", downsampled, total, len(result))
    return result


# ── Template entropy control ──────────────────────────────────────────────────

def apply_template_entropy(
    samples: list[SFTSample],
    tolerance: float,
) -> list[SFTSample]:
    by_template: dict[str, list[SFTSample]] = defaultdict(list)
    for s in samples:
        by_template[s.instruction].append(s)
    n_templates = len(by_template)
    if n_templates == 0:
        return samples
    total = len(samples)
    target_per_template = total / n_templates
    max_allowed = int(target_per_template * (1 + tolerance * 2.0)) + 3
    result: list[SFTSample] = []
    scorer = RetentionScorer()
    clamped = 0
    for instruction, group in by_template.items():
        if len(group) <= max_allowed:
            result.extend(group)
        else:
            # Prioritize by retention score within each template bucket
            group_sorted = scorer.sort_by_priority(group)
            result.extend(group_sorted[:max_allowed])
            clamped += len(group) - max_allowed
    if clamped:
        log.info(
            "Template entropy: clamped %d samples across %d templates", clamped, n_templates
        )
    return result


# ── Length bucket balancing ───────────────────────────────────────────────────

def assign_length_buckets_adaptive(samples: list[SFTSample]) -> list[SFTSample]:
    if not samples:
        return samples
    lengths = sorted(len(s.response) for s in samples)
    n = len(lengths)
    p33 = lengths[n // 3]
    p67 = lengths[(2 * n) // 3]
    for s in samples:
        rlen = len(s.response)
        if rlen <= p33:
            s.length_bucket = "short"
        elif rlen <= p67:
            s.length_bucket = "medium"
        else:
            s.length_bucket = "long"
    return samples


def apply_length_bias_prevention(
    samples: list[SFTSample],
    target_pct: float = 1 / 3,
    tolerance: float = 0.05,
) -> list[SFTSample]:
    if not samples:
        return samples
    total = len(samples)
    max_count = int(total * (target_pct + tolerance)) + 1
    by_bucket: dict[str, list[SFTSample]] = defaultdict(list)
    for s in samples:
        by_bucket[s.length_bucket].append(s)
    result: list[SFTSample] = []
    scorer = RetentionScorer()
    for bucket, group in by_bucket.items():
        if len(group) <= max_count:
            result.extend(group)
        else:
            group_sorted = scorer.sort_by_priority(group)
            result.extend(group_sorted[:max_count])
            log.info("Length bias [%s]: %d → %d", bucket, len(group), max_count)
    return result


# ── Hierarchical deduplication ─────────────────────────────────────────────────

def _content_key_for_sample(s: SFTSample) -> str:
    """
    Compute a type-aware content key that prevents false-positive dedup collisions
    between multi-context, contrastive, and standard samples from the same paper.
    """
    if s.multi_context:
        # Include section combo and multi-context tag — prevents collision
        # with single-section samples that share the same paper and first section
        return stable_hash(f"MC:{s.paper_id}:{s.task_type}:{s.section_combo}:{s.response[:300]}")
    elif s.is_contrastive:
        return stable_hash(f"CONTRA:{s.paper_id}:{s.task_type}:{s.section_combo}:{s.response[:300]}")
    else:
        return stable_hash(f"STD:{s.paper_id}:{s.task_type}:{s.context[:150]}:{s.response[:150]}")


def deduplicate_hierarchical(
    samples: list[SFTSample],
    tracker: SurvivabilityTracker | None = None,
    near_dup_threshold: float = 0.82,
) -> list[SFTSample]:
    """
    Hierarchical deduplication:
    L1: Exact duplicate detection using type-aware content keys
    L2: Near-duplicate detection using response token Jaccard

    Priority order (higher retention score always wins):
    1. contrastive hard
    2. multi-context hard
    3. multi-context medium
    4. architecture
    5. limitations/methodology/benchmark
    6. easy single-section summary (lowest)

    Multi-context and hard samples are NEVER deleted in favor of easy samples.
    """
    scorer = RetentionScorer()

    # Sort by retention score DESCENDING so highest-priority are seen first
    sorted_samples = scorer.sort_by_priority(samples)

    # L1: Exact duplicate removal
    seen_fp: set[str] = set()
    seen_content: set[str] = set()
    l1_result: list[SFTSample] = []
    l1_removed = 0

    for s in sorted_samples:
        if s._fingerprint in seen_fp:
            l1_removed += 1
            continue
        ck = _content_key_for_sample(s)
        if ck in seen_content:
            l1_removed += 1
            continue
        seen_fp.add(s._fingerprint)
        seen_content.add(ck)
        l1_result.append(s)

    if l1_removed:
        log.info(
            "Dedup L1 (exact): removed %d | %d → %d",
            l1_removed, len(samples), len(l1_result),
        )
    if tracker:
        tracker.record_deletion("dedup_l1_exact", l1_removed)

    # L2: Near-duplicate detection (only between standard easy samples)
    # Protected types skip L2 entirely to preserve diversity
    protected: list[SFTSample] = [
        s for s in l1_result
        if s.multi_context or s.is_contrastive or s.difficulty in ("hard", "medium")
        or s.task_type == "architecture"
    ]
    candidates: list[SFTSample] = [
        s for s in l1_result
        if not (s.multi_context or s.is_contrastive or s.difficulty in ("hard", "medium")
                or s.task_type == "architecture")
    ]

    if not candidates or len(candidates) < 2:
        result = protected + candidates
        return result

    # Near-dup detection on candidates only (standard easy samples)
    l2_kept: list[SFTSample] = []
    # Use response token sets for fast comparison
    candidate_tokens: list[tuple[set[str], SFTSample]] = [
        (set(re.findall(r"\b[a-z]{3,}\b", s.response.lower())), s)
        for s in candidates
    ]
    l2_removed = 0

    # Greedy: for each candidate, check against already-kept set
    kept_tokens: list[set[str]] = []
    for resp_tokens, s in candidate_tokens:
        is_near_dup = False
        for kt in kept_tokens:
            if not resp_tokens or not kt:
                continue
            inter = len(resp_tokens & kt)
            union = len(resp_tokens | kt)
            if union > 0 and (inter / union) >= near_dup_threshold:
                is_near_dup = True
                break
        if not is_near_dup:
            l2_kept.append(s)
            kept_tokens.append(resp_tokens)
        else:
            l2_removed += 1

    if l2_removed:
        log.info(
            "Dedup L2 (near-dup, thr=%.2f): removed %d standard-easy samples | %d → %d",
            near_dup_threshold, l2_removed, len(candidates), len(l2_kept),
        )
    if tracker:
        tracker.record_deletion("dedup_l2_neardup", l2_removed)

    result = protected + l2_kept
    log.info(
        "Dedup total: %d → %d (protected=%d, l1_removed=%d, l2_removed=%d)",
        len(samples), len(result), len(protected), l1_removed, l2_removed,
    )
    return result


# Legacy alias for compatibility
def deduplicate(
    samples: list[SFTSample],
    tracker: SurvivabilityTracker | None = None,
) -> list[SFTSample]:
    return deduplicate_hierarchical(samples, tracker=tracker)


# ── Adaptive quality filter ─────────────────────────────────────────────────

def quality_filter_adaptive(
    samples: list[SFTSample],
    cfg: Config,
    tracker: SurvivabilityTracker | None = None,
) -> list[SFTSample]:
    """
    Adaptive quality filter with differentiated thresholds:
    - Hard / multi-context / architecture: relaxed thresholds
    - Standard easy: standard thresholds
    - All types: strict filter for corrupted text, control chars, OCR garbage
    """
    passed: list[SFTSample] = []
    rejected_counts: dict[str, int] = defaultdict(int)

    for s in samples:
        # Universal hard requirements
        if len(s.context) < cfg.min_context_chars:
            rejected_counts["context_too_short"] += 1
            continue
        if len(s.response) < cfg.min_response_chars:
            rejected_counts["response_too_short"] += 1
            continue
        if not s.instruction.strip():
            rejected_counts["empty_instruction"] += 1
            continue
        if not s.paper_id or s.paper_id == "unknown":
            rejected_counts["unknown_paper_id"] += 1
            continue

        # Determine strictness tier
        is_protected = (
            s.is_contrastive
            or s.multi_context
            or s.difficulty == "hard"
            or s.task_type == "architecture"
        )

        if is_protected:
            # Relaxed: only reject truly corrupted text
            if is_artifact_strict(s.response):
                rejected_counts["artifact_strict_protected"] += 1
                continue
        else:
            # Standard: reject artifacts and quality issues
            if is_artifact(s.response):
                rejected_counts["artifact_standard"] += 1
                continue

        passed.append(s)

    total_rejected = sum(rejected_counts.values())
    if total_rejected:
        log.info(
            "Quality filter: rejected %d | passed %d | causes=%s",
            total_rejected, len(passed), dict(rejected_counts),
        )
        if tracker:
            for cause, count in rejected_counts.items():
                tracker.record_deletion(f"qfilter_{cause}", count)

    return passed


# Legacy alias
def quality_filter(samples: list[SFTSample], cfg: Config) -> list[SFTSample]:
    return quality_filter_adaptive(samples, cfg, tracker=None)


# ── Rarity-aware balancing ─────────────────────────────────────────────────────

def balance_split_rarity_aware(
    samples: list[SFTSample],
    targets: dict[str, int],
    rng: random.Random,
    tracker: SurvivabilityTracker | None = None,
) -> list[SFTSample]:
    """
    Rarity-aware balance:
    Priority: contrastive_hard > mc_hard > mc_medium > architecture > std

    MC and contrastive are ALWAYS kept up to their targets.
    Standard samples are balanced by task, with retention scoring.
    Hard/medium samples within each task are always preferred over easy.
    Architecture samples get boosted allocation (target_pct × 1.25).
    """
    scorer = RetentionScorer()

    # Separate by type
    standard  = [s for s in samples if not s.multi_context and not s.is_contrastive]
    mc        = [s for s in samples if s.multi_context]
    contra    = [s for s in samples if s.is_contrastive]

    # Reserve MC and contrastive (up to targets, sorted by retention score)
    mc_target     = targets["multi"]
    contra_target = targets["contrastive"]

    mc_sorted     = scorer.sort_by_priority(mc)[:mc_target]
    contra_sorted = scorer.sort_by_priority(contra)[:contra_target]

    # Balance standard samples by task with retention-aware selection
    # Architecture gets a boosted per_task quota
    base_per_task = targets["per_task"]
    arch_boost    = int(base_per_task * 1.25)  # Architecture gets 25% more

    by_task: dict[str, list[SFTSample]] = defaultdict(list)
    for s in standard:
        by_task[s.task_type].append(s)

    balanced_standard: list[SFTSample] = []
    for task in TASK_TYPES:
        bucket = by_task.get(task, [])
        quota = arch_boost if task == "architecture" else base_per_task
        # Sort by retention score (hard/medium first, then by fingerprint)
        bucket_sorted = scorer.sort_by_priority(bucket)
        selected = bucket_sorted[:quota]
        balanced_standard.extend(selected)
        log.info(
            "Balance [%-14s]: %d available → %d selected (quota %d)",
            task, len(bucket), len(selected), quota,
        )

    if tracker:
        std_removed = len(standard) - len(balanced_standard)
        if std_removed > 0:
            tracker.record_deletion("balance_standard", std_removed)
        mc_removed = len(mc) - len(mc_sorted)
        if mc_removed > 0:
            tracker.record_deletion("balance_mc", mc_removed)

    result = balanced_standard + mc_sorted + contra_sorted
    rng.shuffle(result)
    log.info(
        "Balance result: std=%d  mc=%d  contra=%d  total=%d",
        len(balanced_standard), len(mc_sorted), len(contra_sorted), len(result),
    )
    return result


# ── Structural entropy measurement ────────────────────────────────────────────

def compute_structural_entropy(samples: list[SFTSample]) -> dict[str, float]:
    """
    Compute entropy metrics across multiple dimensions.
    Detects collapse into introduction-heavy, summary-heavy, or extractive-only samples.
    """
    if not samples:
        return {}

    def entropy_bits(items: list[str]) -> float:
        n = len(items)
        if n == 0:
            return 0.0
        counts = Counter(items)
        return round(
            -sum((v / n) * math.log2(v / n) for v in counts.values() if v > 0), 4
        )

    section_labels  = [_infer_section_label(s) for s in samples]
    task_types      = [s.task_type for s in samples]
    style_labels    = [s.style for s in samples]
    instructions    = [s.instruction for s in samples]
    paper_ids       = [s.paper_id for s in samples]
    arch_tasks      = [s.task_type for s in samples if s.task_type == "architecture"]

    n = len(samples)
    return {
        "section_entropy":      entropy_bits(section_labels),
        "task_entropy":         entropy_bits(task_types),
        "style_entropy":        entropy_bits(style_labels),
        "instruction_entropy":  entropy_bits(instructions),
        "paper_entropy":        entropy_bits(paper_ids),
        "architecture_entropy": entropy_bits(arch_tasks) if arch_tasks else 0.0,
        "section_top1_pct":     round(Counter(section_labels).most_common(1)[0][1] / n, 4) if section_labels else 0,
        "task_top1_pct":        round(Counter(task_types).most_common(1)[0][1] / n, 4) if task_types else 0,
    }


def detect_entropy_collapse(entropy_metrics: dict[str, float]) -> list[str]:
    """
    Detect collapse conditions from entropy metrics.
    Returns list of collapse warnings.
    """
    warnings: list[str] = []
    if entropy_metrics.get("section_top1_pct", 0) > 0.45:
        warnings.append(f"SECTION COLLAPSE: top section > 45% ({entropy_metrics['section_top1_pct']:.1%})")
    if entropy_metrics.get("task_top1_pct", 0) > 0.40:
        warnings.append(f"TASK COLLAPSE: top task > 40% ({entropy_metrics['task_top1_pct']:.1%})")
    if entropy_metrics.get("section_entropy", 999) < 1.5:
        warnings.append(f"LOW SECTION ENTROPY: {entropy_metrics['section_entropy']:.3f} bits (< 1.5)")
    if entropy_metrics.get("task_entropy", 999) < 1.8:
        warnings.append(f"LOW TASK ENTROPY: {entropy_metrics['task_entropy']:.3f} bits (< 1.8)")
    return warnings


# ── Self-correction per split ─────────────────────────────────────────────────

def self_correct_split(
    samples: list[SFTSample],
    papers: dict[str, PaperGroup],
    cfg: Config,
    rng: random.Random,
    seen: set[str],
    chunk_usage: dict[str, int],
    split_name: str,
) -> list[SFTSample]:
    """Self-correction operating within a single split's paper set."""
    for pass_num in range(1, cfg.max_correction_passes + 1):
        by_task: dict[str, list[SFTSample]] = defaultdict(list)
        for s in samples:
            by_task[s.task_type].append(s)
        total = len(samples)
        needs_correction = False
        for task in TASK_TYPES:
            count = len(by_task.get(task, []))
            min_required = max(3, cfg.task_min(total)) if split_name == "train" else 3
            if count < min_required:
                needs_correction = True
                deficit = min_required - count
                log.info(
                    "[%s] Self-correction pass %d: [%s] deficit=%d (have=%d need=%d)",
                    split_name, pass_num, task, deficit, count, min_required,
                )
                extra = generate_other_fallback(
                    papers, task, deficit, cfg, seen, chunk_usage
                )
                samples.extend(extra)
        if not needs_correction:
            break
    return samples


# ── Per-split generation orchestrator (v3) ───────────────────────────────────

def generate_for_split(
    split_name: str,
    papers: dict[str, PaperGroup],
    cfg: Config,
    rng: random.Random,
    similarity_map: dict[str, list[str]] | None = None,
) -> tuple[list[SFTSample], SurvivabilityTracker]:
    """
    Complete v3 generation pipeline for one split.
    Returns (samples, survivability_tracker) for analytics.

    Pipeline order:
    1. Generation (paper-level, chunk-level, arch recovery, multi-context, contrastive)
    2. Response synthesis
    3. Dynamic difficulty assignment (post-synthesis)
    4. Adaptive quality filter
    5. Hierarchical deduplication
    6. Per-paper cap
    7. Section bias prevention
    8. Self-correction
    9. Re-dedup + quality after self-correction
    10. Adaptive length bucket assignment
    11. Length bias prevention
    12. Template entropy control
    13. Rarity-aware balancing (MC/contrastive preserved)
    14. Final dedup
    """
    tracker = SurvivabilityTracker(split_name=split_name)

    if not papers:
        log.warning("[%s] No papers provided for split!", split_name)
        return [], tracker

    targets = get_split_targets(cfg, split_name)
    log.info(
        "[%s] Targets: total=%d multi=%d contrastive=%d per_task=%d",
        split_name, targets["total"], targets["multi"],
        targets["contrastive"], targets["per_task"],
    )

    seen: set[str] = set()
    chunk_usage: dict[str, int] = {}

    # ── 1. Generation passes ──────────────────────────────────────────────────
    paper_samples = generate_paper_level(papers, cfg, seen, chunk_usage)
    chunk_samples = generate_chunk_level(papers, cfg, seen, chunk_usage)
    arch_samples  = generate_architecture_recovery(papers, cfg, seen, chunk_usage)
    mc_samples    = generate_multi_context(papers, cfg, seen, chunk_usage, targets["multi"])

    contra_samples: list[SFTSample] = []
    if split_name == "train" and similarity_map:
        contra_samples = generate_contrastive(
            papers, cfg, seen, similarity_map, targets["contrastive"]
        )

    all_samples = paper_samples + chunk_samples + arch_samples + mc_samples + contra_samples
    log.info("[%s] Raw generated: %d samples", split_name, len(all_samples))
    tracker.record("01_generated", all_samples)

    # ── 2. Response synthesis ─────────────────────────────────────────────────
    all_samples = apply_response_synthesis(all_samples, cfg)
    log.info("[%s] After synthesis: %d", split_name, len(all_samples))
    tracker.record("02_post_synthesis", all_samples)
    tracker.record_deletion("synthesis_dropped", tracker.stages["01_generated"] - len(all_samples))

    # ── 3. Dynamic difficulty assignment (post-synthesis) ─────────────────────
    all_samples = apply_dynamic_difficulty(all_samples)

    # ── 4. Adaptive quality filter ────────────────────────────────────────────
    all_samples = quality_filter_adaptive(all_samples, cfg, tracker=tracker)
    log.info("[%s] After quality filter: %d", split_name, len(all_samples))
    tracker.record("03_post_filter", all_samples)

    # ── 5. Hierarchical deduplication ─────────────────────────────────────────
    all_samples = deduplicate_hierarchical(
        all_samples, tracker=tracker, near_dup_threshold=cfg.near_dup_threshold
    )
    log.info("[%s] After dedup: %d", split_name, len(all_samples))
    tracker.record("04_post_dedup", all_samples)

    # ── 6. Per-paper cap ──────────────────────────────────────────────────────
    all_samples = apply_per_paper_cap_v2(all_samples, cfg.max_samples_per_paper, rng)

    # ── 7. Section bias prevention ────────────────────────────────────────────
    all_samples = apply_section_bias_control(all_samples, cfg.max_section_pct)

    # ── 8. Self-correction ────────────────────────────────────────────────────
    all_samples = self_correct_split(
        all_samples, papers, cfg, rng, seen, chunk_usage, split_name
    )

    # ── 9. Re-dedup + quality after self-correction ───────────────────────────
    all_samples = deduplicate_hierarchical(
        all_samples, near_dup_threshold=cfg.near_dup_threshold
    )
    all_samples = quality_filter_adaptive(all_samples, cfg)

    # ── 10. Adaptive length bucket assignment ─────────────────────────────────
    all_samples = assign_length_buckets_adaptive(all_samples)

    # ── 11. Length bias prevention ────────────────────────────────────────────
    all_samples = apply_length_bias_prevention(all_samples)

    # ── 12. Template entropy control ──────────────────────────────────────────
    all_samples = apply_template_entropy(all_samples, cfg.template_tolerance)

    # ── 13. Rarity-aware balancing ────────────────────────────────────────────
    all_samples = balance_split_rarity_aware(
        all_samples, targets, rng, tracker=tracker
    )
    tracker.record("05_post_balance", all_samples)

    # ── 14. Final dedup ───────────────────────────────────────────────────────
    all_samples = deduplicate_hierarchical(
        all_samples, near_dup_threshold=cfg.near_dup_threshold
    )
    tracker.record("06_final", all_samples)

    log.info("[%s] Final: %d samples", split_name, len(all_samples))
    _log_split_stats(split_name, all_samples)
    return all_samples, tracker


def _log_split_stats(split_name: str, samples: list[SFTSample]) -> None:
    total = len(samples)
    if total == 0:
        log.info("[%s] EMPTY SPLIT!", split_name)
        return
    task_ct = Counter(s.task_type for s in samples)
    diff_ct = Counter(s.difficulty for s in samples)
    mc_pct  = sum(1 for s in samples if s.multi_context) / total
    ct_pct  = sum(1 for s in samples if s.is_contrastive) / total
    arch_pct = task_ct.get("architecture", 0) / total
    log.info(
        "[%s] tasks=%s | diff=%s | mc=%.1f%% | contra=%.1f%% | arch=%.1f%%",
        split_name,
        dict(task_ct),
        dict(diff_ct),
        mc_pct * 100,
        ct_pct * 100,
        arch_pct * 100,
    )


# ── Holdout benchmark (enhanced) ─────────────────────────────────────────────

def create_holdout_benchmark(
    benchmark_pids: list[str],
    papers: dict[str, PaperGroup],
    cfg: Config,
) -> list[SFTSample]:
    """
    Frozen benchmark set from benchmark-only papers.
    Enhanced: includes medium+hard (multi-context) and all task types.
    """
    seen_bench: set[str] = set()
    chunk_usage_bench: dict[str, int] = {}
    bench_papers = {pid: papers[pid] for pid in benchmark_pids if pid in papers}

    samples: list[SFTSample] = []

    for pid, paper in sorted(bench_papers.items()):
        if not paper.paper_title:
            continue
        for task_type in TASK_TYPES:
            section_label, section_text, chunk_id = paper.best_section_for_task(
                task_type, cfg.max_response_chars
            )
            if not section_text:
                continue
            style = assign_style(chunk_id, task_type)
            fp = stable_hash(f"bench:{pid}:{task_type}:{chunk_id}:{style}")
            if fp in seen_bench:
                continue
            response = clean_text(section_text, cfg.max_response_chars)
            synth = synthesize_response(
                response, task_type,
                min_ratio=cfg.synthesis_min_ratio,
                max_ratio=cfg.synthesis_max_ratio,
                min_chars=cfg.min_response_chars,
            )
            if len(synth) < cfg.min_response_chars:
                continue
            context = build_context(
                paper_title=paper.paper_title,
                section_label=section_label,
                section_text=section_text,
                abstract_text=paper.abstract_text,
                max_chars=cfg.max_context_chars,
            )
            if len(context) < cfg.min_context_chars:
                continue
            sample = SFTSample(
                instruction=pick_instruction(task_type, chunk_id, style),
                context=context,
                response=synth,
                paper_id=pid,
                chunk_id=chunk_id,
                task_type=task_type,
                style=style,
                difficulty="easy",
                length_bucket=compute_length_bucket(synth),
                multi_context=False,
                is_contrastive=False,
                num_sections=1,
                section_combo="",
            )
            seen_bench.add(fp)
            samples.append(sample)

    # Medium/hard: add multi-context samples
    mc_bench_target = max(5, len(bench_papers) * 2)
    mc_bench = generate_multi_context(
        bench_papers, cfg, seen_bench, chunk_usage_bench, mc_bench_target
    )
    mc_bench = apply_response_synthesis(mc_bench, cfg)
    mc_bench = quality_filter_adaptive(mc_bench, cfg)
    samples.extend(mc_bench)

    # Architecture recovery
    arch_bench = generate_architecture_recovery(
        bench_papers, cfg, seen_bench, chunk_usage_bench
    )
    arch_bench = apply_response_synthesis(arch_bench, cfg)
    arch_bench = quality_filter_adaptive(arch_bench, cfg)
    samples.extend(arch_bench)

    # Apply dynamic difficulty to benchmark too
    samples = apply_dynamic_difficulty(samples)
    samples = deduplicate_hierarchical(samples)

    log.info(
        "Holdout benchmark: %d samples from %d papers",
        len(samples), len(bench_papers),
    )
    return samples


# ── Leakage detection ─────────────────────────────────────────────────────────

def detect_leakage(
    train: list[SFTSample],
    val: list[SFTSample],
    test: list[SFTSample],
    benchmark: list[SFTSample],
) -> dict[str, Any]:
    def pid_set(lst: list[SFTSample]) -> set[str]:
        return {s.paper_id for s in lst}

    def chunk_set(lst: list[SFTSample]) -> set[str]:
        return {s.chunk_id for s in lst if not s.is_contrastive}

    def content_set(lst: list[SFTSample]) -> set[str]:
        return {stable_hash(s.context[:200] + s.response[:200]) for s in lst}

    def title_hash_set(lst: list[SFTSample]) -> set[str]:
        return {stable_hash(s.paper_id) for s in lst}

    splits = {"train": train, "val": val, "test": test, "benchmark": benchmark}
    split_names = list(splits.keys())
    violations: list[str] = []
    details: dict[str, Any] = {}

    for i, name_a in enumerate(split_names):
        for name_b in split_names[i + 1:]:
            lst_a = splits[name_a]
            lst_b = splits[name_b]
            paper_overlap   = pid_set(lst_a) & pid_set(lst_b)
            chunk_overlap   = chunk_set(lst_a) & chunk_set(lst_b)
            content_overlap = content_set(lst_a) & content_set(lst_b)
            title_overlap   = title_hash_set(lst_a) & title_hash_set(lst_b)
            key = f"{name_a}_vs_{name_b}"
            details[key] = {
                "paper_leakage":      len(paper_overlap),
                "chunk_leakage":      len(chunk_overlap),
                "content_leakage":    len(content_overlap),
                "title_hash_leakage": len(title_overlap),
            }
            if paper_overlap:
                violations.append(
                    f"PAPER LEAKAGE {name_a}↔{name_b}: {len(paper_overlap)} papers"
                )
            if chunk_overlap:
                violations.append(
                    f"CHUNK LEAKAGE {name_a}↔{name_b}: {len(chunk_overlap)} chunks"
                )
            if content_overlap:
                violations.append(
                    f"CONTENT LEAKAGE {name_a}↔{name_b}: {len(content_overlap)} samples"
                )

    leakage_detected = len(violations) > 0
    report = {
        "leakage_detected": leakage_detected,
        "violations": violations,
        "details": details,
        "split_sizes": {k: len(v) for k, v in splits.items()},
    }
    if leakage_detected:
        for v in violations:
            log.error("LEAKAGE: %s", v)
    else:
        log.info("Leakage detection: CLEAN — no cross-split contamination")
    return report


# ── Generalization validation ─────────────────────────────────────────────────

def validate_generalization(
    val: list[SFTSample],
    test: list[SFTSample],
    all_tasks: list[str] = TASK_TYPES,
) -> dict[str, Any]:
    val_tasks  = {s.task_type for s in val}
    test_tasks = {s.task_type for s in test}
    missing_val  = [t for t in all_tasks if t not in val_tasks]
    missing_test = [t for t in all_tasks if t not in test_tasks]
    passed = not missing_val and not missing_test and len(val) > 0 and len(test) > 0
    report = {
        "generalization_passed": passed,
        "val_tasks_covered":  sorted(val_tasks),
        "test_tasks_covered": sorted(test_tasks),
        "missing_from_val":   missing_val,
        "missing_from_test":  missing_test,
        "val_unique_papers":  len({s.paper_id for s in val}),
        "test_unique_papers": len({s.paper_id for s in test}),
    }
    if not passed:
        log.error(
            "Generalization FAILED: missing_val=%s missing_test=%s",
            missing_val, missing_test,
        )
    else:
        log.info("Generalization validation: PASSED")
    return report


# ── Bias report ───────────────────────────────────────────────────────────────

def compute_bias_report(
    train: list[SFTSample],
    val: list[SFTSample],
    test: list[SFTSample],
) -> dict[str, Any]:
    all_samples = train + val + test
    total = len(all_samples)

    def dist(items: list[str]) -> dict[str, Any]:
        counts = Counter(items)
        n = sum(counts.values())
        return {
            "counts": dict(counts.most_common()),
            "pct": {k: round(v / n, 4) for k, v in counts.items()} if n else {},
            "top_1_pct": round(counts.most_common(1)[0][1] / n, 4) if counts and n else 0,
            "entropy_bits": round(
                -sum((v / n) * math.log2(v / n) for v in counts.values() if v > 0), 4
            ) if n else 0,
        }

    section_labels = [_infer_section_label(s) for s in all_samples]
    paper_ids      = [s.paper_id for s in all_samples]
    task_types     = [s.task_type for s in all_samples]
    templates      = [s.instruction for s in all_samples]
    lengths        = [s.length_bucket for s in all_samples]
    styles         = [s.style for s in all_samples]
    difficulties   = [s.difficulty for s in all_samples]

    paper_counts = Counter(paper_ids)
    max_paper_samples = paper_counts.most_common(1)[0][1] if paper_counts else 0

    structural_entropy = compute_structural_entropy(all_samples)
    entropy_warnings   = detect_entropy_collapse(structural_entropy)

    return {
        "total_samples": total,
        "section_bias": dist(section_labels),
        "paper_bias": {
            "unique_papers": len(set(paper_ids)),
            "max_samples_per_paper": max_paper_samples,
            "papers_at_cap": sum(1 for c in paper_counts.values() if c >= 6),
            "top_5_papers": paper_counts.most_common(5),
        },
        "task_bias": dist(task_types),
        "template_bias": {
            "num_unique_templates": len(set(templates)),
            "top_1_pct": dist(templates)["top_1_pct"],
            "entropy_bits": dist(templates)["entropy_bits"],
        },
        "length_bias": dist(lengths),
        "style_bias": dist(styles),
        "difficulty_bias": dist(difficulties),
        "multi_context_pct": round(
            sum(1 for s in all_samples if s.multi_context) / max(total, 1), 4
        ),
        "contrastive_pct": round(
            sum(1 for s in all_samples if s.is_contrastive) / max(total, 1), 4
        ),
        "structural_entropy": structural_entropy,
        "entropy_warnings": entropy_warnings,
    }


# ── Quality metrics report ────────────────────────────────────────────────────

def compute_quality_report(
    train: list[SFTSample],
    val: list[SFTSample],
    test: list[SFTSample],
    benchmark: list[SFTSample],
) -> dict[str, Any]:
    all_samples = train + val + test
    total = len(all_samples)
    if total == 0:
        return {}

    overlaps = [compute_lexical_overlap(s.response, s.context) for s in all_samples]
    avg_overlap = round(sum(overlaps) / len(overlaps), 4) if overlaps else 0.0

    by_task_overlap: dict[str, list[float]] = defaultdict(list)
    for s, ov in zip(all_samples, overlaps):
        by_task_overlap[s.task_type].append(ov)
    per_task_overlap = {
        t: round(sum(v) / len(v), 4)
        for t, v in by_task_overlap.items() if v
    }

    compressions = [
        len(s.response) / max(len(s.context), 1) for s in all_samples
    ]
    avg_compression = round(sum(compressions) / len(compressions), 4) if compressions else 0.0

    by_task_comp: dict[str, list[float]] = defaultdict(list)
    for s, c in zip(all_samples, compressions):
        by_task_comp[s.task_type].append(c)
    per_task_compression = {
        t: round(sum(v) / len(v), 4)
        for t, v in by_task_comp.items() if v
    }

    mc_pct   = round(sum(1 for s in all_samples if s.multi_context) / total, 4)
    ct_pct   = round(sum(1 for s in all_samples if s.is_contrastive) / total, 4)
    avg_secs = round(sum(s.num_sections for s in all_samples) / total, 3)

    diff_counts = Counter(s.difficulty for s in all_samples)
    diff_dist = {d: round(diff_counts.get(d, 0) / total, 4) for d in ["easy", "medium", "hard"]}

    arch_ct  = sum(1 for s in all_samples if s.task_type == "architecture")
    arch_pct = round(arch_ct / total, 4)

    unique_papers   = len({s.paper_id for s in all_samples})
    paper_diversity = round(unique_papers / total, 4)

    templates = [s.instruction for s in all_samples]
    tmpl_counts = Counter(templates)
    n_tmpl = len(templates)
    tmpl_entropy = round(
        -sum((v / n_tmpl) * math.log2(v / n_tmpl)
             for v in tmpl_counts.values() if v > 0), 4
    ) if n_tmpl else 0.0

    styles = [s.style for s in all_samples]
    style_counts = Counter(styles)
    n_sty = len(styles)
    style_entropy = round(
        -sum((v / n_sty) * math.log2(v / n_sty)
             for v in style_counts.values() if v > 0), 4
    ) if n_sty else 0.0

    return {
        "total_samples": total,
        "split_breakdown": {
            "train": len(train),
            "val": len(val),
            "test": len(test),
            "benchmark": len(benchmark),
        },
        "extractive_overlap_ratio": avg_overlap,
        "per_task_extractive_overlap": per_task_overlap,
        "avg_context_sections": avg_secs,
        "multi_context_pct": mc_pct,
        "contrastive_pct": ct_pct,
        "difficulty_distribution": diff_dist,
        "average_response_compression": avg_compression,
        "per_task_compression": per_task_compression,
        "architecture_task_pct": arch_pct,
        "paper_diversity_score": paper_diversity,
        "unique_papers": unique_papers,
        "template_entropy": tmpl_entropy,
        "style_entropy": style_entropy,
        "targets": {
            "extractive_overlap_target": "0.45–0.58",
            "multi_context_target": "0.15–0.25",
            "contrastive_target": "0.03–0.07",
            "architecture_target": "0.16–0.22",
            "easy_pct_target": "0.45–0.55",
            "medium_pct_target": "0.25–0.40",
            "hard_pct_target": "0.10–0.18",
        },
        "quality_checks": {
            "overlap_ok":       0.40 <= avg_overlap <= 0.62,
            "mc_ok":            0.10 <= mc_pct <= 0.30,
            "contrastive_ok":   0.03 <= ct_pct <= 0.10,
            "architecture_ok":  0.14 <= arch_pct <= 0.25,
            "hard_ok":          0.08 <= diff_dist.get("hard", 0) <= 0.22,
            "medium_ok":        0.20 <= diff_dist.get("medium", 0) <= 0.45,
        },
    }


# ── Production validation assertions ─────────────────────────────────────────

def production_assertions(
    all_samples: list[SFTSample],
    quality_report: dict[str, Any],
    bias_report: dict[str, Any],
    cfg: Config,
) -> list[str]:
    """
    Hard production assertions. Returns list of failure messages.
    Empty list = all assertions passed.
    """
    failures: list[str] = []
    total = len(all_samples)

    mc_pct   = sum(1 for s in all_samples if s.multi_context) / max(total, 1)
    hard_pct = sum(1 for s in all_samples if s.difficulty == "hard") / max(total, 1)
    arch_pct = sum(1 for s in all_samples if s.task_type == "architecture") / max(total, 1)
    ct_pct   = sum(1 for s in all_samples if s.is_contrastive) / max(total, 1)
    overlap  = quality_report.get("extractive_overlap_ratio", 0)

    if total < 2500:
        failures.append(f"PRODUCTION FAIL: total samples {total} < 2500")
    if mc_pct < 0.10:
        failures.append(
            f"PRODUCTION FAIL: multi_context {mc_pct:.1%} < 10% minimum"
        )
    if hard_pct < 0.08:
        failures.append(
            f"PRODUCTION FAIL: hard difficulty {hard_pct:.1%} < 8% minimum"
        )
    if arch_pct < 0.14:
        failures.append(
            f"PRODUCTION FAIL: architecture {arch_pct:.1%} < 14% minimum"
        )
    if overlap > 0.62:
        failures.append(
            f"PRODUCTION FAIL: extractive overlap {overlap:.3f} > 0.62 maximum"
        )

    # Entropy collapse
    entropy_warnings = bias_report.get("entropy_warnings", [])
    for w in entropy_warnings:
        failures.append(f"PRODUCTION FAIL: {w}")

    return failures


# ── Validation ────────────────────────────────────────────────────────────────

_REQUIRED_SAMPLE_KEYS: set[str] = {"instruction", "context", "response", "metadata"}
_REQUIRED_META_KEYS: set[str] = {
    "paper_id", "chunk_id", "task_type", "source_type",
    "grounded", "confidence", "version",
    "style", "difficulty", "length_bucket", "multi_context", "is_contrastive",
}


def _len_stats(values: list[int]) -> dict[str, float]:
    if not values:
        return {"min": 0, "max": 0, "mean": 0, "p50": 0, "p95": 0}
    s = sorted(values)
    n = len(s)
    return {
        "min": float(s[0]),
        "max": float(s[-1]),
        "mean": round(sum(s) / n, 1),
        "p50": float(s[n // 2]),
        "p95": float(s[int(n * 0.95)]),
    }


def validate_dataset(
    train: list[SFTSample],
    val: list[SFTSample],
    test: list[SFTSample],
    cfg: Config,
) -> ValidationStats:
    all_samples = train + val + test
    total = len(all_samples)
    failures: list[str] = []

    task_dist: dict[str, int] = defaultdict(int)
    for s in all_samples:
        task_dist[s.task_type] += 1

    task_pct: dict[str, float] = {
        t: round(task_dist.get(t, 0) / max(total, 1), 4)
        for t in TASK_TYPES
    }

    for task in TASK_TYPES:
        if task not in task_dist:
            failures.append(f"MISSING task type: {task}")
        else:
            pct = task_pct[task]
            lo = cfg.task_target_pct - cfg.task_tolerance_pct
            hi = cfg.task_target_pct + cfg.task_tolerance_pct
            if not (lo <= pct <= hi):
                failures.append(
                    f"Task imbalance [{task}]: {pct:.1%} (expected {lo:.0%}–{hi:.0%})"
                )

    seen_fp: set[str] = set()
    seen_content: set[str] = set()
    dup_count = 0
    for s in all_samples:
        fp = s._fingerprint
        ck = _content_key_for_sample(s)
        if fp in seen_fp or ck in seen_content:
            dup_count += 1
        seen_fp.add(fp)
        seen_content.add(ck)
    if dup_count > 0:
        failures.append(f"Duplicate samples: {dup_count}")

    unknown_pid = sum(1 for s in all_samples if not s.paper_id or s.paper_id == "unknown")
    unknown_pid_rate = unknown_pid / max(total, 1)
    if unknown_pid_rate > cfg.unknown_pid_tolerance:
        failures.append(
            f"Unknown paper_id rate {unknown_pid_rate:.1%} > tolerance {cfg.unknown_pid_tolerance:.0%}"
        )

    schema_failures = 0
    for s in all_samples:
        d = s.to_dict()
        if not _REQUIRED_SAMPLE_KEYS.issubset(d.keys()):
            schema_failures += 1
            continue
        if not _REQUIRED_META_KEYS.issubset(d["metadata"].keys()):
            schema_failures += 1
    if schema_failures > 0:
        failures.append(f"Schema failures: {schema_failures}")

    train_pids = {s.paper_id for s in train}
    val_pids   = {s.paper_id for s in val}
    test_pids  = {s.paper_id for s in test}
    tv_leak = train_pids & val_pids
    tt_leak = train_pids & test_pids
    vt_leak = val_pids & test_pids
    if tv_leak:
        failures.append(f"PAPER LEAKAGE train↔val: {len(tv_leak)} papers")
    if tt_leak:
        failures.append(f"PAPER LEAKAGE train↔test: {len(tt_leak)} papers")
    if vt_leak:
        failures.append(f"PAPER LEAKAGE val↔test: {len(vt_leak)} papers")

    if len(val) == 0:
        failures.append("FATAL: val split is empty")
    if len(test) == 0:
        failures.append("FATAL: test split is empty")

    val_tasks  = {s.task_type for s in val}
    test_tasks = {s.task_type for s in test}
    missing_val  = set(TASK_TYPES) - val_tasks
    missing_test = set(TASK_TYPES) - test_tasks
    if missing_val:
        failures.append(f"Missing tasks in val: {sorted(missing_val)}")
    if missing_test:
        failures.append(f"Missing tasks in test: {sorted(missing_test)}")

    missing_meta = sum(1 for s in all_samples if not s.chunk_id or not s.task_type)

    ctx_lens  = [len(s.context) for s in all_samples]
    resp_lens = [len(s.response) for s in all_samples]

    if total < 2500:
        failures.append(f"Total samples {total} < required 2500")

    passed = len(failures) == 0
    return ValidationStats(
        total_samples=total,
        task_distribution=dict(task_dist),
        task_pct=task_pct,
        duplicate_count=dup_count,
        unknown_paper_id_count=unknown_pid,
        missing_fields_count=missing_meta,
        schema_failure_count=schema_failures,
        context_len_stats=_len_stats(ctx_lens),
        response_len_stats=_len_stats(resp_lens),
        split_sizes={"train": len(train), "val": len(val), "test": len(test)},
        passed=passed,
        failures=failures,
    )


# ── Reporting ─────────────────────────────────────────────────────────────────

def save_preview(
    all_samples: list[SFTSample],
    path: Path,
    rng: random.Random,
    n: int = 20,
) -> None:
    preview_pool = sorted(all_samples, key=lambda s: s._fingerprint)
    preview = rng.sample(preview_pool, min(n, len(preview_pool)))
    save_json([s.to_dict() for s in preview], path)


def stats_to_dict(stats: ValidationStats) -> dict[str, Any]:
    return {
        "total_samples": stats.total_samples,
        "split_sizes": stats.split_sizes,
        "task_distribution": stats.task_distribution,
        "task_pct": {k: round(v, 4) for k, v in stats.task_pct.items()},
        "duplicate_count": stats.duplicate_count,
        "unknown_paper_id_count": stats.unknown_paper_id_count,
        "missing_fields_count": stats.missing_fields_count,
        "schema_failure_count": stats.schema_failure_count,
        "context_len_stats": stats.context_len_stats,
        "response_len_stats": stats.response_len_stats,
        "validation_passed": stats.passed,
        "validation_failures": stats.failures,
    }


# ── Orchestration (v3) ────────────────────────────────────────────────────────

def run(cfg: Config) -> ValidationStats:
    log.info("=" * 70)
    log.info("AetherCV — SFT Dataset Builder v3 (Survivability + Diversity Engine)")
    log.info("Input  : %s", cfg.input_file)
    log.info("Output : %s", cfg.output_dir)
    log.info("Seed   : %d", cfg.random_seed)
    log.info("Target : %d samples", cfg.target_total)
    log.info("Arch thr: %.3f | Near-dup thr: %.2f", cfg.arch_keyword_threshold, cfg.near_dup_threshold)
    log.info("=" * 70)

    rng = random.Random(cfg.random_seed)

    # ── 1. Load corpus ────────────────────────────────────────────────────────
    records = load_corpus(cfg.input_file)
    papers  = group_by_paper(records)

    # ── 2. Paper-level split (leakage-free) ───────────────────────────────────
    all_pids = sorted(papers.keys())
    benchmark_pids, train_pids, val_pids, test_pids = paper_level_split(
        all_pids, cfg, rng
    )

    train_papers = {p: papers[p] for p in set(train_pids)}
    val_papers   = {p: papers[p] for p in set(val_pids)}
    test_papers  = {p: papers[p] for p in set(test_pids)}

    # ── 3. Similarity maps for contrastive generation ─────────────────────────
    log.info("Computing paper similarity (Jaccard, CPU-only)...")
    train_sim_map = compute_paper_similarity(
        train_papers, min_shared=cfg.similarity_min_tokens
    )

    # ── 4. Independent per-split generation ───────────────────────────────────
    log.info("Generating samples independently per split (v3 pipeline)...")
    train_samples, train_tracker = generate_for_split(
        "train", train_papers, cfg, rng, similarity_map=train_sim_map
    )
    val_samples, val_tracker = generate_for_split(
        "val", val_papers, cfg, rng, similarity_map=None
    )
    test_samples, test_tracker = generate_for_split(
        "test", test_papers, cfg, rng, similarity_map=None
    )

    # ── 5. Hard assertions: splits must be non-empty with full task coverage ──
    def _assert_split_coverage(
        name: str,
        samples: list[SFTSample],
        fallback_papers: dict[str, PaperGroup],
    ) -> list[SFTSample]:
        assert len(samples) > 0, (
            f"FATAL: {name} split is empty after generation! "
            f"Check that {name} papers produced valid samples."
        )
        covered = {s.task_type for s in samples}
        missing = set(TASK_TYPES) - covered
        if missing:
            log.error("[%s] Missing tasks: %s — attempting recovery", name, missing)
            fallback_seen: set[str] = set()
            fallback_usage: dict[str, int] = {}
            for task in missing:
                extra = generate_other_fallback(
                    fallback_papers, task, 5, cfg, fallback_seen, fallback_usage
                )
                extra = apply_response_synthesis(extra, cfg)
                extra = quality_filter_adaptive(extra, cfg)
                samples.extend(extra)
                log.info("[%s] Recovery: +%d samples for task=%s", name, len(extra), task)
        covered_after = {s.task_type for s in samples}
        still_missing = set(TASK_TYPES) - covered_after
        if still_missing:
            log.warning("[%s] Still missing after recovery: %s", name, still_missing)
        return samples

    val_samples  = _assert_split_coverage("val",  val_samples,  val_papers)
    test_samples = _assert_split_coverage("test", test_samples, test_papers)

    # ── 6. Generalization validation ──────────────────────────────────────────
    gen_report = validate_generalization(val_samples, test_samples)

    # ── 7. Holdout benchmark ──────────────────────────────────────────────────
    benchmark = create_holdout_benchmark(benchmark_pids, papers, cfg)

    # ── 8. Leakage detection ──────────────────────────────────────────────────
    leakage_report = detect_leakage(
        train_samples, val_samples, test_samples, benchmark
    )
    if leakage_report["leakage_detected"]:
        log.error("FATAL: Leakage detected. Check leakage_report.json.")

    # ── 9. Main validation ────────────────────────────────────────────────────
    stats = validate_dataset(train_samples, val_samples, test_samples, cfg)

    if leakage_report["leakage_detected"]:
        stats.failures.insert(0, "FATAL: Cross-split paper leakage detected")
        stats.passed = False

    # ── 10. Bias + quality reports ────────────────────────────────────────────
    bias_report    = compute_bias_report(train_samples, val_samples, test_samples)
    quality_report = compute_quality_report(
        train_samples, val_samples, test_samples, benchmark
    )
    bias_report["generalization_validation"] = gen_report

    # ── 11. Production assertions ─────────────────────────────────────────────
    all_final = train_samples + val_samples + test_samples
    prod_failures = production_assertions(all_final, quality_report, bias_report, cfg)
    if prod_failures:
        log.error("PRODUCTION ASSERTION FAILURES:")
        for pf in prod_failures:
            log.error("  ✗ %s", pf)
        stats.failures.extend(prod_failures)
        stats.passed = False
    else:
        log.info("Production assertions: ALL PASSED ✓")

    # ── 12. Survivability analytics ───────────────────────────────────────────
    all_trackers = {
        "train": train_tracker,
        "val": val_tracker,
        "test": test_tracker,
    }
    survivability_reports = {
        name: tracker.report()
        for name, tracker in all_trackers.items()
    }

    # ── 13. Structural entropy report ─────────────────────────────────────────
    structural_entropy = compute_structural_entropy(all_final)
    entropy_warnings   = detect_entropy_collapse(structural_entropy)

    # ── 14. Log final distribution ────────────────────────────────────────────
    total = len(all_final)
    log.info("=" * 70)
    log.info("FINAL DATASET DISTRIBUTION")
    log.info("=" * 70)
    log.info("Total samples      : %d", total)
    for task in TASK_TYPES:
        cnt = stats.task_distribution.get(task, 0)
        pct = stats.task_pct.get(task, 0)
        log.info("  %-14s %4d  (%.1f%%)", task, cnt, pct * 100)

    diff_ct = Counter(s.difficulty for s in all_final)
    log.info(
        "Difficulty         : easy=%d (%.1f%%)  medium=%d (%.1f%%)  hard=%d (%.1f%%)",
        diff_ct.get("easy", 0),   diff_ct.get("easy", 0) / max(total, 1) * 100,
        diff_ct.get("medium", 0), diff_ct.get("medium", 0) / max(total, 1) * 100,
        diff_ct.get("hard", 0),   diff_ct.get("hard", 0) / max(total, 1) * 100,
    )
    log.info("Multi-context      : %.1f%%", quality_report.get("multi_context_pct", 0) * 100)
    log.info("Contrastive        : %.1f%%", quality_report.get("contrastive_pct", 0) * 100)
    log.info("Architecture       : %.1f%%", quality_report.get("architecture_task_pct", 0) * 100)
    log.info("Extractive overlap : %.3f", quality_report.get("extractive_overlap_ratio", 0))
    log.info("Template entropy   : %.3f bits", quality_report.get("template_entropy", 0))
    log.info("Style entropy      : %.3f bits", quality_report.get("style_entropy", 0))
    log.info("Section entropy    : %.3f bits", structural_entropy.get("section_entropy", 0))
    log.info("Holdout benchmark  : %d samples from %d papers",
             len(benchmark), len(benchmark_pids))

    if entropy_warnings:
        log.warning("Entropy warnings: %s", entropy_warnings)

    # ── 15. Validation summary ────────────────────────────────────────────────
    if stats.failures:
        log.warning("Validation issues:")
        for f in stats.failures:
            log.warning("  • %s", f)
    else:
        log.info("Validation: PASSED ✓")

    # ── 16. Persist all outputs ───────────────────────────────────────────────
    out = cfg.output_dir
    save_jsonl(train_samples, out / "train.jsonl")
    save_jsonl(val_samples,   out / "val.jsonl")
    save_jsonl(test_samples,  out / "test.jsonl")
    save_jsonl(benchmark,     out / "benchmark.jsonl")
    save_json(stats_to_dict(stats),       out / "dataset_stats.json")
    save_json(leakage_report,             out / "leakage_report.json")
    save_json(bias_report,                out / "dataset_bias_report.json")
    save_json(quality_report,             out / "dataset_quality_report.json")
    save_json(survivability_reports,      out / "survivability_report.json")
    save_preview(all_final, out / "sample_preview.json", rng)

    # ── 17. Final summary ─────────────────────────────────────────────────────
    log.info("=" * 70)
    status = "PASSED ✓" if stats.passed else "FAILED ✗"
    log.info("Validation status  : %s", status)
    log.info("Total samples      : %d", stats.total_samples)
    log.info("Train / Val / Test : %d / %d / %d",
             stats.split_sizes["train"],
             stats.split_sizes["val"],
             stats.split_sizes["test"])
    log.info("Holdout benchmark  : %d", len(benchmark))
    log.info("Duplicate count    : %d", stats.duplicate_count)
    log.info("Unknown paper IDs  : %d", stats.unknown_paper_id_count)
    log.info("Leakage detected   : %s", leakage_report["leakage_detected"])
    log.info("Output directory   : %s", out)
    log.info("=" * 70)

    return stats


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    cfg = make_config()
    stats = run(cfg)
    sys.exit(0 if stats.passed else 1)


if __name__ == "__main__":
    main()
