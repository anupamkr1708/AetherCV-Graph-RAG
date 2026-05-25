#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════════╗
║  AIS REASONING DATASET BUILDER  v1.2                                    ║
║  pipelines/ais_dataset_builder.py                                       ║
║  AetherCV Graph-RAG Platform — Production SFT Dataset Generation        ║
╠══════════════════════════════════════════════════════════════════════════╣
Usage:
    python pipelines/ais_dataset_builder.py
    python pipelines/ais_dataset_builder.py --target 150 --save-every 10
    python pipelines/ais_dataset_builder.py --resume  # continues from checkpoint

Output:
    datasets/generated/ais_reasoning_v1.jsonl    — final samples (JSONL)
    datasets/generated/ais_generation_state.json — checkpoint / generation state
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

# ── Project root ─────────────────────────────────────────────────────────────
# Resolves regardless of whether the script runs from project root,
# from pipelines/, or from anywhere else.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

# ── Offline / environment ─────────────────────────────────────────────────────
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)-8s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("AISDatasetBuilder")



# ─────────────────────────────────────────────────────────────────────────────

def _patch_sys_path_for_graph_agent(project_root: Path) -> None:
    """
    Ensure that `import retrieval_system` (flat) works inside graph_agent._get_rs().

    Searches for retrieval_system.py in priority-ordered candidate directories.
    Adds the first match to sys.path if not already present.
    No-op if retrieval_system.py cannot be found (graph will degrade gracefully).
    """
    candidates = [
        project_root / "ai",           # standard layout: ai/retrieval_system.py
        project_root,                  # flat layout:     retrieval_system.py
        project_root / "src",          # alternate:       src/retrieval_system.py
        project_root / "src" / "ai",   # alternate:       src/ai/retrieval_system.py
    ]
    for candidate in candidates:
        if (candidate / "retrieval_system.py").exists():
            cand_str = str(candidate)
            if cand_str not in sys.path:
                sys.path.insert(0, cand_str)
                log.info(f" sys.path patched for graph_agent: added '{cand_str}'")
            else:
                log.debug(f" '{cand_str}' already in sys.path.")
            return
    log.warning(
        " retrieval_system.py not found in any candidate directory. "
        "GraphAgent expansion will be disabled."
    )


# Apply the patch immediately — must run before any lazy imports touch graph_agent.
_patch_sys_path_for_graph_agent(PROJECT_ROOT)


# ─────────────────────────────────────────────────────────────────────────────
# LAZY PRODUCTION IMPORTS
# ─────────────────────────────────────────────────────────────────────────────

def _import_retrieval():
    """Lazy import of production retrieval system. Tries ai.* then flat."""
    try:
        from ai.retrieval_system import (
            retrieve_pipeline, get_registry, domain_support_score,
            ModelRegistry, RetrievalResult, RetrievedChunk, QueryType, normalize_query,
        )
    except ImportError:
        from retrieval_system import (
            retrieve_pipeline, get_registry, domain_support_score,
            ModelRegistry, RetrievalResult, RetrievedChunk, QueryType, normalize_query,
        )
    return (
        retrieve_pipeline, get_registry, domain_support_score,
        ModelRegistry, RetrievalResult, RetrievedChunk, QueryType, normalize_query,
    )


def _import_ais():
    """Lazy import of AIS pipeline components. Tries ai.* then flat."""
    try:
        from ai.ais import (
            select_contexts, verify_answer, generate_answer, plan_query,
            estimate_confidence, ContextItem, VerificationResult, RetrievalPlan,
            FALLBACK_CONFIDENCE, _FALLBACK_SIGNALS,
        )
    except ImportError:
        from ais import (
            select_contexts, verify_answer, generate_answer, plan_query,
            estimate_confidence, ContextItem, VerificationResult, RetrievalPlan,
            FALLBACK_CONFIDENCE, _FALLBACK_SIGNALS,
        )
    return (
        select_contexts, verify_answer, generate_answer, plan_query,
        estimate_confidence, ContextItem, VerificationResult, RetrievalPlan,
        FALLBACK_CONFIDENCE, _FALLBACK_SIGNALS,
    )


def _import_llm():
    """Lazy import of shared LLM utilities."""
    try:
        from ai.llm_utils import call_llm, AIS_MAX_TOKENS, AIS_TEMPERATURE
    except ImportError:
        from llm_utils import call_llm, AIS_MAX_TOKENS, AIS_TEMPERATURE
    return call_llm, AIS_MAX_TOKENS, AIS_TEMPERATURE


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

OUTPUT_DIR  = Path("datasets/generated")
OUTPUT_FILE = OUTPUT_DIR / "ais_reasoning_v1.jsonl"
STATE_FILE  = OUTPUT_DIR / "ais_generation_state.json"

TARGET_MIN  = 10
TARGET_MAX  = 250
SAVE_EVERY  = 10

# Quality thresholds — calibrated for 15–40% acceptance rate at current corpus.
MIN_CONFIDENCE       = 0.78
MIN_SEMANTIC_SUPPORT = 0.66   # global fallback; per-task overrides below

# Maximum total attempts per run = target * this multiplier.
MAX_ATTEMPTS_MULTIPLIER = 5

# Diversity caps
MAX_SAMPLES_PER_PAPER     = 8    # prevent any single paper dominating
MAX_SAMPLES_PER_TASK_TYPE = 60   # ~25% cap across 6 tasks
MAX_TEMPLATE_REUSE        = 3    # same seed template max reuse
MIN_UNIQUE_PAPERS         = 2    # multi-paper tasks require ≥ 2 distinct papers

# Deduplication gate — cosine similarity ceiling for accepted response pool.
RESPONSE_DEDUP_THRESHOLD = 0.93


MAX_EXTRACTIVE_OVERLAP = 0.75

# A task consuming > SCHEDULER_OVERATTEMPT_CAP fraction of THIS RUN's total
# attempts is temporarily suppressed in the deficit scheduler.
# Set at 2.5× fair share (1/6 ≈ 0.167 → cap ≈ 0.42).
SCHEDULER_OVERATTEMPT_CAP = 0.42


# ── Task config ───────────────────────────────────────────────────────────────

#   - citation_lineage and retrieval_synthesis: use_graph=True, skip threshold ∞
#     (never bypass graph based on top-chunk score; these tasks derive value
#      from graph bridge even when individual chunks score well).
#   - multi_hop_reasoning, cross_paper_comparison: use_graph=True, normal threshold.
#   - tradeoff_analysis, failure_analysis: no graph (local evidence sufficient).

TASK_CONFIG: dict[str, dict] = {
    "cross_paper_comparison": {
        "multi_hop":          False,
        "use_graph":          True,
        "graph_always":       False,   # skip graph if top_score > 0.85
        "allow_rerank":       True,
        "min_papers":         2,
        "difficulty":         "hard",
    },
    "multi_hop_reasoning": {
        "multi_hop":          True,
        "use_graph":          True,
        "graph_always":       False,
        "allow_rerank":       True,
        "min_papers":         1,
        "difficulty":         "hard",
    },
    "citation_lineage": {
        "multi_hop":          True,
        "use_graph":          True,
        "graph_always":       True,   
        "allow_rerank":       True,
        "min_papers":         2,
        "difficulty":         "hard",
    },
    "tradeoff_analysis": {
        "multi_hop":          False,
        "use_graph":          False,
        "graph_always":       False,
        "allow_rerank":       True,
        "min_papers":         1,
        "difficulty":         "hard",
    },
    "failure_analysis": {
        "multi_hop":          False,
        "use_graph":          False,
        "graph_always":       False,
        "allow_rerank":       True,
        "min_papers":         1,
        "difficulty":         "hard",
    },
    "retrieval_synthesis": {
        "multi_hop":          True,
        "use_graph":          True,
        "graph_always":       True,    
        "allow_rerank":       True,
        "min_papers":         2,
        "difficulty":         "hard",
    },
}

TASK_TYPES = list(TASK_CONFIG.keys())


# ─────────────────────────────────────────────────────────────────────────────
# SEED QUERY POOL
# ~30 per task type; rotated deterministically to avoid repetition.
# Queries are domain-level — actual content comes from retrieval.
# ─────────────────────────────────────────────────────────────────────────────

SEED_QUERIES: dict[str, list[str]] = {

    "cross_paper_comparison": [
        "Compare vision transformer architectures for image classification tasks",
        "How do contrastive learning methods differ from masked image modeling",
        "Compare dense prediction architectures for semantic segmentation",
        "How do two-stage and single-stage object detectors differ in accuracy-speed tradeoff",
        "Compare image-text alignment strategies in vision-language models",
        "How do anchor-based and anchor-free object detection methods compare",
        "Compare self-supervised and supervised pre-training for visual feature learning",
        "How do sparse and dense attention mechanisms differ in vision models",
        "Compare deformable convolution and standard convolution in dense prediction",
        "How do CNN-based and transformer-based backbones compare on downstream tasks",
        "Compare multi-scale feature pyramid approaches across detection architectures",
        "How do CLIP and align-style models differ in cross-modal grounding",
        "Compare encoder-decoder and unified architectures for segmentation",
        "How do diffusion-based and GAN-based generative models compare",
        "Compare video understanding architectures for temporal modeling",
        "How do implicit and explicit 3D representations differ in reconstruction quality",
        "Compare lightweight and full-capacity vision models on accuracy-efficiency curves",
        "How do bidirectional and causal vision-language models differ architecturally",
        "Compare panoptic and instance segmentation approaches",
        "How do depth estimation methods differ between supervised and self-supervised settings",
        "Compare attention pooling and average pooling in vision backbones",
        "How do conditional and unconditional generative models compare",
        "Compare optical flow estimation approaches across network architectures",
        "How do sparse transformers and dense transformers compare in long-range modeling",
        "Compare point cloud and voxel-based 3D understanding architectures",
        "How do two-stream and unified networks compare for action recognition",
        "Compare cross-attention and self-attention in vision-language grounding",
        "How do text-conditional and image-conditional generation models compare",
        "Compare DETR-style and classical detection head approaches",
        "How do contrastive and non-contrastive self-supervised methods compare",
    ],

    "multi_hop_reasoning": [
        "Why do attention-based architectures outperform CNN-based methods in high-resolution dense prediction",
        "What architectural decisions in modern segmentation models trace back to transformer innovations",
        "How does self-supervised pre-training improve downstream fine-tuning performance in computer vision",
        "Why does multi-scale feature aggregation improve object detection accuracy",
        "How do auxiliary losses improve training stability in multi-task visual learning",
        "Why does increasing patch size reduce ViT performance on fine-grained recognition",
        "How does the use of skip connections address the vanishing gradient problem in deep vision networks",
        "Why does contrastive learning require large batch sizes for effective representation learning",
        "How does positional encoding affect transformer performance on visual tasks",
        "Why do vision transformers require more data than CNNs for comparable performance",
        "How does architectural scaling affect generalization in large vision models",
        "Why does masked image modeling learn more transferable features than pixel prediction",
        "How does the choice of tokenizer affect vision-language model alignment quality",
        "Why does knowledge distillation from a larger teacher improve a smaller student model",
        "How does attention head pruning affect downstream task performance",
        "Why does rotary position encoding outperform absolute position encoding in long sequences",
        "How does the inductive bias of convolution affect sample efficiency in visual learning",
        "Why do hybrid CNN-transformer architectures achieve better latency-accuracy tradeoffs",
        "How does the number of attention heads affect feature diversity in transformers",
        "Why does temperature scaling in contrastive loss affect representation quality",
        "How does hierarchical feature aggregation improve semantic segmentation performance",
        "Why does image resolution affect attention map quality in dense prediction",
        "How does the masking ratio in masked autoencoders affect learned representations",
        "Why does data augmentation diversity improve generalization in visual pre-training",
        "How does the choice of loss function affect robustness in object detection",
        "Why does layer normalization placement affect transformer training stability",
        "How does the depth-to-width ratio affect vision model performance",
        "Why does fine-tuning on downstream tasks require different learning rates per layer",
        "How does attention dropout affect model robustness in vision transformers",
        "Why does class-conditional pre-training improve zero-shot transfer performance",
    ],

    "citation_lineage": [
        "How do recent vision transformers extend the original ViT architecture",
        "Which earlier methods influenced the development of modern contrastive learning",
        "How does the CLIP framework build on prior image-text alignment research",
        "What prior work on feature pyramid networks influenced modern object detection",
        "How do modern semantic segmentation methods relate to early dense prediction work",
        "How does DETR build on earlier transformer-based detection approaches",
        "What earlier self-supervised methods led to the development of masked autoencoders",
        "How do modern video transformers extend image-based transformer architectures",
        "What prior work on attention mechanisms influenced vision-language pretraining",
        "How does recent diffusion model work build on score matching and energy-based models",
        "What earlier panoptic segmentation work influenced unified visual understanding models",
        "How do modern 3D understanding networks build on PointNet-style architectures",
        "What prior work on cross-modal retrieval shaped modern vision-language models",
        "How does recent optical flow work extend classical variational approaches",
        "What earlier depth estimation methods influenced self-supervised monocular approaches",
        "How do modern detection heads build on anchor-free detection predecessors",
        "What prior work on knowledge distillation influenced feature-based distillation methods",
        "How does recent multi-task learning build on earlier task-specific visual architectures",
        "What earlier work on data augmentation informed modern self-supervised learning",
        "How do recent generative vision models extend GAN training objectives",
        "What prior work on visual grounding influenced recent referring expression models",
        "How do modern efficient transformers build on approximation methods for attention",
        "What earlier work on scene understanding influenced recent panoptic models",
        "How does recent few-shot visual learning build on meta-learning frameworks",
        "What prior work on visual correspondence influenced current dense matching methods",
        "How do modern action recognition models extend two-stream network architectures",
        "What earlier work on visual question answering shaped multimodal fusion models",
        "How does recent neural rendering build on implicit neural representation research",
        "What prior work on point cloud processing influenced modern 3D detection methods",
        "How do recent vision foundation models extend large-scale pretraining objectives",
        "Only describe lineage relationships explicitly supported or strongly implied by retrieved evidence.",
        "Do not infer historical influence without evidence.",
    ],

    "tradeoff_analysis": [
        "What are the memory-accuracy tradeoffs in large-scale vision model architectures",
        "Why does increasing model depth improve accuracy but worsen inference latency",
        "What tradeoffs exist between reconstruction quality and compression ratio in learned codecs",
        "Analyze the accuracy-efficiency tradeoff in lightweight vision architectures",
        "What are the tradeoffs between supervised and self-supervised visual representation learning",
        "Why does higher resolution improve dense prediction but increase memory cost",
        "What tradeoffs exist between model capacity and generalization in visual pre-training",
        "Analyze the latency-accuracy tradeoff in real-time object detection architectures",
        "What are the computational tradeoffs of multi-scale feature extraction",
        "Why does attention complexity scale quadratically and what design choices mitigate this",
        "What tradeoffs exist between global and local attention in vision transformers",
        "Analyze precision-recall tradeoffs in object detection threshold selection",
        "What are the training stability versus performance tradeoffs in GAN training",
        "Why does batch normalization improve training speed but hurt performance at small batches",
        "What tradeoffs exist between instance-level and category-level visual features",
        "Analyze the speed-quality tradeoff in neural image compression",
        "What are the tradeoffs between cross-modal alignment strength and unimodal performance",
        "Why does model pruning reduce parameters but sometimes preserves most accuracy",
        "What tradeoffs exist between local and global context in semantic segmentation",
        "Analyze the accuracy-robustness tradeoff under distribution shift",
        "What are the tradeoffs between explicit and implicit temporal modeling in video",
        "Why does increasing image patch size reduce computational cost but hurt fine-grained accuracy",
        "What tradeoffs exist between data efficiency and final performance in visual learning",
        "Analyze the memory-computation tradeoff in gradient checkpointing for large models",
        "What are the accuracy-interpretability tradeoffs in attention-based models",
        "Why does model width versus depth affect different aspects of visual representation quality",
        "What tradeoffs exist between diversity and quality in generative visual models",
        "Analyze the parallelism-communication tradeoff in distributed vision model training",
        "What are the tradeoffs between hard and soft label supervision in knowledge distillation",
        "Why does longer training schedule improve accuracy but risk overfitting",
    ],

    "failure_analysis": [
        "Under what conditions do vision transformers fail on out-of-distribution images",
        "What are the known failure modes of attention-based object detection systems",
        "Under what conditions does self-supervised pre-training fail to transfer to downstream tasks",
        "What are the limitations of current video understanding models on long-term temporal reasoning",
        "When does multi-modal visual grounding fail on complex referring expressions",
        "Under what conditions do dense prediction models fail at object boundary regions",
        "What are the failure cases of contrastive learning with false negative pairs",
        "When does masked image modeling fail to learn semantically meaningful features",
        "Under what conditions does model quantization degrade visual recognition accuracy",
        "What are the limitations of current depth estimation methods in textureless regions",
        "When does anchor-free object detection fail on small or densely packed objects",
        "Under what conditions do generative models fail to preserve semantic consistency",
        "What are the failure modes of self-supervised optical flow on occluded regions",
        "When does knowledge distillation fail when the teacher and student architectures differ significantly",
        "Under what conditions does image-text retrieval fail on complex compositional queries",
        "What are the limitations of current 3D understanding models on LiDAR point clouds",
        "When does semi-supervised learning fail with high label noise in visual tasks",
        "Under what conditions do vision-language models fail on fine-grained attribute binding",
        "What are the failure modes of neural architecture search on novel task distributions",
        "When does test-time augmentation fail to improve robustness",
        "Under what conditions do graph neural networks fail in visual scene understanding",
        "What are the limitations of current few-shot visual recognition on unseen domains",
        "When does cross-domain adaptation fail in visual recognition tasks",
        "Under what conditions does multi-task learning cause negative transfer in vision",
        "What are the failure modes of attention mechanisms on long visual sequences",
        "When does contrastive learning with hard negative mining degrade representation quality",
        "Under what conditions do detection transformers fail on crowded scenes",
        "What are the limitations of implicit neural representations for dynamic scenes",
        "When does layer-wise learning rate decay fail to improve fine-tuning stability",
        "Under what conditions does data augmentation hurt model calibration",
    ],

    "retrieval_synthesis": [
        "Synthesize findings across multiple papers on efficient attention for dense prediction",
        "Reconcile conflicting benchmark results across papers on vision-language model evaluation",
        "Combine evidence from multiple papers on the effectiveness of data augmentation in pre-training",
        "Synthesize findings on the role of positional encodings in vision transformers",
        "Combine retrieved evidence on the impact of scale on visual representation learning",
        "Synthesize findings from multiple papers on masked image modeling objectives",
        "Reconcile evidence on whether larger datasets always improve visual model performance",
        "Combine findings on the effectiveness of attention versus convolution for different tasks",
        "Synthesize evidence across papers on self-supervised learning for medical imaging",
        "Reconcile conflicting findings on the importance of negative samples in contrastive learning",
        "Synthesize evidence from multiple papers on efficient inference for large vision models",
        "Combine retrieved findings on how architecture affects few-shot generalization",
        "Synthesize evidence on the impact of pre-training domain on downstream transfer",
        "Reconcile findings on when fine-tuning outperforms linear probing for visual features",
        "Combine evidence from multiple papers on robustness to natural image corruptions",
        "Synthesize findings on the role of depth in visual transformer architectures",
        "Reconcile evidence on the effectiveness of self-attention versus cross-attention in grounding",
        "Combine retrieved findings on the scaling behavior of vision-language models",
        "Synthesize evidence from multiple papers on semi-supervised object detection",
        "Reconcile conflicting results on the effectiveness of teacher-free knowledge distillation",
        "Combine evidence on the impact of text supervision quality on visual representation",
        "Synthesize findings from multiple papers on panoptic segmentation architectures",
        "Reconcile evidence on the role of masking ratio in self-supervised visual learning",
        "Combine retrieved evidence on the effectiveness of multi-task learning for visual models",
        "Synthesize findings on the generalization of zero-shot visual recognition methods",
        "Reconcile conflicting evidence on the importance of pre-training dataset diversity",
        "Combine evidence from multiple papers on the role of skip connections in dense prediction",
        "Synthesize retrieved findings on attention head specialization in vision transformers",
        "Reconcile evidence on whether supervision type affects robustness more than architecture",
        "Combine findings on the role of class tokens versus patch tokens in vision transformers",
    ],
}


def expand_seed_variants(seed: str) -> list[str]:
    """Returns seed unchanged. Extension point for future augmentation."""
    return [seed]


# Instruction elaboration prefixes — vary response style without altering semantics.
INSTRUCTION_STYLES: list[str] = [
    "",
    "Provide a rigorous analysis: ",
    "Drawing on the retrieved context, ",
    "Based on the evidence in the retrieved papers, ",
    "Using the retrieved research context, ",
    "Synthesize the retrieved evidence to answer: ",
]


# ─────────────────────────────────────────────────────────────────────────────
# GENERIC ANSWER PATTERNS
# Compiled once at module load. CPU-safe, deterministic.
# ─────────────────────────────────────────────────────────────────────────────

# Phrases that signal generic, non-analytical responses.
# Pattern intent: match common shallow academic filler that adds no reasoning value.
_GENERIC_PHRASES: list[str] = [
    "the paper improves performance",
    "the model performs better",
    "the approach achieves better results",
    "this method shows improvement",
    "future work is needed",
    "further research is needed",
    "more research is needed",
    "further investigation is needed",
    "results show improvement",
    "the model achieves state-of-the-art",
    "the proposed method outperforms",
    "the results demonstrate the effectiveness",
    "the method is effective",
    "the approach is promising",
    "this is an important area of research",
]

_GENERIC_REGEX: list[re.Pattern] = [
    # "the [noun] improves/achieves/shows [performance/results/accuracy]"
    re.compile(
        r"\bthe\s+(paper|model|method|approach|work|framework)\s+"
        r"(improves|achieves|shows|demonstrates|presents)\s+"
        r"(performance|results|accuracy|improvement|state-of-the-art|effectiveness)\b",
        re.IGNORECASE,
    ),
    # "future/further/more work/research is/are needed/required/warranted"
    re.compile(
        r"\b(future|further|more)\s+(work|research|investigation|study)\s+"
        r"(is|are)\s+(needed|required|warranted|necessary)\b",
        re.IGNORECASE,
    ),
    # Responses starting with vague framing rather than direct analysis
    re.compile(
        r"^(in\s+conclusion|to\s+summarize|to\s+conclude),?\s+"
        r"(the|this|these)\s+(paper|method|approach|model)",
        re.IGNORECASE,
    ),
]

# Threshold: if ≥ this many generic phrases/patterns match → reject.
_GENERIC_REJECT_THRESHOLD = 3


# ─────────────────────────────────────────────────────────────────────────────
# DATA TYPES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class GeneratedSample:
    """One AIS reasoning dataset sample, ready for JSONL serialisation."""
    instruction:  str
    context:      str
    response:     str
    source_type:  str  = "ais"
    task_type:    str  = ""
    metadata:     dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "instruction": self.instruction,
            "context":     self.context,
            "response":    self.response,
            "source_type": self.source_type,
            "task_type":   self.task_type,
            "metadata":    self.metadata,
        }


@dataclass
class GenerationState:
    """
    Persisted checkpoint state for resumable generation.
    """
    completed_count:   int          = 0
    attempt_count:     int          = 0
    accepted_hashes:   list[str]    = field(default_factory=list)
    paper_usage:       dict[str, int] = field(default_factory=dict)
    task_counts:       dict[str, int] = field(default_factory=dict)
    task_attempts:     dict[str, int] = field(default_factory=dict)
    template_usage:    dict[str, int] = field(default_factory=dict)
    rejection_reasons: dict[str, int] = field(default_factory=dict)
    start_time:        float          = field(default_factory=time.time)
    last_save_time:    float          = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "completed_count":   self.completed_count,
            "attempt_count":     self.attempt_count,
            "accepted_hashes":   self.accepted_hashes,
            "paper_usage":       self.paper_usage,
            "task_counts":       self.task_counts,
            "task_attempts":     self.task_attempts,
            "template_usage":    self.template_usage,
            "rejection_reasons": self.rejection_reasons,
            "start_time":        self.start_time,
            "last_save_time":    self.last_save_time,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "GenerationState":
        return cls(
            completed_count   = d.get("completed_count", 0),
            attempt_count     = d.get("attempt_count", 0),
            accepted_hashes   = d.get("accepted_hashes", []),
            paper_usage       = d.get("paper_usage", {}),
            task_counts       = d.get("task_counts", {}),
            task_attempts     = d.get("task_attempts", {}),
            template_usage    = d.get("template_usage", {}),
            rejection_reasons = d.get("rejection_reasons", {}),
            start_time        = d.get("start_time", time.time()),
            last_save_time    = d.get("last_save_time", time.time()),
        )


# ─────────────────────────────────────────────────────────────────────────────
# CHECKPOINT MANAGER
# ─────────────────────────────────────────────────────────────────────────────

class CheckpointManager:
    """
    Handles incremental JSONL writes and JSON state persistence.

    Design:
      - Samples written to JSONL as they pass quality gates (append mode).
      - State written every SAVE_EVERY accepted samples.
      - On resume, accepted_hashes are loaded to skip already-seen seeds.
      - File is opened in append mode — safe for partial runs.
    """

    def __init__(
        self,
        output_file: Path = OUTPUT_FILE,
        state_file:  Path = STATE_FILE,
    ) -> None:
        self.output_file = output_file
        self.state_file  = state_file
        output_file.parent.mkdir(parents=True, exist_ok=True)

    def load_state(self) -> GenerationState:
        if not self.state_file.exists():
            log.info("No checkpoint found — starting fresh.")
            return GenerationState()
        try:
            with self.state_file.open() as f:
                d = json.load(f)
            state = GenerationState.from_dict(d)
            # Sanity: task_attempts should sum close to attempt_count.
            # If severely underreported (< 20% of attempts), emit a warning.
            hist_attempts = sum(state.task_attempts.values())
            if state.attempt_count > 10 and hist_attempts < state.attempt_count * 0.20:
                log.warning(
                    f" task_attempts={hist_attempts} << attempt_count={state.attempt_count}. "
                    f"Historical attempt tracking was underreported (pre-v1.2 checkpoint). "
                    f"Scheduler will use current-run tracking for balance."
                )
            log.info(
                f"Checkpoint loaded: completed={state.completed_count} "
                f"hist_attempts={state.attempt_count} "
                f"task_attempts={dict(state.task_attempts)} "
                f"papers_seen={len(state.paper_usage)}"
            )
            return state
        except Exception as exc:
            log.warning(f"Checkpoint load failed ({exc}) — starting fresh.")
            return GenerationState()

    def save_state(self, state: GenerationState) -> None:
        state.last_save_time = time.time()
        try:
            with self.state_file.open("w") as f:
                json.dump(state.to_dict(), f, indent=2)
        except Exception as exc:
            log.error(f"State save failed: {exc}")

    def append_sample(self, sample: GeneratedSample) -> None:
        """Append one sample to the JSONL file (line-level atomic write)."""
        try:
            with self.output_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")
        except Exception as exc:
            log.error(f"Sample write failed: {exc}")

    def count_existing(self) -> int:
        """Count lines in existing JSONL."""
        if not self.output_file.exists():
            return 0
        try:
            with self.output_file.open(encoding="utf-8") as f:
                return sum(1 for _ in f)
        except Exception:
            return 0


# ─────────────────────────────────────────────────────────────────────────────
# DIVERSITY TRACKER
# ─────────────────────────────────────────────────────────────────────────────

class DiversityTracker:
    """
    Tracks per-axis usage counters for diversity-balanced generation.

    Enforces:
      - Max samples per paper (prevents paper overfitting)
      - Max samples per task type (prevents task collapse)
      - Max reuse per template/seed (prevents prompt repetition)

    task_attempts is tracked separately from task_counts:
      - task_attempts: incremented on every selection (success OR failure)
      - task_counts: incremented only on success
    """

    def __init__(self, state: GenerationState) -> None:
        self.paper_usage    : dict[str, int] = defaultdict(int, state.paper_usage)
        self.task_counts    : dict[str, int] = defaultdict(int, state.task_counts)
        self.task_attempts  : dict[str, int] = defaultdict(int, state.task_attempts)
        self.template_usage : dict[str, int] = defaultdict(int, state.template_usage)

    def task_allowed(self, task_type: str) -> bool:
        """True if task has not yet reached its sample cap."""
        return self.task_counts.get(task_type, 0) < MAX_SAMPLES_PER_TASK_TYPE

    def template_allowed(self, seed_key: str) -> bool:
        return self.template_usage.get(seed_key, 0) < MAX_TEMPLATE_REUSE

    def paper_allowed(self, paper_id: str) -> bool:
        return self.paper_usage.get(paper_id, 0) < MAX_SAMPLES_PER_PAPER

    def any_paper_allowed(self, paper_ids: list[str]) -> bool:
        """True if at least one paper in the list still has capacity."""
        return any(
            self.paper_usage.get(pid, 0) < MAX_SAMPLES_PER_PAPER
            for pid in paper_ids
        )

    def record(
        self,
        task_type:  str,
        paper_ids:  list[str],
        seed_key:   str,
    ) -> None:
        """Record a SUCCESSFUL sample. Updates task_counts, paper_usage, template_usage."""
        self.task_counts[task_type]   = self.task_counts.get(task_type, 0) + 1
        self.template_usage[seed_key] = self.template_usage.get(seed_key, 0) + 1
        for pid in paper_ids:
            self.paper_usage[pid] = self.paper_usage.get(pid, 0) + 1

    def sync_to_state(self, state: GenerationState) -> None:
        """Sync in-memory counters to the persistent state dict."""
        state.paper_usage    = dict(self.paper_usage)
        state.task_counts    = dict(self.task_counts)
        state.task_attempts  = dict(self.task_attempts)
        state.template_usage = dict(self.template_usage)

    def summary(self) -> str:
        task_dist  = dict(sorted(self.task_counts.items()))
        top_papers = sorted(self.paper_usage.items(), key=lambda x: -x[1])[:5]
        return f"tasks={task_dist} | top_papers={top_papers}"


# ─────────────────────────────────────────────────────────────────────────────
# SEMANTIC DEDUPLICATOR
# ─────────────────────────────────────────────────────────────────────────────

class SemanticDeduplicator:
    """
    Prevents near-duplicate responses entering the dataset within a run.

    Method:
      - Embed each accepted response via registry.embed_texts().
      - Gate new responses: reject if cosine similarity > threshold
        with any existing embedding.

    Note on resume: in-memory embeddings are not persisted across runs.
    Exact-hash dedup across runs is handled via state.accepted_hashes.
    Semantic dedup applies within a single run only (by design — avoids
    expensive cross-run embedding storage).
    """

    def __init__(self, threshold: float = RESPONSE_DEDUP_THRESHOLD) -> None:
        self.threshold   = threshold
        self._embeddings: list[np.ndarray] = []

    def is_duplicate(self, response: str, registry) -> bool:
        if not self._embeddings:
            return False
        try:
            new_emb  = registry.embed_texts([response])[0]
            existing = np.array(self._embeddings)
            from sklearn.metrics.pairwise import cosine_similarity as cs
            sims = cs([new_emb], existing)[0]
            if float(sims.max()) >= self.threshold:
                return True
        except Exception as exc:
            log.debug(f"Dedup check failed (non-fatal): {exc}")
        return False

    def register(self, response: str, registry) -> None:
        """Add newly accepted response embedding to the in-run pool."""
        try:
            emb = registry.embed_texts([response])[0]
            self._embeddings.append(emb)
        except Exception as exc:
            log.debug(f"Dedup register failed (non-fatal): {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# QUALITY GATE
# ─────────────────────────────────────────────────────────────────────────────

class QualityGate:
    """
    Applies all quality filters to a candidate sample.

    Filters (in order):
      1.  Grounding check
      2.  Fallback signal detection
      3.  Confidence threshold (task-unaware global)
      4.  Semantic support threshold (task-aware)  
      5.  Response length minimum
      6.  Multi-paper requirement
      7.  Extractive overlap guard (trigram-based)  
      8.  Generic answer detection 

    All validation paths use TASK_THRESHOLDS — never the global
    MIN_SEMANTIC_SUPPORT. The global is only a last-resort fallback for
    unknown task types (should never occur in practice).
    """

    MIN_RESPONSE_CHARS = 120
    MAX_RESPONSE_CHARS = 2000

    # Task-aware semantic support thresholds.
    # Lower for tasks with structurally weaker retrieval signal (comparison, lineage),
    # higher for reasoning tasks with tight context dependency (multi-hop).
    TASK_THRESHOLDS: dict[str, float] = {
        "cross_paper_comparison": 0.62,
        "citation_lineage":       0.64,
        "retrieval_synthesis":    0.66,
        "tradeoff_analysis":      0.68,
        "failure_analysis":       0.68,
        "multi_hop_reasoning":    0.70,
    }

    def check(
        self,
        response:         str,
        confidence:       float,
        semantic_support: float,
        is_grounded:      bool,
        paper_ids:        list[str],
        task_type:        str,
        context_text:     str,
        fallback_signals: tuple[str, ...],
    ) -> tuple[bool, str]:
        """
        Returns (passed: bool, rejection_reason: str).
        reason is empty string when passed.
        """

        # 1. Grounding
        if not is_grounded:
            return False, "not_grounded"

        # 2. Fallback signal detection
        resp_lower = response.lower()[:300]
        for sig in fallback_signals:
            if sig in resp_lower:
                return False, "fallback_signal"

        # 3. Global confidence threshold
        if confidence < MIN_CONFIDENCE:
            return False, f"low_confidence({confidence:.3f}<{MIN_CONFIDENCE})"

        # 4. Task-aware semantic support threshold 
        # Always look up per-task threshold; fall back to MIN_SEMANTIC_SUPPORT
        # only for unexpected task types (defensive programming).
        task_threshold = self.TASK_THRESHOLDS.get(task_type, MIN_SEMANTIC_SUPPORT)
        if semantic_support < task_threshold:
            return False, (
                f"low_semantic_support("
                f"{semantic_support:.3f}<{task_threshold:.3f})"
            )

        # 5. Response length
        if len(response.strip()) < self.MIN_RESPONSE_CHARS:
            return False, "response_too_short"

        if len(response.strip()) > self.MAX_RESPONSE_CHARS:
            return False, "response_too_long"

        # 6. Multi-paper check
        min_papers = TASK_CONFIG[task_type]["min_papers"]
        if len(set(paper_ids)) < min_papers:
            return False, f"insufficient_papers({len(set(paper_ids))}<{min_papers})"

        # 7. Extractive overlap guard  — tightened to 0.75
        overlap = self._extractive_overlap(response, context_text)
        if overlap > MAX_EXTRACTIVE_OVERLAP:
            return False, f"extractive_overlap({overlap:.2f}>{MAX_EXTRACTIVE_OVERLAP})"

        # 8. Generic answer detection 
        generic_score = self._generic_score(response)
        if generic_score >= _GENERIC_REJECT_THRESHOLD:
            return False, f"generic_response(score={generic_score})"

        return True, ""

    @staticmethod
    def _extractive_overlap(response: str, context: str) -> float:
        """
        Fraction of response word-trigrams that appear verbatim in context.
        Lightweight — no ML dependencies, deterministic.
        """
        def trigrams(text: str) -> set[tuple[str, ...]]:
            words = re.findall(r"\b[a-z]{3,}\b", text.lower())
            return {tuple(words[i:i+3]) for i in range(len(words) - 2)}

        resp_tgrams = trigrams(response)
        if not resp_tgrams:
            return 0.0
        ctx_tgrams  = trigrams(context)
        overlap_n   = len(resp_tgrams & ctx_tgrams)
        return overlap_n / len(resp_tgrams)

    @staticmethod
    def _generic_score(response: str) -> int:
        """
        Returns number of generic signals detected in response.
        Higher score = more generic. Threshold for rejection: _GENERIC_REJECT_THRESHOLD.

        Checks:
          - Substring matches against _GENERIC_PHRASES
          - Regex matches against _GENERIC_REGEX
        """
        score = 0
        resp_lower = response.lower()

        for phrase in _GENERIC_PHRASES:
            if phrase in resp_lower:
                score += 1

        for pattern in _GENERIC_REGEX:
            if pattern.search(response):
                score += 1

        return score


# ─────────────────────────────────────────────────────────────────────────────
# CONTEXT FORMATTER
# ─────────────────────────────────────────────────────────────────────────────

def format_context_for_dataset(context_items: list) -> str:
    """
    Format context items for the `context` field of the output schema.

    Matches production prompt format exactly (same as _build_prompt in ais.py),
    so the SFT training distribution aligns with inference-time context format.

    Format per item:
        [paper_id|section]
        <text truncated to 800 chars>
    """
    PROMPT_CONTEXT_CHARS = 800
    parts = []
    for item in context_items:
        parts.append(
            f"[{item.paper_id}|{item.section}]\n"
            f"{item.text[:PROMPT_CONTEXT_CHARS]}"
        )
    return "\n\n".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# TASK SCHEDULER
# ─────────────────────────────────────────────────────────────────────────────

class TaskScheduler:
    """
    Selects next task type using deficit-weighted probabilistic scheduling.

    Key fix: separate tracking of per-run attempts vs historical.
    The scheduler uses `_run_attempts` (current run only) for the over-attempt
    cap check, and the DiversityTracker's cumulative `task_attempts` for
    long-term balance. This prevents historical skew from a prior run suppressing
    tasks that haven't been tried much in the current run.

    Example: if a previous run failed heavily on `failure_analysis` (high
    task_attempts in state), the next run's scheduler should still try it freely
    until it's genuinely over-represented in the CURRENT run.
    """

    _TARGET_FRAC: dict[str, float] = {t: 1.0 / len(TASK_TYPES) for t in TASK_TYPES}

    def __init__(self, diversity_tracker: DiversityTracker) -> None:
        self._tracker      = diversity_tracker
        self._rng          = random.Random(42)
        #  Current-run attempt counts — reset to zero on each builder init.
        self._run_attempts : dict[str, int] = defaultdict(int)

    def record_attempt(self, task_type: str) -> None:
        """
        Called once per scheduling decision (success or failure).
        Updates both the run-level counter and the cumulative tracker.
        """
        self._run_attempts[task_type] += 1
        self._tracker.task_attempts[task_type] = (
            self._tracker.task_attempts.get(task_type, 0) + 1
        )

    def next_task(self, completed: int) -> Optional[str]:
        """
        Return next task type to attempt, or None if all tasks are capped.

        Selection logic:
          1. Filter to tasks that haven't hit their sample cap (task_allowed).
          2. Among those, exclude tasks with > SCHEDULER_OVERATTEMPT_CAP fraction
             of THIS RUN's total attempts (prevents failure loops).
          3. From eligible tasks, weight by deficit from target distribution
             (using cumulative task_attempts for long-term balance).
          4. If all eligible tasks are at target → uniform random from allowed.
          5. If no tasks are eligible after cap filter → fall back to uniform
             across allowed (prevents deadlock).
        """
        allowed = [t for t in TASK_TYPES if self._tracker.task_allowed(t)]
        if not allowed:
            return None

        #  Per-run over-attempt cap using current-run counters only.
        run_total = max(sum(self._run_attempts.values()), 1)
        not_overattempted = [
            t for t in allowed
            if (self._run_attempts.get(t, 0) / run_total) < SCHEDULER_OVERATTEMPT_CAP
        ]

        # If all allowed tasks are over-represented this run (can happen when
        # tasks fail repeatedly with non-retrieval reasons), fall back to uniform.
        eligible = not_overattempted if not_overattempted else allowed

        # Compute deficit using cumulative task_attempts for stable long-term balance.
        total_cumul = max(sum(self._tracker.task_attempts.values()), 1)
        deficits: dict[str, float] = {}
        for t in eligible:
            current_frac = self._tracker.task_attempts.get(t, 0) / total_cumul
            target_frac  = self._TARGET_FRAC[t]
            deficits[t]  = max(0.0, target_frac - current_frac)

        total_deficit = sum(deficits.values())
        if total_deficit < 1e-6:
            # All tasks near their target fraction — pick uniformly from eligible.
            return self._rng.choice(eligible)

        weights = [deficits[t] for t in eligible]
        return self._rng.choices(eligible, weights=weights, k=1)[0]

    def next_seed(self, task_type: str, state: GenerationState) -> tuple[str, str]:
        """
        Select a seed query for the given task type, avoiding over-reused seeds.
        Returns (seed_query, seed_key) where seed_key is used for usage tracking.
        """
        base_pool = SEED_QUERIES.get(task_type, [])
        pool: list[str] = []
        for s in base_pool:
            pool.extend(expand_seed_variants(s))

        if not pool:
            raise ValueError(f"No seed queries for task_type={task_type}")

        shuffled = pool.copy()
        self._rng.shuffle(shuffled)

        for seed in shuffled:
            key = f"{task_type}::{hashlib.md5(seed.encode()).hexdigest()[:8]}"
            if self._tracker.template_allowed(key):
                return seed, key

        # All seeds at cap — pick the least-used.
        usage = state.template_usage
        return min(
            [(s, f"{task_type}::{hashlib.md5(s.encode()).hexdigest()[:8]}") for s in pool],
            key=lambda x: usage.get(x[1], 0),
        )

    def build_instruction(self, seed_query: str, task_type: str) -> str:
        """Produce a varied instruction from the seed query."""
        style = self._rng.choice(INSTRUCTION_STYLES)
        if style:
            return f"{style}{seed_query}"
        return seed_query


# ─────────────────────────────────────────────────────────────────────────────
# RETRIEVAL ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────────────────

class RetrievalOrchestrator:
    """
    Manages retrieval for dataset generation.

    Wraps retrieve_pipeline with:
      - Task-appropriate settings (multi_hop, graph expansion)
      - Graph agent lazy load (only for graph-eligible tasks)
      - Per-call latency logging
      - Error isolation (returns None on failure)

    Graph expansion calibration:
      - citation_lineage, retrieval_synthesis: graph_always=True — never skip
        based on top-chunk score because graph bridges are the point of these tasks.
      - cross_paper_comparison, multi_hop_reasoning: skip only if top score > 0.85
        (standard GraphAgent internal threshold applies).
      - tradeoff_analysis, failure_analysis: no graph.
    """

    def __init__(self) -> None:
        self._graph_agent = None
        self._graph_tried = False

    def _try_load_graph(self) -> None:
        """
        Lazy load GraphAgent with graceful fallback.

        sys.path is pre-patched at module load time (see _patch_sys_path_for_graph_agent).
        This ensures graph_agent._get_rs() can `import retrieval_system` as a flat module.
        """
        if self._graph_tried:
            return
        self._graph_tried = True
        try:
            # Try ai.graph_agent first (standard project layout)
            try:
                from ai.graph_agent import GraphAgent
            except ImportError:
                from graph_agent import GraphAgent

            self._graph_agent = GraphAgent()

            if self._graph_agent._enabled:
                log.info("GraphAgent loaded and enabled.")
            else:
                log.warning(
                    "GraphAgent loaded but DISABLED (graph data not available "
                    "or paper index build failed). Graph expansion will be skipped."
                )
                self._graph_agent = None

        except Exception as exc:
            log.warning(
                f"GraphAgent unavailable: {exc} — graph expansion disabled. "
                f"(Check that graph_data/graphs/hybrid_graph.json exists and "
                f"retrieval_system is importable as a flat module.)"
            )
            self._graph_agent = None

    def retrieve(
        self,
        query:     str,
        task_type: str,
        registry,
    ):
        """
        Execute retrieval for a seed query.
        Returns RetrievalResult or None on hard failure.
        """
        cfg = TASK_CONFIG[task_type]
        t0  = time.perf_counter()

        try:
            retrieve_pipeline, *_ = _import_retrieval()

            result = retrieve_pipeline(
                query,
                multi_hop    = cfg["multi_hop"],
                is_complex   = True,
                allow_rerank = cfg["allow_rerank"],
                compress     = True,
                use_cache    = True,
            )

            latency = time.perf_counter() - t0
            n_chunks = len(result.chunks)
            papers   = result.papers

            log.info(
                f"Retrieval: task={task_type} "
                f"chunks={n_chunks} papers={papers} "
                f"grounded={result.is_grounded} latency={latency:.2f}s"
            )

            # ── Selective graph expansion ─────────────────────────────────
            # Only attempt graph for tasks where use_graph=True.
            if cfg["use_graph"] and n_chunks >= 2:
                result = self._expand_with_graph(query, result, task_type, registry)

            return result

        except Exception as exc:
            log.error(f"Retrieval failed for task={task_type}: {exc}")
            return None

    def _expand_with_graph(self, query: str, result, task_type: str, registry):
        """
        Attempt graph expansion on an existing retrieval result.

        Skip logic per task:
          - graph_always=True tasks (citation_lineage, retrieval_synthesis):
            ALWAYS attempt graph — do NOT skip based on top chunk score.
          - Other graph tasks: skip if top score > 0.85 (high-confidence hit,
            graph adds diminishing value; GraphAgent also has its own 0.85 gate).

        Returns original result if expansion fails or is skipped.
        """
        self._try_load_graph()

        if self._graph_agent is None:
            return result

        cfg = TASK_CONFIG[task_type]

        # graph_always tasks bypass the score-based skip.
        if not cfg.get("graph_always", False):
            # For standard graph tasks, skip if top retrieval chunk is very strong.
            if result.chunks and result.chunks[0].score > 0.85:
                log.debug(
                    f"Graph expansion skipped for task={task_type}: "
                    f"high-confidence retrieval (score={result.chunks[0].score:.3f})"
                )
                return result

        # Map task type to graph query type (used for section preference boosts).
        query_type_map = {
            "cross_paper_comparison": "comparison",
            "multi_hop_reasoning":    "method",
            "citation_lineage":       "general",   # broad section preference for lineage
            "tradeoff_analysis":      "application",
            "failure_analysis":       "general",
            "retrieval_synthesis":    "comparison",
        }
        query_type = query_type_map.get(task_type, "general")

        try:
            # Safely get query embedding — cached on registry.
            #  cached_query_embed is confirmed to exist on ModelRegistry
            # (lru_cache decorated, defined in retrieval_system.py line 393).
            try:
                query_emb = registry.cached_query_embed(query)
            except AttributeError:
                # Defensive fallback in case registry variant lacks cached_query_embed.
                query_emb = registry.embed_texts([query])[0]

            expanded_chunks, stats = self._graph_agent.expand(
                query      = query,
                chunks     = result.chunks,
                query_type = query_type,
                query_emb  = query_emb,
            )
            stats.log()

            if len(expanded_chunks) > len(result.chunks):
                added = len(expanded_chunks) - len(result.chunks)
                log.info(
                    f"Graph expanded: +{added} chunks for task={task_type} "
                    f"(total: {len(result.chunks)} → {len(expanded_chunks)})"
                )
                result.chunks   = expanded_chunks
                result.papers   = list(dict.fromkeys(c.paper_id for c in expanded_chunks))
                result.sections = [c.section for c in expanded_chunks]

        except Exception as exc:
            log.warning(f"Graph expansion failed (non-fatal): {exc}")

        return result


# ─────────────────────────────────────────────────────────────────────────────
# PROMPT BUILDER FOR HARD REASONING
# ─────────────────────────────────────────────────────────────────────────────

def build_generation_prompt(
    instruction:   str,
    context_items: list,
    task_type:     str,
) -> str:
    """
    Build a task-specific generation prompt.

    Uses task-type-aware system instructions to elicit hard analytical reasoning
    (not extraction) from the LLM.

    Matches production prompt format from ais.py so SFT training distribution
    aligns with inference-time context format.
    """
    PROMPT_CONTEXT_CHARS = 800

    task_instructions: dict[str, str] = {
        "cross_paper_comparison": (
            "Compare and contrast directly. Structure: brief overview → key architectural "
            "or methodological differences → technical reasoning about WHY the designs differ "
            "→ tradeoffs and conditions. "
            "Do NOT simply list facts — analyse the underlying design decisions."
            "Limit comparison to the most important architectural, training, and evaluation differences only."
            "Avoid discussing more than 3 major differences unless explicitly necessary."
        ),
        "multi_hop_reasoning": (
            "Provide concise but rigorous causal reasoning grounded strictly in retrieved evidence. Focus on mechanism-level explanation rather than general discussion. Avoid repetition and unnecessary framing language. "
            "explain each intermediate dependency with evidence → reach a grounded conclusion. "
            "Every reasoning step must be anchored in the retrieved context."
        ),
        "citation_lineage": (
            "Trace how ideas evolved across the retrieved papers. "
            "Identify specifically: which prior concepts were adopted unchanged, which were "
            "modified and how, and which are genuinely novel. "
            "Be precise about technical lineage — not 'inspired by' but HOW and WHY."
            "Trace only the most direct and technically meaningful lineage relationships."
        ),
        "tradeoff_analysis": (
            "Analyze the tradeoff using concrete evidence from retrieved context. Focus on the technical mechanism causing the tradeoff and conditions where it changes. Prefer dense technical reasoning over verbose explanation."
            "quantify or qualify the magnitude with evidence → explain the underlying technical "
            "cause → identify conditions under which the tradeoff shifts or reverses. "
            "Ground every claim in the retrieved context."
        ),
        "failure_analysis": (
            "Identify the specific failure condition, its technical root cause, and the boundary conditions where it occurs. Avoid generic statements or speculative limitations unsupported by retrieved evidence."
            "explain the technical root cause → describe the boundary conditions where it occurs "
            "→ assess whether the limitation is acknowledged or implicit in the papers. "
            "Be specific — avoid generic statements like 'may not generalise'."
        ),
        "retrieval_synthesis": (
            "Synthesize evidence across retrieved sources into a unified technical explanation. Highlight agreements, contradictions, and mechanism-level differences without summarizing papers independently."
            "Where papers converge, consolidate clearly. Where they conflict or differ, explicitly "
            "flag the discrepancy and reason about it. "
            "Do NOT summarise each paper separately — integrate and analyse across sources."
            "Focus on synthesizing the strongest shared evidence rather than covering every retrieved detail."
        ),
    }

    task_instr = task_instructions.get(
        task_type,
        "Answer precisely and analytically using only the retrieved context.",
    )

    ctx_block = "\n\n".join(
        f"[{item.paper_id}|{item.section}]\n{item.text[:PROMPT_CONTEXT_CHARS]}"
        for item in context_items
    )

    return f"""You are a research assistant AI for academic computer vision papers.
Your goal is to provide rigorous, grounded, analytically rich responses.

--- STRICT RULES ---
1. Use ONLY the provided context. Do NOT use general knowledge.
2. Cite using paper IDs from context headers, e.g. [2312.02974].
3. Do NOT hallucinate or invent facts not present in the context.
4. Do NOT summarise each source separately — synthesise and reason across sources.
5. If the context does not support part of the question, state this explicitly.
6. Avoid generic conclusions like "more research is needed" or "the model performs better".
   Instead, specify what the evidence actually shows and why it matters.
7. Prefer dense technical reasoning over verbose explanation.
8. Avoid repeating the question or earlier conclusions.
9. Do not use unnecessary framing phrases like
   'to summarize', 'in conclusion', or
   'the paper demonstrates'.
10. Keep the response under 4 concise paragraphs.
11. Prioritize the most important findings only.
12. Avoid exhaustive comparisons, enumerations, or repeated evidence.


--- TASK INSTRUCTION ---
{task_instr}

--- CONTEXT ---
{ctx_block if ctx_block else "No relevant context retrieved from corpus."}

--- QUESTION ---
{instruction}

--- ANSWER ---
"""


# ─────────────────────────────────────────────────────────────────────────────
# GENERATION REPORT
# ─────────────────────────────────────────────────────────────────────────────

def print_generation_report(
    state:   GenerationState,
    target:  int,
    elapsed: float,
) -> None:
    """Print a structured generation summary to stdout."""

    completed   = state.completed_count
    attempts    = state.attempt_count
    accept_rate = completed / max(attempts, 1)
    throughput  = completed / max(elapsed / 60, 0.01)

    reasons   = sorted(state.rejection_reasons.items(), key=lambda x: -x[1])
    task_dist = {t: state.task_counts.get(t, 0) for t in TASK_TYPES}
    top_papers = sorted(state.paper_usage.items(), key=lambda x: -x[1])[:8]

    print("\n" + "=" * 70)
    print("  AIS DATASET GENERATION REPORT")
    print("=" * 70)
    print(f"  Target:          {target}")
    print(f"  Completed:       {completed}")
    print(f"  Attempts:        {attempts}")
    print(f"  Acceptance rate: {accept_rate:.1%}")
    print(f"  Throughput:      {throughput:.1f} samples/min")
    print(f"  Elapsed:         {elapsed/60:.1f} min")
    print()
    print("  Task distribution:")
    for t, n in task_dist.items():
        bar = "█" * (n // 2) if n else ""
        attempts_t = state.task_attempts.get(t, 0)
        acc_t = f"{n/max(attempts_t,1):.0%}" if attempts_t else "—"
        print(f"    {t:<28}  {n:>3}  (att={attempts_t}, acc={acc_t})  {bar}")
    print()
    print("  Top papers by usage:")
    for pid, cnt in top_papers:
        print(f"    {pid:<30}  {cnt}")
    print()
    if reasons:
        print("  Rejection reasons (top 10):")
        for reason, cnt in reasons[:10]:
            pct = cnt / max(attempts, 1)
            print(f"    {reason:<44}  {cnt:>4}  ({pct:.1%})")
    print("=" * 70 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN BUILDER CLASS
# ─────────────────────────────────────────────────────────────────────────────

class AISDatasetBuilder:
    """
    Production AIS reasoning dataset generator.

    Orchestrates the full generation pipeline:
      1. Load / resume checkpoint
      2. Initialise retrieval system and registry (once)
      3. Schedule task types (deficit-weighted, balanced)
      4. For each attempt:
         a. Select seed query
         b. Retrieve with task-appropriate settings
         c. Select contexts (reuse AIS logic)
         d. Generate response (1 LLM call)
         e. Verify grounding (embedding-based)
         f. Apply quality gate (confidence + semantic + extractive + generic)
         g. Semantic deduplicate (within run)
         h. Record + append to JSONL
      5. Checkpoint every SAVE_EVERY samples
      6. Print generation report
    """

    def __init__(
        self,
        target:     int  = TARGET_MAX,
        save_every: int  = SAVE_EVERY,
        resume:     bool = True,
        seed:       int  = 42,
    ) -> None:
        self.target      = min(max(target, TARGET_MIN), TARGET_MAX)
        self.save_every  = save_every
        self.resume      = resume
        self._rng        = random.Random(seed)

        self._checkpoint = CheckpointManager()
        self._quality    = QualityGate()
        self._deduper    = SemanticDeduplicator()
        self._retrieval  = RetrievalOrchestrator()

        # Loaded during run()
        self._registry        = None
        self._state           = None
        self._diversity       = None
        self._scheduler       = None

        # Production imports (loaded once at run time)
        self._retrieve_pipeline = None
        self._select_contexts   = None
        self._verify_answer     = None
        self._call_llm          = None
        self._ContextItem       = None
        self._FALLBACK_SIGNALS  = None
        self._get_registry      = None
        self._RetrievalPlan     = None
        self._QueryType         = None

    # ── Initialisation ────────────────────────────────────────────────────

    def _load_imports(self) -> None:
        log.info("Loading production modules ...")

        (
            self._retrieve_pipeline,
            self._get_registry,
            _,
            _,
            _,
            _,
            self._QueryType,
            _,
        ) = _import_retrieval()

        (
            self._select_contexts,
            self._verify_answer,
            _,
            _,
            _,
            self._ContextItem,
            _,
            self._RetrievalPlan,
            _,
            self._FALLBACK_SIGNALS,
        ) = _import_ais()

        self._call_llm, self._AIS_MAX_TOKENS, _ = _import_llm()

        log.info("Production modules loaded.")

    def _load_registry(self) -> None:
        log.info("Initialising model registry ...")
        self._registry = self._get_registry()
        log.info("Registry ready.")

    def _load_state(self) -> None:
        if self.resume:
            self._state = self._checkpoint.load_state()
        else:
            self._state = GenerationState()
            if self._checkpoint.output_file.exists():
                log.warning(
                    f"Overwrite mode: removing existing output file "
                    f"{self._checkpoint.output_file}"
                )
                self._checkpoint.output_file.unlink()

        self._diversity  = DiversityTracker(self._state)
        self._scheduler  = TaskScheduler(self._diversity)

        # Log scheduler state after resume so it's auditable.
        log.info(
            f"Scheduler initialised: "
            f"task_counts={dict(self._diversity.task_counts)} "
            f"task_attempts={dict(self._diversity.task_attempts)}"
        )

    # ── Core generation step ──────────────────────────────────────────────

    def _attempt_sample(
        self,
        task_type:  str,
        seed_query: str,
    ) -> Optional[GeneratedSample]:
        """
        Full generation pipeline for one sample attempt.
        Returns GeneratedSample on success, None on any failure or quality rejection.
        """

        # ── Step 1: Retrieve ────────────────────────────────────────────
        result = self._retrieval.retrieve(seed_query, task_type, self._registry)

        if result is None or not result.chunks or not result.is_grounded:
            self._record_rejection("no_retrieval")
            return None

        if len(result.papers) < 1:
            self._record_rejection("no_papers_retrieved")
            return None

        # ── Step 2: Diversity pre-check on retrieved papers ─────────────
        if not self._diversity.any_paper_allowed(result.papers):
            self._record_rejection("paper_cap_reached")
            return None

        max_usage = max(
            self._diversity.paper_usage.get(pid, 0)
            for pid in result.papers
        )

        skip_prob = min(0.08 * max_usage, 0.45)

        if self._rng.random() < skip_prob:
            self._record_rejection("paper_reuse_decay")
            return None

        # ── Step 3: Context selection (reuse AIS logic) ─────────────────
        plan = self._build_retrieval_plan(task_type)

        try:
            ctx_items = self._select_contexts(
                seed_query, result, plan, self._registry
            )
        except Exception as exc:
            log.debug(f"Context selection failed: {exc}")
            self._record_rejection("context_selection_error")
            return None

        # Minimum context items required per task.
        # failure_analysis allows single-paper grounding (1 context).
        #  Relaxed for failure_analysis: 1 strong context is sufficient.
        min_ctx = 1 if task_type == "failure_analysis" else 2

        if len(ctx_items) < min_ctx:
            self._record_rejection("insufficient_contexts")
            return None

        # ── Step 4: Build instruction ────────────────────────────────────
        instruction = self._scheduler.build_instruction(seed_query, task_type)

        # ── Step 5: Build prompt and generate (1 LLM call) ──────────────
        prompt = build_generation_prompt(instruction, ctx_items, task_type)

        try:
            response = self._call_llm(
                prompt,
                max_tokens  = self._AIS_MAX_TOKENS,
                temperature = 0.08,
                retries     = 2,
                task_type   = "ais",
            )
        except Exception as exc:
            log.error(f"LLM call failed: {exc}")
            self._record_rejection("llm_error")
            return None

        if not response or len(response.strip()) < 50:
            self._record_rejection("empty_or_short_response")
            return None

        # ── Step 6: Verify grounding (AIS verifier) ─────────────────────
        try:
            verification = self._verify_answer(
                answer        = response,
                context_items = ctx_items,
                query         = seed_query,
                registry      = self._registry,
            )
        except Exception as exc:
            log.debug(f"Verification failed: {exc}")
            self._record_rejection("verification_error")
            return None

        # ── Step 7: Detect fallback signals ─────────────────────────────
        resp_lower  = response.lower()[:300]
        is_fallback = any(sig in resp_lower for sig in self._FALLBACK_SIGNALS)

        # Grounding condition: retrieval confirmed grounded + no fallback signals
        # + verifier did not hard-fail + sufficient context items.
        # failure_analysis allows single context (min_ctx=1 above).
        is_grounded = (
            result.is_grounded
            and not is_fallback
            and verification.verdict in ("pass", "low_confidence")
            and len(ctx_items) >= min_ctx
        )

        # ── Step 8: Format context for output ───────────────────────────
        context_str = format_context_for_dataset(ctx_items)
        paper_ids   = list(dict.fromkeys(i.paper_id for i in ctx_items))
        graph_used  = any(getattr(i, "source", "") == "graph" for i in ctx_items)

        # ── Step 9: Quality gate ─────────────────────────────────────────
        passed, reason = self._quality.check(
            response         = response,
            confidence       = verification.confidence,
            semantic_support = verification.semantic_support,
            is_grounded      = is_grounded,
            paper_ids        = paper_ids,
            task_type        = task_type,
            context_text     = context_str,
            fallback_signals = self._FALLBACK_SIGNALS,
        )

        if not passed:
            self._record_rejection(reason)
            log.info(
                f"✗ Rejected | task={task_type} | "
                f"conf={verification.confidence:.3f} | "
                f"sem={verification.semantic_support:.3f} | "
                f"reason={reason}"
            )
            return None

        # ── Step 10: Semantic deduplication ─────────────────────────────
        if self._deduper.is_duplicate(response, self._registry):
            self._record_rejection("semantic_duplicate")
            return None

        # ── Step 11: Assemble sample ─────────────────────────────────────
        sample = GeneratedSample(
            instruction = instruction,
            context     = context_str,
            response    = response,
            source_type = "ais",
            task_type   = task_type,
            metadata    = {
                "paper_ids":        paper_ids,
                "grounded":         True,
                "confidence":       round(verification.confidence, 4),
                "semantic_support": round(verification.semantic_support, 4),
                "multi_hop":        TASK_CONFIG[task_type]["multi_hop"],
                "graph_used":       graph_used,
                "retrieval_depth":  len(set(paper_ids)),
                "difficulty":       TASK_CONFIG[task_type]["difficulty"],
                "hallucination_ratio": round(verification.hallucination_ratio, 4),
                "context_coverage":    round(verification.context_coverage, 4),
            },
        )

        log.info(
            f"✓ Accepted | task={task_type} | "
            f"conf={verification.confidence:.3f} | "
            f"sem={verification.semantic_support:.3f} | "
            f"papers={paper_ids} | graph={graph_used}"
        )
        return sample

    def _build_retrieval_plan(self, task_type: str):
        """
        Construct a RetrievalPlan for context selection.
        Maps task type to preferred retrieval strategy and sections.
        """
        QueryType     = self._QueryType
        RetrievalPlan = self._RetrievalPlan

        section_map: dict[str, list[str]] = {
            "cross_paper_comparison": ["abstract", "results", "conclusion", "discussion"],
            "multi_hop_reasoning":    ["method", "implementation", "ablation", "results"],
            "citation_lineage":       ["introduction", "abstract", "related", "method"],
            "tradeoff_analysis":      ["results", "ablation", "conclusion", "discussion"],
            "failure_analysis":       ["limitations", "conclusion", "discussion", "ablation"],
            "retrieval_synthesis":    ["abstract", "results", "conclusion", "method"],
        }

        strategy_map: dict[str, str] = {
            "cross_paper_comparison": "cross_paper_comparison",
            "multi_hop_reasoning":    "methodology_deep_dive",
            "citation_lineage":       "broad_retrieval",
            "tradeoff_analysis":      "cross_paper_comparison",
            "failure_analysis":       "broad_retrieval",
            "retrieval_synthesis":    "cross_paper_comparison",
        }

        if task_type == "citation_lineage":
            max_contexts = 7
        elif task_type == "retrieval_synthesis":
            max_contexts = 6
        else:
            max_contexts = 5

        return RetrievalPlan(
            query_type         = QueryType.COMPARISON,
            strategy           = strategy_map.get(task_type, "broad_retrieval"),
            multi_hop          = TASK_CONFIG[task_type]["multi_hop"],
            max_contexts       = max_contexts,
            preferred_sections = section_map.get(task_type, ["abstract", "method", "results"]),
        )

    def _record_rejection(self, reason: str) -> None:
        self._state.rejection_reasons[reason] = (
            self._state.rejection_reasons.get(reason, 0) + 1
        )

    # ── Main generation loop ──────────────────────────────────────────────

    def run(self) -> int:
        """
        Main generation loop. Returns number of samples generated this run.

        task_attempts is synced to state immediately afte
        scheduling decision (not only on success). This means on resume, the
        scheduler's historical attempt distribution is accurate.

        Per-run attempt counts are tracked independently in
        scheduler._run_attempts, preventing historical skew from suppressing
        tasks in a new run.
        """
        log.info(
            f"AIS Dataset Builder v1.2 starting | "
            f"target={self.target} | save_every={self.save_every} | resume={self.resume}"
        )

        self._load_imports()
        self._load_registry()
        self._load_state()

        start_time   = time.time()
        already_done = self._state.completed_count

        max_attempts_this_run = (
            max(self.target - already_done, 1)
            * MAX_ATTEMPTS_MULTIPLIER
        )
        # Guard: always allow at least 50 attempts even if nearly at target.
        max_attempts_this_run = max(max_attempts_this_run, 50)

        attempts_this_run = 0
        new_this_run      = 0

        log.info(
            f"Resuming from: completed={already_done} | "
            f"max_attempts_this_run={max_attempts_this_run}"
        )

        # ── Generation loop ───────────────────────────────────────────────
        while self._state.completed_count < self.target:

            self._state.attempt_count += 1
            attempts_this_run         += 1

            if attempts_this_run > max_attempts_this_run:
                log.warning(
                    f"Attempt ceiling reached ({max_attempts_this_run}) — stopping."
                )
                break

            # ── Select task type ─────────────────────────────────────────
            task_type = self._scheduler.next_task(self._state.completed_count)
            if task_type is None:
                log.warning("All task types at cap — stopping.")
                break

            
            # so task_attempts is accurate on resume regardless of outcome.
            self._scheduler.record_attempt(task_type)
            # Flush task_attempts to state immediately (not just on success).
            self._state.task_attempts = dict(self._diversity.task_attempts)

            # ── Select seed query ─────────────────────────────────────────
            seed_query, seed_key = self._scheduler.next_seed(task_type, self._state)

            log.info(
                f"Attempt {self._state.attempt_count} | "
                f"task={task_type} | seed_key={seed_key} | "
                f"completed={self._state.completed_count}/{self.target}"
            )

            # ── Generate ──────────────────────────────────────────────────
            sample = self._attempt_sample(task_type, seed_query)

            if sample is None:
                continue

            # ── Register diversity ────────────────────────────────────────
            paper_ids = sample.metadata.get("paper_ids", [])
            self._diversity.record(task_type, paper_ids, seed_key)
            self._diversity.sync_to_state(self._state)

            # ── Register deduplication ───────────────────────────────────
            self._deduper.register(sample.response, self._registry)

            # ── Write sample ──────────────────────────────────────────────
            self._checkpoint.append_sample(sample)
            self._state.completed_count += 1

            # Track accepted hash for cross-run exact dedup.
            resp_hash = hashlib.md5(sample.response.encode()).hexdigest()
            self._state.accepted_hashes.append(resp_hash)

            new_this_run += 1

            # ── Progress log ──────────────────────────────────────────────
            elapsed = time.time() - start_time
            log.info(
                f"Progress: {self._state.completed_count}/{self.target} | "
                f"acceptance={self._state.completed_count/max(self._state.attempt_count,1):.1%} | "
                f"elapsed={elapsed/60:.1f}min | {self._diversity.summary()}"
            )

            # ── Checkpoint ────────────────────────────────────────────────
            if self._state.completed_count % self.save_every == 0:
                self._checkpoint.save_state(self._state)
                log.info(f"Checkpoint saved at {self._state.completed_count} samples.")

        # ── Final checkpoint ──────────────────────────────────────────────
        self._checkpoint.save_state(self._state)

        total_elapsed = time.time() - start_time
        print_generation_report(
            state   = self._state,
            target  = self.target,
            elapsed = total_elapsed,
        )

        log.info(
            f"Generation complete: "
            f"generated_this_run={new_this_run} | "
            f"total={self._state.completed_count} | "
            f"output={self._checkpoint.output_file}"
        )
        return new_this_run


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATION UTILITY
# ─────────────────────────────────────────────────────────────────────────────

def validate_output(path: Path = OUTPUT_FILE) -> dict:
    """
    Offline validation of a completed JSONL file.

    Validation uses task-aware TASK_THRESHOLDS throughout — no fallback
    to the global MIN_SEMANTIC_SUPPORT for known task types. The `passes_quality`
    counter uses the same per-task threshold as the runtime quality gate, ensuring
    validation results are directly comparable to generation acceptance decisions.

    Checks:
      - Schema completeness (all required fields + metadata keys)
      - Quality threshold adherence (task-aware)
      - Task type distribution
      - Paper usage distribution
      - Response length variance (diversity proxy)
      - Exact duplicate detection (hash-based)
      - Generic response detection
    """
    if not path.exists():
        return {"error": f"Output file not found: {path}"}

    samples     : list[dict]  = []
    task_counts : Counter     = Counter()
    paper_usage : Counter     = Counter()
    conf_scores : list[float] = []
    sem_scores  : list[float] = []
    resp_hashes : set[str]    = set()
    duplicates  = 0
    schema_errors = 0
    generic_count = 0

    REQUIRED_FIELDS = {
        "instruction", "context", "response",
        "source_type", "task_type", "metadata",
    }
    REQUIRED_META = {
        "paper_ids", "grounded", "confidence", "semantic_support",
        "multi_hop", "graph_used", "retrieval_depth", "difficulty",
    }

    _gate = QualityGate()

    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                s = json.loads(line)
            except json.JSONDecodeError:
                schema_errors += 1
                continue

            missing      = REQUIRED_FIELDS - set(s.keys())
            meta_missing = REQUIRED_META - set((s.get("metadata") or {}).keys())
            if missing or meta_missing:
                schema_errors += 1
                log.debug(
                    f"Line {lineno}: missing fields={missing} "
                    f"meta_missing={meta_missing}"
                )
                continue

            samples.append(s)
            task_counts[s["task_type"]] += 1
            for pid in s["metadata"].get("paper_ids", []):
                paper_usage[pid] += 1

            conf_scores.append(s["metadata"].get("confidence", 0.0))
            sem_scores.append(s["metadata"].get("semantic_support", 0.0))

            h = hashlib.md5(s["response"].encode()).hexdigest()
            if h in resp_hashes:
                duplicates += 1
            resp_hashes.add(h)

            # Generic detection
            if _gate._generic_score(s["response"]) >= _GENERIC_REJECT_THRESHOLD:
                generic_count += 1

    total = len(samples)
    if total == 0:
        return {"error": "No valid samples found", "schema_errors": schema_errors}

    resp_lengths = [len(s["response"]) for s in samples]
    mean_len     = sum(resp_lengths) / len(resp_lengths)
    std_len      = math.sqrt(
        sum((x - mean_len) ** 2 for x in resp_lengths) / len(resp_lengths)
    )

    grounded_ratio = sum(1 for s in samples if s["metadata"].get("grounded")) / total
    graph_used_n   = sum(1 for s in samples if s["metadata"].get("graph_used"))

    # Task-aware quality check — same thresholds as runtime gate.
    passes_quality = sum(
        1 for s in samples
        if (
            s["metadata"].get("confidence", 0) >= MIN_CONFIDENCE
            and s["metadata"].get("semantic_support", 0)
            >= QualityGate.TASK_THRESHOLDS.get(
                s["task_type"],
                MIN_SEMANTIC_SUPPORT,   # only for truly unknown task types
            )
        )
    )

    summary = {
        "total_samples":        total,
        "schema_errors":        schema_errors,
        "exact_duplicates":     duplicates,
        "generic_responses":    generic_count,
        "grounded_ratio":       round(grounded_ratio, 3),
        "graph_used_count":     graph_used_n,
        "mean_confidence":      round(sum(conf_scores) / len(conf_scores), 3),
        "mean_sem_support":     round(sum(sem_scores) / len(sem_scores), 3),
        "min_confidence":       round(min(conf_scores), 3),
        "min_sem_support":      round(min(sem_scores), 3),
        "passes_quality_gate":  passes_quality,
        "task_distribution":    dict(task_counts.most_common()),
        "unique_papers":        len(paper_usage),
        "top_papers_by_use":    dict(paper_usage.most_common(5)),
        "response_len_mean":    round(mean_len, 1),
        "response_len_std":     round(std_len, 1),
        "response_len_min":     min(resp_lengths),
        "response_len_max":     max(resp_lengths),
        "quality_thresholds_used": {
            t: QualityGate.TASK_THRESHOLDS.get(t, MIN_SEMANTIC_SUPPORT)
            for t in TASK_TYPES
        },
    }
    return summary


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AIS Reasoning Dataset Builder v1.2 — AetherCV Graph-RAG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--target",
        type=int,
        default=TARGET_MAX,
        help=f"Target number of samples ({TARGET_MIN}–{TARGET_MAX}). Default: {TARGET_MAX}",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=SAVE_EVERY,
        help=f"Checkpoint every N accepted samples. Default: {SAVE_EVERY}",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        default=False,
        help="Ignore checkpoint and start fresh (overwrites output file).",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        default=False,
        help="Validate existing output file and print report (no generation).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility. Default: 42",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    if args.validate_only:
        print(f"\nValidating {OUTPUT_FILE} ...")
        result = validate_output(OUTPUT_FILE)
        print(json.dumps(result, indent=2))
        return

    target = min(max(args.target, TARGET_MIN), TARGET_MAX)
    if args.target != target:
        log.warning(
            f"Target clamped to [{TARGET_MIN}, {TARGET_MAX}]: "
            f"{args.target} → {target}"
        )

    builder = AISDatasetBuilder(
        target     = target,
        save_every = args.save_every,
        resume     = not args.no_resume,
        seed       = args.seed,
    )

    try:
        n = builder.run()
        log.info(f"Done. Generated {n} new samples this run.")
    except KeyboardInterrupt:
        log.info("Interrupted by user. State has been saved.")
        sys.exit(0)


if __name__ == "__main__":
    main()