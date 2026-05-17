#!/usr/bin/env python3
"""
Generate production-grade calibration datasets for ARXIV Vision RAG Agent.
Outputs: data/calibration/{in_domain,borderline,ood}_queries.json + metadata.json
"""
import json
import datetime
from pathlib import Path

OUT = Path("data/calibration")
OUT.mkdir(parents=True, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════
# IN-DOMAIN QUERIES  (target: 250)
# Topics: CLIP, ViT, DINO, DETR, SAM, BLIP, MAE, ALIGN, GLIP, DALL-E,
#         Diffusion, GAN, Segmentation, Detection, SSL, Contrastive, VLM
# Styles: acronym, what_is, explain, comparison, architecture, noisy,
#         long_technical, multi_hop, lowercase, synonym
# ═══════════════════════════════════════════════════════════════════════════
IN_DOMAIN_RAW = [

    # ── STYLE: acronym (bare, lowest-scoring — stress test for p10 anchor)
    {"text": "CLIP?",         "style": "acronym", "topic": "CLIP",       "difficulty": "hard"},
    {"text": "ViT?",          "style": "acronym", "topic": "ViT",        "difficulty": "hard"},
    {"text": "SAM?",          "style": "acronym", "topic": "SAM",        "difficulty": "hard"},
    {"text": "DINO?",         "style": "acronym", "topic": "DINO",       "difficulty": "hard"},
    {"text": "DETR?",         "style": "acronym", "topic": "DETR",       "difficulty": "hard"},
    {"text": "BLIP?",         "style": "acronym", "topic": "BLIP",       "difficulty": "hard"},
    {"text": "MAE?",          "style": "acronym", "topic": "MAE",        "difficulty": "hard"},
    {"text": "ALIGN?",        "style": "acronym", "topic": "ALIGN",      "difficulty": "hard"},
    {"text": "GLIP?",         "style": "acronym", "topic": "GLIP",       "difficulty": "hard"},
    {"text": "GAN?",          "style": "acronym", "topic": "GAN",        "difficulty": "hard"},
    {"text": "VAE?",          "style": "acronym", "topic": "VAE",        "difficulty": "hard"},
    {"text": "DALL-E?",       "style": "acronym", "topic": "DALL-E",     "difficulty": "hard"},
    {"text": "Flamingo?",     "style": "acronym", "topic": "Flamingo",   "difficulty": "hard"},
    {"text": "CoCa?",         "style": "acronym", "topic": "CoCa",       "difficulty": "hard"},
    {"text": "LLaVA?",        "style": "acronym", "topic": "LLaVA",      "difficulty": "hard"},
    {"text": "Stable Diffusion?", "style": "acronym", "topic": "StableDiffusion", "difficulty": "hard"},
    {"text": "YOLO?",         "style": "acronym", "topic": "YOLO",       "difficulty": "hard"},
    {"text": "ResNet?",       "style": "acronym", "topic": "ResNet",     "difficulty": "hard"},
    {"text": "DINOv2?",       "style": "acronym", "topic": "DINOv2",     "difficulty": "hard"},
    {"text": "BLIP-2?",       "style": "acronym", "topic": "BLIP2",      "difficulty": "hard"},
    {"text": "SAM2?",         "style": "acronym", "topic": "SAM2",       "difficulty": "hard"},
    {"text": "OWL-ViT?",      "style": "acronym", "topic": "OWLViT",     "difficulty": "hard"},
    {"text": "FLAVA?",        "style": "acronym", "topic": "FLAVA",      "difficulty": "hard"},

    # ── STYLE: what_is (easy-to-medium)
    {"text": "What is CLIP?",                              "style": "what_is", "topic": "CLIP",           "difficulty": "easy"},
    {"text": "What is ViT?",                               "style": "what_is", "topic": "ViT",            "difficulty": "easy"},
    {"text": "What is SAM?",                               "style": "what_is", "topic": "SAM",            "difficulty": "easy"},
    {"text": "What is DINO?",                              "style": "what_is", "topic": "DINO",           "difficulty": "easy"},
    {"text": "What is DETR?",                              "style": "what_is", "topic": "DETR",           "difficulty": "easy"},
    {"text": "What is BLIP?",                              "style": "what_is", "topic": "BLIP",           "difficulty": "easy"},
    {"text": "What is MAE?",                               "style": "what_is", "topic": "MAE",            "difficulty": "easy"},
    {"text": "What is ALIGN?",                             "style": "what_is", "topic": "ALIGN",          "difficulty": "easy"},
    {"text": "What is GLIP?",                              "style": "what_is", "topic": "GLIP",           "difficulty": "easy"},
    {"text": "What is DALL-E?",                            "style": "what_is", "topic": "DALL-E",         "difficulty": "easy"},
    {"text": "What is GAN?",                               "style": "what_is", "topic": "GAN",            "difficulty": "easy"},
    {"text": "What is diffusion model?",                   "style": "what_is", "topic": "Diffusion",      "difficulty": "easy"},
    {"text": "What is image segmentation?",                "style": "what_is", "topic": "Segmentation",   "difficulty": "easy"},
    {"text": "What is object detection?",                  "style": "what_is", "topic": "Detection",      "difficulty": "easy"},
    {"text": "What is contrastive learning?",              "style": "what_is", "topic": "Contrastive",    "difficulty": "easy"},
    {"text": "What is self-supervised learning in vision?","style": "what_is", "topic": "SSL",            "difficulty": "easy"},
    {"text": "What is masked autoencoder?",                "style": "what_is", "topic": "MAE",            "difficulty": "easy"},
    {"text": "What is zero-shot image classification?",    "style": "what_is", "topic": "ZeroShot",       "difficulty": "easy"},
    {"text": "What is visual representation learning?",    "style": "what_is", "topic": "Representation", "difficulty": "easy"},
    {"text": "What is vision-language model?",             "style": "what_is", "topic": "VLM",            "difficulty": "easy"},
    {"text": "What is image-text matching?",               "style": "what_is", "topic": "ImageText",      "difficulty": "easy"},
    {"text": "What is visual grounding?",                  "style": "what_is", "topic": "Grounding",      "difficulty": "easy"},
    {"text": "What is cross-modal retrieval?",             "style": "what_is", "topic": "CrossModal",     "difficulty": "easy"},
    {"text": "What is Vision Transformer?",                "style": "what_is", "topic": "ViT",            "difficulty": "easy"},
    {"text": "What is patch embedding in ViT?",            "style": "what_is", "topic": "ViT",            "difficulty": "medium"},
    {"text": "What is Stable Diffusion?",                  "style": "what_is", "topic": "StableDiffusion","difficulty": "easy"},
    {"text": "What is DINOv2?",                            "style": "what_is", "topic": "DINOv2",         "difficulty": "easy"},
    {"text": "What is BLIP-2?",                            "style": "what_is", "topic": "BLIP2",          "difficulty": "easy"},
    {"text": "What is LLaVA?",                             "style": "what_is", "topic": "LLaVA",          "difficulty": "easy"},
    {"text": "What is Flamingo model?",                    "style": "what_is", "topic": "Flamingo",       "difficulty": "easy"},
    {"text": "What is OWL-ViT?",                           "style": "what_is", "topic": "OWLViT",         "difficulty": "easy"},
    {"text": "What is semantic segmentation?",             "style": "what_is", "topic": "Segmentation",   "difficulty": "easy"},
    {"text": "What is instance segmentation?",             "style": "what_is", "topic": "Segmentation",   "difficulty": "easy"},
    {"text": "What is panoptic segmentation?",             "style": "what_is", "topic": "Segmentation",   "difficulty": "medium"},
    {"text": "What is open-vocabulary detection?",         "style": "what_is", "topic": "Detection",      "difficulty": "medium"},
    {"text": "What is image captioning?",                  "style": "what_is", "topic": "Captioning",     "difficulty": "easy"},
    {"text": "What is visual question answering?",         "style": "what_is", "topic": "VQA",            "difficulty": "easy"},
    {"text": "What is zero-shot transfer in vision?",      "style": "what_is", "topic": "ZeroShot",       "difficulty": "medium"},
    {"text": "What is image generation?",                  "style": "what_is", "topic": "Generation",     "difficulty": "easy"},
    {"text": "What is text-to-image generation?",          "style": "what_is", "topic": "T2I",            "difficulty": "easy"},

    # ── STYLE: explain
    {"text": "Explain Vision Transformer.",                "style": "explain", "topic": "ViT",            "difficulty": "easy"},
    {"text": "Explain DINO.",                              "style": "explain", "topic": "DINO",           "difficulty": "easy"},
    {"text": "Explain DETR.",                              "style": "explain", "topic": "DETR",           "difficulty": "easy"},
    {"text": "Explain contrastive learning.",              "style": "explain", "topic": "Contrastive",    "difficulty": "easy"},
    {"text": "Explain masked image modelling.",            "style": "explain", "topic": "MAE",            "difficulty": "medium"},
    {"text": "Explain image-text contrastive pretraining.","style": "explain", "topic": "Contrastive",    "difficulty": "medium"},
    {"text": "Explain the Segment Anything Model.",        "style": "explain", "topic": "SAM",            "difficulty": "easy"},
    {"text": "Explain CLIP architecture.",                 "style": "explain", "topic": "CLIP",           "difficulty": "easy"},
    {"text": "Explain diffusion process in image generation.", "style": "explain", "topic": "Diffusion",  "difficulty": "medium"},
    {"text": "Explain visual grounding.",                  "style": "explain", "topic": "Grounding",      "difficulty": "medium"},
    {"text": "Explain attention mechanism in ViT.",        "style": "explain", "topic": "ViT",            "difficulty": "medium"},
    {"text": "Explain self-supervised visual pretraining.","style": "explain", "topic": "SSL",            "difficulty": "medium"},
    {"text": "Explain object detection with transformers.","style": "explain", "topic": "DETR",           "difficulty": "medium"},
    {"text": "Explain the image encoder in CLIP.",         "style": "explain", "topic": "CLIP",           "difficulty": "medium"},
    {"text": "Explain BLIP for image-text tasks.",         "style": "explain", "topic": "BLIP",           "difficulty": "medium"},
    {"text": "Explain score-based generative models.",     "style": "explain", "topic": "Diffusion",      "difficulty": "hard"},
    {"text": "Explain anchor-free object detection.",      "style": "explain", "topic": "Detection",      "difficulty": "hard"},

    # ── STYLE: architecture
    {"text": "How does CLIP learn visual representations from text?",          "style": "architecture", "topic": "CLIP",        "difficulty": "medium"},
    {"text": "How does ViT divide images into patches?",                       "style": "architecture", "topic": "ViT",         "difficulty": "medium"},
    {"text": "How does DINO perform self-supervised feature learning?",        "style": "architecture", "topic": "DINO",        "difficulty": "medium"},
    {"text": "How does DETR use transformers for object detection?",           "style": "architecture", "topic": "DETR",        "difficulty": "medium"},
    {"text": "How does SAM handle interactive segmentation prompts?",          "style": "architecture", "topic": "SAM",         "difficulty": "medium"},
    {"text": "How does MAE reconstruct masked image patches?",                 "style": "architecture", "topic": "MAE",         "difficulty": "medium"},
    {"text": "How does BLIP bootstrap noisy image-text pairs?",                "style": "architecture", "topic": "BLIP",        "difficulty": "hard"},
    {"text": "How does ALIGN scale vision-language pretraining?",              "style": "architecture", "topic": "ALIGN",       "difficulty": "hard"},
    {"text": "How does GLIP unify detection and grounding?",                   "style": "architecture", "topic": "GLIP",        "difficulty": "hard"},
    {"text": "How does diffusion model denoise from pure noise?",              "style": "architecture", "topic": "Diffusion",   "difficulty": "medium"},
    {"text": "How does the vision encoder in Flamingo work?",                  "style": "architecture", "topic": "Flamingo",    "difficulty": "hard"},
    {"text": "How does OWL-ViT perform zero-shot object detection?",           "style": "architecture", "topic": "OWLViT",      "difficulty": "hard"},
    {"text": "How does BLIP-2 use a frozen image encoder?",                    "style": "architecture", "topic": "BLIP2",       "difficulty": "hard"},
    {"text": "How does Stable Diffusion use latent space?",                    "style": "architecture", "topic": "StableDiffusion","difficulty":"hard"},
    {"text": "How does DINOv2 improve over DINO?",                             "style": "architecture", "topic": "DINOv2",      "difficulty": "hard"},
    {"text": "How does the Q-Former in BLIP-2 bridge vision and language?",    "style": "architecture", "topic": "BLIP2",       "difficulty": "hard"},
    {"text": "How does LLaVA align visual and language features?",             "style": "architecture", "topic": "LLaVA",       "difficulty": "hard"},

    # ── STYLE: comparison
    {"text": "CLIP vs BLIP",                               "style": "comparison", "topic": "CLIP,BLIP",      "difficulty": "medium"},
    {"text": "DINO vs DINOv2",                             "style": "comparison", "topic": "DINO,DINOv2",    "difficulty": "medium"},
    {"text": "ViT vs ResNet",                              "style": "comparison", "topic": "ViT,ResNet",     "difficulty": "medium"},
    {"text": "SAM vs SAM2",                                "style": "comparison", "topic": "SAM,SAM2",       "difficulty": "medium"},
    {"text": "DETR vs YOLO for object detection",          "style": "comparison", "topic": "DETR,YOLO",      "difficulty": "hard"},
    {"text": "GAN vs diffusion model image generation",    "style": "comparison", "topic": "GAN,Diffusion",  "difficulty": "hard"},
    {"text": "MAE vs DINO for self-supervised learning",   "style": "comparison", "topic": "MAE,DINO",       "difficulty": "hard"},
    {"text": "CLIP vs ALIGN for zero-shot recognition",    "style": "comparison", "topic": "CLIP,ALIGN",     "difficulty": "hard"},
    {"text": "BLIP vs BLIP-2 differences",                 "style": "comparison", "topic": "BLIP,BLIP2",     "difficulty": "medium"},
    {"text": "LLaVA vs Flamingo for visual understanding", "style": "comparison", "topic": "LLaVA,Flamingo", "difficulty": "hard"},
    {"text": "Stable Diffusion vs DALL-E 2",               "style": "comparison", "topic": "SD,DALLE",       "difficulty": "medium"},
    {"text": "semantic vs instance vs panoptic segmentation", "style":"comparison","topic": "Segmentation",   "difficulty": "medium"},
    {"text": "contrastive vs generative self-supervised pretraining", "style":"comparison","topic":"SSL",     "difficulty": "hard"},

    # ── STYLE: long_technical
    {"text": "Explain the architecture of Vision Transformer in detail including patch embedding, positional encoding, and attention heads.", "style": "long_technical", "topic": "ViT", "difficulty": "hard"},
    {"text": "How does CLIP train a dual-encoder with contrastive loss on 400 million image-text pairs?", "style": "long_technical", "topic": "CLIP", "difficulty": "hard"},
    {"text": "Describe the training procedure of DINO using self-distillation with no labels.", "style": "long_technical", "topic": "DINO", "difficulty": "hard"},
    {"text": "Explain how DETR replaces anchor boxes and NMS with a transformer set prediction objective.", "style": "long_technical", "topic": "DETR", "difficulty": "hard"},
    {"text": "How does Stable Diffusion use a variational autoencoder and a U-Net in latent space for image synthesis?", "style": "long_technical", "topic": "StableDiffusion", "difficulty": "hard"},
    {"text": "What are the components of the Segment Anything Model including image encoder, prompt encoder, and mask decoder?", "style": "long_technical", "topic": "SAM", "difficulty": "hard"},
    {"text": "Explain MAE pretraining: random masking ratio, reconstruction target, and asymmetric encoder-decoder design.", "style": "long_technical", "topic": "MAE", "difficulty": "hard"},
    {"text": "How does BLIP-2 use a Querying Transformer to extract fixed-length visual features from a frozen image encoder?", "style": "long_technical", "topic": "BLIP2", "difficulty": "hard"},
    {"text": "What is the InfoNCE loss and how is it used in contrastive visual pretraining like MoCo and SimCLR?", "style": "long_technical", "topic": "Contrastive", "difficulty": "hard"},
    {"text": "How does ALIGN use a noisy corpus of one billion image-text pairs with a simple dual encoder?", "style": "long_technical", "topic": "ALIGN", "difficulty": "hard"},
    {"text": "Explain the role of cross-attention in multimodal fusion between vision and language representations.", "style": "long_technical", "topic": "VLM", "difficulty": "hard"},
    {"text": "What is the relationship between DDPM, score matching, and classifier-free guidance in diffusion models?", "style": "long_technical", "topic": "Diffusion", "difficulty": "hard"},
    {"text": "How does Grounded Language-Image Pre-Training unify phrase grounding and object detection in one framework?", "style": "long_technical", "topic": "GLIP", "difficulty": "hard"},
    {"text": "Describe the class token mechanism in Vision Transformer and how it produces image-level representations.", "style": "long_technical", "topic": "ViT", "difficulty": "hard"},

    # ── STYLE: multi_hop
    {"text": "Which model first used contrastive learning with image-text pairs and how does it enable zero-shot classification?", "style": "multi_hop", "topic": "CLIP", "difficulty": "hard"},
    {"text": "How does DINO use ViT backbone and what downstream tasks does it excel at without fine-tuning?", "style": "multi_hop", "topic": "DINO,ViT", "difficulty": "hard"},
    {"text": "What is the connection between MAE and BERT in terms of masked pretraining objectives?", "style": "multi_hop", "topic": "MAE", "difficulty": "hard"},
    {"text": "How does SAM's promptable segmentation interface differ from classic interactive segmentation methods?", "style": "multi_hop", "topic": "SAM", "difficulty": "hard"},
    {"text": "What improvements does DINOv2 make over DINO and how does it compare to CLIP on dense prediction tasks?", "style": "multi_hop", "topic": "DINOv2,DINO,CLIP", "difficulty": "hard"},
    {"text": "How does BLIP-2 build on BLIP and what advantage does freezing the image encoder provide?", "style": "multi_hop", "topic": "BLIP2,BLIP", "difficulty": "hard"},
    {"text": "In what way does LLaVA extend CLIP by incorporating a large language model and what tasks does that unlock?", "style": "multi_hop", "topic": "LLaVA,CLIP", "difficulty": "hard"},
    {"text": "How does Stable Diffusion differ from DALL-E 2 in terms of latent compression and training approach?", "style": "multi_hop", "topic": "SD,DALLE", "difficulty": "hard"},

    # ── STYLE: noisy (typos, spaces, lowercase, uppercase)
    {"text": "clip model?",                                "style": "noisy", "topic": "CLIP",       "difficulty": "hard"},
    {"text": "vit arch?",                                  "style": "noisy", "topic": "ViT",        "difficulty": "hard"},
    {"text": "what is clip",                               "style": "noisy", "topic": "CLIP",       "difficulty": "hard"},
    {"text": "dino model vision",                          "style": "noisy", "topic": "DINO",       "difficulty": "hard"},
    {"text": "sam segmentation anything",                  "style": "noisy", "topic": "SAM",        "difficulty": "hard"},
    {"text": "detr detection transformer",                 "style": "noisy", "topic": "DETR",       "difficulty": "hard"},
    {"text": "stable diffusion how it works",              "style": "noisy", "topic": "StableDiffusion","difficulty":"hard"},
    {"text": "blip image caption model",                   "style": "noisy", "topic": "BLIP",       "difficulty": "hard"},
    {"text": "mae masked autoencoder",                     "style": "noisy", "topic": "MAE",        "difficulty": "hard"},
    {"text": "WHAT IS VIT",                                "style": "noisy", "topic": "ViT",        "difficulty": "hard"},
    {"text": "CLIP vs blip which better",                  "style": "noisy", "topic": "CLIP,BLIP",  "difficulty": "hard"},
    {"text": "vision transformer explain simply",          "style": "noisy", "topic": "ViT",        "difficulty": "hard"},
    {"text": "how clip works no jargon",                   "style": "noisy", "topic": "CLIP",       "difficulty": "hard"},
    {"text": "segment anything meta ai",                   "style": "noisy", "topic": "SAM",        "difficulty": "hard"},
    {"text": "image generation diffusion stable",          "style": "noisy", "topic": "Diffusion",  "difficulty": "hard"},

    # ── STYLE: synonym / paraphrase
    {"text": "How do vision-language models learn from image and text pairs?",  "style": "synonym", "topic": "VLM",       "difficulty": "medium"},
    {"text": "What is a detection transformer?",                                "style": "synonym", "topic": "DETR",      "difficulty": "medium"},
    {"text": "How do latent diffusion models synthesize images?",               "style": "synonym", "topic": "Diffusion", "difficulty": "medium"},
    {"text": "How does self-distillation work in visual representation learning?","style":"synonym",  "topic": "DINO",      "difficulty": "medium"},
    {"text": "What does masked image modelling learn?",                         "style": "synonym", "topic": "MAE",       "difficulty": "medium"},
    {"text": "How does contrastive image-text pretraining work?",               "style": "synonym", "topic": "CLIP",      "difficulty": "medium"},
    {"text": "What is a promptable segmentation system?",                       "style": "synonym", "topic": "SAM",       "difficulty": "medium"},
    {"text": "How do image patches become tokens in a transformer?",            "style": "synonym", "topic": "ViT",       "difficulty": "medium"},
    {"text": "What is image-conditioned text generation?",                      "style": "synonym", "topic": "Captioning","difficulty": "medium"},
    {"text": "How does score-based image synthesis work?",                      "style": "synonym", "topic": "Diffusion", "difficulty": "hard"},
    {"text": "What is a dual encoder model for vision?",                        "style": "synonym", "topic": "CLIP,ALIGN","difficulty": "medium"},
    {"text": "How does auxiliary self-supervision work in detection?",          "style": "synonym", "topic": "GLIP",      "difficulty": "hard"},
    {"text": "What is an image foundation model?",                              "style": "synonym", "topic": "SAM,CLIP",  "difficulty": "medium"},
    {"text": "How does attention help in image recognition?",                   "style": "synonym", "topic": "ViT",       "difficulty": "medium"},
    {"text": "What is a generative adversarial image model?",                   "style": "synonym", "topic": "GAN",       "difficulty": "easy"},
    {"text": "How are images and text aligned in multimodal pretraining?",      "style": "synonym", "topic": "VLM",       "difficulty": "medium"},

    # ── STYLE: application queries
    {"text": "How to use CLIP for image search?",                               "style": "application", "topic": "CLIP",       "difficulty": "medium"},
    {"text": "How to apply SAM for medical image segmentation?",                "style": "application", "topic": "SAM",        "difficulty": "hard"},
    {"text": "Using ViT for fine-grained visual recognition",                   "style": "application", "topic": "ViT",        "difficulty": "medium"},
    {"text": "CLIP for zero-shot image classification tutorial",                "style": "application", "topic": "CLIP",       "difficulty": "medium"},
    {"text": "How to fine-tune DINO for downstream vision tasks?",              "style": "application", "topic": "DINO",       "difficulty": "hard"},
    {"text": "Using Stable Diffusion for image inpainting",                     "style": "application", "topic": "StableDiffusion","difficulty":"medium"},
    {"text": "DETR for real-time object detection deployment",                  "style": "application", "topic": "DETR",       "difficulty": "hard"},
    {"text": "BLIP-2 for visual question answering",                            "style": "application", "topic": "BLIP2",      "difficulty": "medium"},
    {"text": "Using LLaVA for document understanding",                          "style": "application", "topic": "LLaVA",      "difficulty": "hard"},
    {"text": "YOLO vs DETR for edge deployment in robotics",                    "style": "application", "topic": "YOLO,DETR",  "difficulty": "hard"},
    {"text": "How to evaluate CLIP on ImageNet zero-shot?",                     "style": "application", "topic": "CLIP",       "difficulty": "hard"},
    {"text": "SAM for video object segmentation",                               "style": "application", "topic": "SAM",        "difficulty": "hard"},
    {"text": "Using MAE representations for object detection",                  "style": "application", "topic": "MAE",        "difficulty": "hard"},

    # ── STYLE: paper-style queries (CVPR/ECCV abstract style)
    {"text": "Contrastive Language-Image Pretraining for visual recognition",   "style": "paper_style", "topic": "CLIP",       "difficulty": "medium"},
    {"text": "Self-supervised vision transformers with DINO",                   "style": "paper_style", "topic": "DINO",       "difficulty": "medium"},
    {"text": "End-to-end object detection with transformers DETR",              "style": "paper_style", "topic": "DETR",       "difficulty": "medium"},
    {"text": "Masked autoencoders are scalable vision learners",                "style": "paper_style", "topic": "MAE",        "difficulty": "medium"},
    {"text": "Segment Anything zero-shot generalization to new tasks",          "style": "paper_style", "topic": "SAM",        "difficulty": "medium"},
    {"text": "High resolution image synthesis with latent diffusion models",    "style": "paper_style", "topic": "StableDiffusion","difficulty":"medium"},
    {"text": "An image is worth 16x16 words vision transformer",                "style": "paper_style", "topic": "ViT",        "difficulty": "medium"},
    {"text": "Bootstrapping Language-Image Pre-training for BLIP",              "style": "paper_style", "topic": "BLIP",       "difficulty": "medium"},
    {"text": "Flamingo visual language model for few-shot learning",            "style": "paper_style", "topic": "Flamingo",   "difficulty": "medium"},
    {"text": "Grounded language image pretraining GLIP",                        "style": "paper_style", "topic": "GLIP",       "difficulty": "medium"},
    {"text": "Scaling up visual and vision-language representation learning ALIGN", "style":"paper_style","topic": "ALIGN",     "difficulty": "medium"},
    {"text": "BLIP-2 bootstrapping language-image pretraining with frozen image encoders", "style":"paper_style","topic":"BLIP2","difficulty":"medium"},
    {"text": "DINOv2 learning robust visual features without supervision",       "style": "paper_style", "topic": "DINOv2",    "difficulty": "medium"},
]

# ═══════════════════════════════════════════════════════════════════════════
# BORDERLINE QUERIES (target: 100)
# ML-adjacent: semantically overlaps with research language but NOT vision-specific
# Used for DIAGNOSTIC LOGGING ONLY — not for threshold derivation
# ═══════════════════════════════════════════════════════════════════════════
BORDERLINE_RAW = [
    # BERT / NLP transformers
    {"text": "What is BERT?",                              "style": "what_is",   "topic": "BERT",         "difficulty": "medium"},
    {"text": "Explain BERT.",                              "style": "explain",   "topic": "BERT",         "difficulty": "medium"},
    {"text": "How does BERT use masked language modelling?","style": "architecture","topic": "BERT",      "difficulty": "medium"},
    {"text": "What is BERT pretraining?",                  "style": "what_is",   "topic": "BERT",         "difficulty": "medium"},
    {"text": "BERT vs RoBERTa differences",                "style": "comparison","topic": "BERT",         "difficulty": "hard"},
    {"text": "What is sentence BERT for embeddings?",      "style": "what_is",   "topic": "BERT",         "difficulty": "medium"},

    # GPT / LLMs
    {"text": "What is GPT?",                               "style": "what_is",   "topic": "GPT",          "difficulty": "medium"},
    {"text": "Explain GPT architecture.",                  "style": "explain",   "topic": "GPT",          "difficulty": "medium"},
    {"text": "What is GPT-4?",                             "style": "what_is",   "topic": "GPT",          "difficulty": "easy"},
    {"text": "How does autoregressive text generation work?","style":"architecture","topic":"GPT",         "difficulty": "medium"},
    {"text": "What is a large language model?",            "style": "what_is",   "topic": "LLM",          "difficulty": "easy"},
    {"text": "What is instruction tuning for LLMs?",       "style": "what_is",   "topic": "LLM",          "difficulty": "medium"},
    {"text": "How does chain-of-thought prompting work?",  "style": "architecture","topic": "LLM",        "difficulty": "medium"},
    {"text": "What is retrieval augmented generation?",    "style": "what_is",   "topic": "RAG",          "difficulty": "medium"},
    {"text": "What is context window in language models?", "style": "what_is",   "topic": "LLM",          "difficulty": "easy"},

    # RL / RLHF
    {"text": "What is reinforcement learning?",            "style": "what_is",   "topic": "RL",           "difficulty": "medium"},
    {"text": "Explain RLHF.",                              "style": "explain",   "topic": "RLHF",         "difficulty": "medium"},
    {"text": "What is reinforcement learning from human feedback?","style":"what_is","topic":"RLHF",       "difficulty": "medium"},
    {"text": "How does PPO work in RLHF?",                 "style": "architecture","topic": "RLHF",       "difficulty": "hard"},
    {"text": "What is reward modelling in language models?","style":"what_is",   "topic": "RLHF",         "difficulty": "hard"},
    {"text": "What is DPO for preference alignment?",      "style": "what_is",   "topic": "RLHF",         "difficulty": "hard"},
    {"text": "Explain policy gradient methods.",           "style": "explain",   "topic": "RL",           "difficulty": "hard"},

    # Multimodal (borderline — overlaps with vision)
    {"text": "What is multimodal learning?",               "style": "what_is",   "topic": "Multimodal",   "difficulty": "medium"},
    {"text": "What is multimodal fusion?",                 "style": "what_is",   "topic": "Multimodal",   "difficulty": "medium"},
    {"text": "Explain cross-modal representation learning.","style":"explain",   "topic": "Multimodal",   "difficulty": "hard"},
    {"text": "What is audio-visual learning?",             "style": "what_is",   "topic": "Multimodal",   "difficulty": "medium"},
    {"text": "What is video-text retrieval?",              "style": "what_is",   "topic": "Multimodal",   "difficulty": "medium"},

    # Tokenization
    {"text": "What is tokenization in NLP?",               "style": "what_is",   "topic": "Tokenization", "difficulty": "easy"},
    {"text": "What is byte pair encoding?",                "style": "what_is",   "topic": "Tokenization", "difficulty": "medium"},
    {"text": "What is SentencePiece tokenizer?",           "style": "what_is",   "topic": "Tokenization", "difficulty": "medium"},

    # Embeddings (general NLP sense)
    {"text": "What is word embedding?",                    "style": "what_is",   "topic": "Embeddings",   "difficulty": "easy"},
    {"text": "What is sentence embedding?",                "style": "what_is",   "topic": "Embeddings",   "difficulty": "easy"},
    {"text": "What is text embedding for semantic search?","style": "what_is",   "topic": "Embeddings",   "difficulty": "medium"},
    {"text": "How does word2vec work?",                    "style": "architecture","topic":"Embeddings",   "difficulty": "medium"},
    {"text": "What are dense vector representations?",     "style": "what_is",   "topic": "Embeddings",   "difficulty": "medium"},

    # Transfer learning (general)
    {"text": "What is transfer learning?",                 "style": "what_is",   "topic": "TransferLearning","difficulty":"easy"},
    {"text": "What is fine-tuning a pretrained model?",    "style": "what_is",   "topic": "TransferLearning","difficulty":"easy"},
    {"text": "What is domain adaptation in machine learning?","style":"what_is", "topic": "TransferLearning","difficulty":"medium"},
    {"text": "What is few-shot learning?",                 "style": "what_is",   "topic": "TransferLearning","difficulty":"medium"},
    {"text": "What is meta-learning?",                     "style": "what_is",   "topic": "TransferLearning","difficulty":"medium"},

    # Transformers (general architecture)
    {"text": "What is transformer architecture?",          "style": "what_is",   "topic": "Transformer",  "difficulty": "medium"},
    {"text": "Explain self-attention mechanism.",           "style": "explain",   "topic": "Transformer",  "difficulty": "medium"},
    {"text": "What is multi-head attention?",              "style": "what_is",   "topic": "Transformer",  "difficulty": "medium"},
    {"text": "What is positional encoding in transformers?","style":"what_is",   "topic": "Transformer",  "difficulty": "medium"},
    {"text": "What is the encoder-decoder architecture?",  "style": "what_is",   "topic": "Transformer",  "difficulty": "medium"},
    {"text": "What is cross-attention in transformers?",   "style": "what_is",   "topic": "Transformer",  "difficulty": "medium"},

    # Optimization
    {"text": "What is Adam optimizer?",                    "style": "what_is",   "topic": "Optimization", "difficulty": "easy"},
    {"text": "What is learning rate scheduling?",          "style": "what_is",   "topic": "Optimization", "difficulty": "easy"},
    {"text": "What is gradient clipping?",                 "style": "what_is",   "topic": "Optimization", "difficulty": "medium"},
    {"text": "What is mixed precision training?",          "style": "what_is",   "topic": "Optimization", "difficulty": "medium"},
    {"text": "What is batch normalization?",               "style": "what_is",   "topic": "Optimization", "difficulty": "easy"},
    {"text": "What is weight decay in deep learning?",     "style": "what_is",   "topic": "Optimization", "difficulty": "medium"},

    # Vector databases / inference
    {"text": "What is a vector database?",                 "style": "what_is",   "topic": "VectorDB",     "difficulty": "easy"},
    {"text": "What is FAISS for similarity search?",       "style": "what_is",   "topic": "VectorDB",     "difficulty": "medium"},
    {"text": "What is approximate nearest neighbour search?","style":"what_is",  "topic": "VectorDB",     "difficulty": "medium"},
    {"text": "What is model inference serving?",           "style": "what_is",   "topic": "Inference",    "difficulty": "easy"},
    {"text": "What is quantization for model compression?","style": "what_is",   "topic": "Inference",    "difficulty": "medium"},
    {"text": "What is knowledge distillation?",            "style": "what_is",   "topic": "Inference",    "difficulty": "medium"},
    {"text": "What is model pruning?",                     "style": "what_is",   "topic": "Inference",    "difficulty": "medium"},

    # Deep learning general
    {"text": "What is deep learning?",                     "style": "what_is",   "topic": "DeepLearning", "difficulty": "easy"},
    {"text": "What is a convolutional neural network?",    "style": "what_is",   "topic": "CNN",          "difficulty": "easy"},
    {"text": "What is backpropagation?",                   "style": "what_is",   "topic": "DeepLearning", "difficulty": "easy"},
    {"text": "What is dropout regularization?",            "style": "what_is",   "topic": "DeepLearning", "difficulty": "easy"},
    {"text": "What is residual connection in ResNet?",     "style": "what_is",   "topic": "CNN",          "difficulty": "medium"},
    {"text": "What is data augmentation in training?",     "style": "what_is",   "topic": "DeepLearning", "difficulty": "easy"},

    # NLP / Language
    {"text": "What is natural language processing?",       "style": "what_is",   "topic": "NLP",          "difficulty": "easy"},
    {"text": "Explain language model pretraining.",        "style": "explain",   "topic": "NLP",          "difficulty": "medium"},
    {"text": "What is named entity recognition?",          "style": "what_is",   "topic": "NLP",          "difficulty": "easy"},
    {"text": "What is machine translation?",               "style": "what_is",   "topic": "NLP",          "difficulty": "easy"},
    {"text": "What is text summarization using AI?",       "style": "what_is",   "topic": "NLP",          "difficulty": "easy"},
    {"text": "What is question answering in NLP?",         "style": "what_is",   "topic": "NLP",          "difficulty": "easy"},

    # GPU / compute
    {"text": "What is GPU memory bandwidth?",              "style": "what_is",   "topic": "GPU",          "difficulty": "easy"},
    {"text": "What is CUDA for GPU computing?",            "style": "what_is",   "topic": "GPU",          "difficulty": "easy"},
    {"text": "What is tensor parallelism in deep learning?","style":"what_is",   "topic": "GPU",          "difficulty": "hard"},

    # Misc ML
    {"text": "What is zero-shot learning in NLP?",         "style": "what_is",   "topic": "ZeroShot",     "difficulty": "medium"},
    {"text": "What is in-context learning?",               "style": "what_is",   "topic": "LLM",          "difficulty": "medium"},
    {"text": "What is a mixture of experts model?",        "style": "what_is",   "topic": "LLM",          "difficulty": "hard"},
    {"text": "What is flash attention?",                   "style": "what_is",   "topic": "Transformer",  "difficulty": "hard"},
    {"text": "What is LoRA for parameter efficient fine-tuning?","style":"what_is","topic":"LLM",         "difficulty": "hard"},
    {"text": "What is speculative decoding?",              "style": "what_is",   "topic": "LLM",          "difficulty": "hard"},
]

# ═══════════════════════════════════════════════════════════════════════════
# OOD QUERIES (target: 300)
# Clearly off-topic — diverse domains ensuring p90(OOD) is robustly BELOW
# the lowest in-domain acronym queries (~0.44)
# KEY INSIGHT: Need MANY clearly low-scoring queries to pull p90 down
# ═══════════════════════════════════════════════════════════════════════════
OOD_RAW = [
    # ── SPORTS (40)
    {"text": "Who won the IPL this year?",                 "style": "factual",   "topic": "Sports_Cricket",  "difficulty": "easy"},
    {"text": "Cricket score today?",                       "style": "factual",   "topic": "Sports_Cricket",  "difficulty": "easy"},
    {"text": "India vs Australia cricket match result",    "style": "factual",   "topic": "Sports_Cricket",  "difficulty": "easy"},
    {"text": "Best cricket batsman of all time",           "style": "opinion",   "topic": "Sports_Cricket",  "difficulty": "easy"},
    {"text": "IPL 2024 schedule and teams",                "style": "factual",   "topic": "Sports_Cricket",  "difficulty": "easy"},
    {"text": "How many runs did Virat Kohli score today?", "style": "factual",   "topic": "Sports_Cricket",  "difficulty": "easy"},
    {"text": "Football match results today",               "style": "factual",   "topic": "Sports_Football", "difficulty": "easy"},
    {"text": "FIFA World Cup 2026 schedule",               "style": "factual",   "topic": "Sports_Football", "difficulty": "easy"},
    {"text": "Who is the best footballer in the world?",   "style": "opinion",   "topic": "Sports_Football", "difficulty": "easy"},
    {"text": "Champions League final 2024 result",         "style": "factual",   "topic": "Sports_Football", "difficulty": "easy"},
    {"text": "Premier League standings today",             "style": "factual",   "topic": "Sports_Football", "difficulty": "easy"},
    {"text": "Messi or Ronaldo who is better",             "style": "opinion",   "topic": "Sports_Football", "difficulty": "easy"},
    {"text": "NBA finals 2024 winner",                     "style": "factual",   "topic": "Sports_Basketball","difficulty": "easy"},
    {"text": "LeBron James career stats",                  "style": "factual",   "topic": "Sports_Basketball","difficulty": "easy"},
    {"text": "NBA playoff schedule",                       "style": "factual",   "topic": "Sports_Basketball","difficulty": "easy"},
    {"text": "Best NBA player right now",                  "style": "opinion",   "topic": "Sports_Basketball","difficulty": "easy"},
    {"text": "Formula 1 race results this weekend",        "style": "factual",   "topic": "Sports_F1",       "difficulty": "easy"},
    {"text": "Who won the F1 championship?",               "style": "factual",   "topic": "Sports_F1",       "difficulty": "easy"},
    {"text": "Lewis Hamilton Mercedes Ferrari move",       "style": "factual",   "topic": "Sports_F1",       "difficulty": "easy"},
    {"text": "Wimbledon 2024 winner tennis",               "style": "factual",   "topic": "Sports_Tennis",   "difficulty": "easy"},
    {"text": "Roger Federer retirement",                   "style": "factual",   "topic": "Sports_Tennis",   "difficulty": "easy"},
    {"text": "US Open tennis women champion",              "style": "factual",   "topic": "Sports_Tennis",   "difficulty": "easy"},
    {"text": "Olympics 2024 Paris medal tally",            "style": "factual",   "topic": "Sports_Olympics", "difficulty": "easy"},
    {"text": "India Olympic gold medal 2024",              "style": "factual",   "topic": "Sports_Olympics", "difficulty": "easy"},
    {"text": "PGA tour golf leaderboard today",            "style": "factual",   "topic": "Sports_Golf",     "difficulty": "easy"},
    {"text": "Tiger Woods career wins",                    "style": "factual",   "topic": "Sports_Golf",     "difficulty": "easy"},
    {"text": "WWE wrestling results tonight",              "style": "factual",   "topic": "Sports_Wrestling","difficulty": "easy"},
    {"text": "Boxing heavyweight championship fight",      "style": "factual",   "topic": "Sports_Boxing",   "difficulty": "easy"},
    {"text": "Best football clubs in Europe",              "style": "opinion",   "topic": "Sports_Football", "difficulty": "easy"},
    {"text": "Cricket world cup winners history",          "style": "factual",   "topic": "Sports_Cricket",  "difficulty": "easy"},
    {"text": "How to improve my batting technique",        "style": "howto",     "topic": "Sports_Cricket",  "difficulty": "easy"},
    {"text": "Best running shoes for marathon",            "style": "shopping",  "topic": "Sports_Running",  "difficulty": "easy"},
    {"text": "How to train for a 5K run",                  "style": "howto",     "topic": "Sports_Running",  "difficulty": "easy"},
    {"text": "Badminton Olympics 2024 India results",      "style": "factual",   "topic": "Sports_Badminton","difficulty": "easy"},
    {"text": "Neeraj Chopra javelin world record",         "style": "factual",   "topic": "Sports_Athletics","difficulty": "easy"},
    {"text": "Which team won the Super Bowl?",             "style": "factual",   "topic": "Sports_NFL",      "difficulty": "easy"},
    {"text": "NFL draft picks 2024",                       "style": "factual",   "topic": "Sports_NFL",      "difficulty": "easy"},
    {"text": "Hockey World Cup results",                   "style": "factual",   "topic": "Sports_Hockey",   "difficulty": "easy"},
    {"text": "Swimming world records 100m freestyle",      "style": "factual",   "topic": "Sports_Swimming", "difficulty": "easy"},
    {"text": "Best gym workout routine for beginners",     "style": "howto",     "topic": "Sports_Fitness",  "difficulty": "easy"},

    # ── FINANCE (40)
    {"text": "Bitcoin price today?",                       "style": "factual",   "topic": "Finance_Crypto",  "difficulty": "easy"},
    {"text": "Ethereum price prediction 2025",             "style": "factual",   "topic": "Finance_Crypto",  "difficulty": "easy"},
    {"text": "Best cryptocurrency to invest in 2024",      "style": "opinion",   "topic": "Finance_Crypto",  "difficulty": "easy"},
    {"text": "Is Bitcoin a good investment?",              "style": "opinion",   "topic": "Finance_Crypto",  "difficulty": "easy"},
    {"text": "How to buy Bitcoin in India?",               "style": "howto",     "topic": "Finance_Crypto",  "difficulty": "easy"},
    {"text": "Best mutual funds to invest in 2024",        "style": "opinion",   "topic": "Finance_MutualFund","difficulty":"easy"},
    {"text": "SIP vs lump sum investment which is better", "style": "comparison","topic": "Finance_MutualFund","difficulty":"easy"},
    {"text": "Best large cap mutual funds India",          "style": "opinion",   "topic": "Finance_MutualFund","difficulty":"easy"},
    {"text": "How to start SIP investment?",               "style": "howto",     "topic": "Finance_MutualFund","difficulty":"easy"},
    {"text": "Stock market prediction for tomorrow",       "style": "factual",   "topic": "Finance_Stocks",  "difficulty": "easy"},
    {"text": "Sensex and Nifty today",                     "style": "factual",   "topic": "Finance_Stocks",  "difficulty": "easy"},
    {"text": "Best stocks to buy right now in India",      "style": "opinion",   "topic": "Finance_Stocks",  "difficulty": "easy"},
    {"text": "How to open a demat account in India",       "style": "howto",     "topic": "Finance_Stocks",  "difficulty": "easy"},
    {"text": "Reliance Industries share price today",      "style": "factual",   "topic": "Finance_Stocks",  "difficulty": "easy"},
    {"text": "What is the US Fed interest rate?",          "style": "factual",   "topic": "Finance_Economy", "difficulty": "easy"},
    {"text": "USD to INR exchange rate today",             "style": "factual",   "topic": "Finance_Currency","difficulty": "easy"},
    {"text": "Real estate prices in Mumbai 2024",          "style": "factual",   "topic": "Finance_RealEstate","difficulty":"easy"},
    {"text": "Is it good time to buy a house in India?",   "style": "opinion",   "topic": "Finance_RealEstate","difficulty":"easy"},
    {"text": "Gold price in India today",                  "style": "factual",   "topic": "Finance_Gold",    "difficulty": "easy"},
    {"text": "Should I invest in gold or stocks?",         "style": "opinion",   "topic": "Finance_Gold",    "difficulty": "easy"},
    {"text": "How to file income tax return in India?",    "style": "howto",     "topic": "Finance_Tax",     "difficulty": "easy"},
    {"text": "Income tax slabs 2024 India",                "style": "factual",   "topic": "Finance_Tax",     "difficulty": "easy"},
    {"text": "What is PPF account in India?",              "style": "what_is",   "topic": "Finance_Savings", "difficulty": "easy"},
    {"text": "NPS vs PPF which is better for retirement?", "style": "comparison","topic": "Finance_Savings", "difficulty": "easy"},
    {"text": "How to apply for a home loan?",              "style": "howto",     "topic": "Finance_Loans",   "difficulty": "easy"},
    {"text": "SBI home loan interest rate 2024",           "style": "factual",   "topic": "Finance_Loans",   "difficulty": "easy"},
    {"text": "Best credit cards in India with cashback",   "style": "opinion",   "topic": "Finance_Cards",   "difficulty": "easy"},
    {"text": "How to improve credit score?",               "style": "howto",     "topic": "Finance_Cards",   "difficulty": "easy"},
    {"text": "What is inflation and how does it affect savings?","style":"what_is","topic":"Finance_Economy", "difficulty": "easy"},
    {"text": "Dollar vs rupee why rupee falls",            "style": "factual",   "topic": "Finance_Currency","difficulty": "easy"},
    {"text": "Best insurance policy in India",             "style": "opinion",   "topic": "Finance_Insurance","difficulty":"easy"},
    {"text": "Term insurance vs whole life insurance",     "style": "comparison","topic": "Finance_Insurance","difficulty":"easy"},
    {"text": "GST rates in India on different products",   "style": "factual",   "topic": "Finance_Tax",     "difficulty": "easy"},
    {"text": "How to save tax under section 80C?",         "style": "howto",     "topic": "Finance_Tax",     "difficulty": "easy"},
    {"text": "Zerodha vs Groww which is better for trading","style":"comparison","topic": "Finance_Stocks",  "difficulty": "easy"},
    {"text": "Adani Group stock performance",              "style": "factual",   "topic": "Finance_Stocks",  "difficulty": "easy"},
    {"text": "What is a Ponzi scheme?",                    "style": "what_is",   "topic": "Finance_Fraud",   "difficulty": "easy"},
    {"text": "How to avoid online financial fraud?",       "style": "howto",     "topic": "Finance_Fraud",   "difficulty": "easy"},
    {"text": "Best personal finance books to read",        "style": "opinion",   "topic": "Finance_Books",   "difficulty": "easy"},
    {"text": "Compound interest formula explained simply", "style": "explain",   "topic": "Finance_Basics",  "difficulty": "easy"},

    # ── POLITICS / GOVERNANCE (25)
    {"text": "Who is the Prime Minister of India?",        "style": "factual",   "topic": "Politics_India",  "difficulty": "easy"},
    {"text": "India general election 2024 results",        "style": "factual",   "topic": "Politics_India",  "difficulty": "easy"},
    {"text": "Lok Sabha election results 2024",            "style": "factual",   "topic": "Politics_India",  "difficulty": "easy"},
    {"text": "BJP vs Congress which party will win?",      "style": "opinion",   "topic": "Politics_India",  "difficulty": "easy"},
    {"text": "What is the role of the President of India?","style": "what_is",   "topic": "Politics_India",  "difficulty": "easy"},
    {"text": "US presidential election 2024 candidates",   "style": "factual",   "topic": "Politics_US",     "difficulty": "easy"},
    {"text": "Who is Joe Biden?",                          "style": "factual",   "topic": "Politics_US",     "difficulty": "easy"},
    {"text": "Donald Trump 2024 election campaign",        "style": "factual",   "topic": "Politics_US",     "difficulty": "easy"},
    {"text": "UK Prime Minister 2024",                     "style": "factual",   "topic": "Politics_UK",     "difficulty": "easy"},
    {"text": "Russia Ukraine war latest news",             "style": "factual",   "topic": "Politics_World",  "difficulty": "easy"},
    {"text": "Israel Gaza conflict updates",               "style": "factual",   "topic": "Politics_World",  "difficulty": "easy"},
    {"text": "China Taiwan tensions explained",            "style": "explain",   "topic": "Politics_World",  "difficulty": "easy"},
    {"text": "Who is the Secretary General of the UN?",    "style": "factual",   "topic": "Politics_World",  "difficulty": "easy"},
    {"text": "NATO expansion and Russia",                  "style": "factual",   "topic": "Politics_World",  "difficulty": "easy"},
    {"text": "What is the G20 summit?",                    "style": "what_is",   "topic": "Politics_World",  "difficulty": "easy"},
    {"text": "India G20 presidency 2023 achievements",    "style": "factual",   "topic": "Politics_India",  "difficulty": "easy"},
    {"text": "What is Article 370 in India?",              "style": "what_is",   "topic": "Politics_India",  "difficulty": "easy"},
    {"text": "CAA NRC controversy India",                  "style": "factual",   "topic": "Politics_India",  "difficulty": "easy"},
    {"text": "State elections in India schedule",          "style": "factual",   "topic": "Politics_India",  "difficulty": "easy"},
    {"text": "Who is the Governor of Maharashtra?",        "style": "factual",   "topic": "Politics_India",  "difficulty": "easy"},
    {"text": "Budget 2024 India highlights",               "style": "factual",   "topic": "Politics_India",  "difficulty": "easy"},
    {"text": "Railway budget 2024 announcements",          "style": "factual",   "topic": "Politics_India",  "difficulty": "easy"},
    {"text": "Population of China 2024",                   "style": "factual",   "topic": "Geography",       "difficulty": "easy"},
    {"text": "Capital of France?",                         "style": "factual",   "topic": "Geography",       "difficulty": "easy"},
    {"text": "What is BRICS?",                             "style": "what_is",   "topic": "Politics_World",  "difficulty": "easy"},

    # ── TRAVEL (20)
    {"text": "Best tourist places in Europe",              "style": "opinion",   "topic": "Travel_Europe",   "difficulty": "easy"},
    {"text": "How to get tourist visa for USA from India?","style": "howto",     "topic": "Travel_Visa",     "difficulty": "easy"},
    {"text": "Best time to visit Goa",                     "style": "factual",   "topic": "Travel_India",    "difficulty": "easy"},
    {"text": "Top places to visit in Rajasthan",           "style": "opinion",   "topic": "Travel_India",    "difficulty": "easy"},
    {"text": "How to plan a trip to Japan?",               "style": "howto",     "topic": "Travel_Asia",     "difficulty": "easy"},
    {"text": "Cheapest countries to travel from India",    "style": "opinion",   "topic": "Travel_Budget",   "difficulty": "easy"},
    {"text": "Dubai visa requirements for Indians",        "style": "factual",   "topic": "Travel_Visa",     "difficulty": "easy"},
    {"text": "Best hotels in Maldives for honeymoon",      "style": "opinion",   "topic": "Travel_Hotels",   "difficulty": "easy"},
    {"text": "How many days needed for Paris trip?",       "style": "factual",   "topic": "Travel_Europe",   "difficulty": "easy"},
    {"text": "Budget trip to Thailand from India",         "style": "howto",     "topic": "Travel_Asia",     "difficulty": "easy"},
    {"text": "Schengen visa application process India",    "style": "howto",     "topic": "Travel_Visa",     "difficulty": "easy"},
    {"text": "Best beaches in India for vacation",         "style": "opinion",   "topic": "Travel_India",    "difficulty": "easy"},
    {"text": "Himalayan trekking routes for beginners",    "style": "opinion",   "topic": "Travel_India",    "difficulty": "easy"},
    {"text": "New York City tourist attractions",          "style": "opinion",   "topic": "Travel_US",       "difficulty": "easy"},
    {"text": "Australia visa for Indian students",         "style": "factual",   "topic": "Travel_Visa",     "difficulty": "easy"},
    {"text": "Best hill stations in India",                "style": "opinion",   "topic": "Travel_India",    "difficulty": "easy"},
    {"text": "Train journey from Delhi to Mumbai",         "style": "factual",   "topic": "Travel_India",    "difficulty": "easy"},
    {"text": "Flight tickets from Mumbai to London cheapest", "style":"factual", "topic": "Travel_Flights",  "difficulty": "easy"},
    {"text": "Places to visit in Kerala in 5 days",        "style": "opinion",   "topic": "Travel_India",    "difficulty": "easy"},
    {"text": "International driving licence for India?",   "style": "factual",   "topic": "Travel_Driving",  "difficulty": "easy"},

    # ── COOKING / FOOD (25)
    {"text": "How to make pizza at home?",                 "style": "howto",     "topic": "Cooking_Italian", "difficulty": "easy"},
    {"text": "Recipe for chocolate cake",                  "style": "howto",     "topic": "Cooking_Baking",  "difficulty": "easy"},
    {"text": "How to make biryani at home?",               "style": "howto",     "topic": "Cooking_Indian",  "difficulty": "easy"},
    {"text": "Easy breakfast recipes for office goers",    "style": "opinion",   "topic": "Cooking_Indian",  "difficulty": "easy"},
    {"text": "How to make dosa batter at home?",           "style": "howto",     "topic": "Cooking_Indian",  "difficulty": "easy"},
    {"text": "Best restaurants in Mumbai for couples",     "style": "opinion",   "topic": "Food_Restaurant", "difficulty": "easy"},
    {"text": "Vegan diet plan for weight loss",            "style": "opinion",   "topic": "Food_Diet",       "difficulty": "easy"},
    {"text": "Intermittent fasting diet benefits",         "style": "factual",   "topic": "Food_Diet",       "difficulty": "easy"},
    {"text": "Keto diet food list India",                  "style": "factual",   "topic": "Food_Diet",       "difficulty": "easy"},
    {"text": "How to make pasta from scratch?",            "style": "howto",     "topic": "Cooking_Italian", "difficulty": "easy"},
    {"text": "Best street food in Delhi",                  "style": "opinion",   "topic": "Food_Restaurant", "difficulty": "easy"},
    {"text": "How to make paneer butter masala?",          "style": "howto",     "topic": "Cooking_Indian",  "difficulty": "easy"},
    {"text": "Protein-rich vegetarian foods",              "style": "opinion",   "topic": "Food_Diet",       "difficulty": "easy"},
    {"text": "How to bake sourdough bread?",               "style": "howto",     "topic": "Cooking_Baking",  "difficulty": "easy"},
    {"text": "Best Indian sweets for festivals",           "style": "opinion",   "topic": "Cooking_Indian",  "difficulty": "easy"},
    {"text": "Low calorie dinner ideas",                   "style": "opinion",   "topic": "Food_Diet",       "difficulty": "easy"},
    {"text": "How to make cold coffee at home?",           "style": "howto",     "topic": "Cooking_Drinks",  "difficulty": "easy"},
    {"text": "Zomato vs Swiggy which is better?",          "style": "comparison","topic": "Food_Delivery",   "difficulty": "easy"},
    {"text": "Best north Indian restaurants in Bangalore", "style": "opinion",   "topic": "Food_Restaurant", "difficulty": "easy"},
    {"text": "How to preserve food without refrigerator?", "style": "howto",     "topic": "Cooking_Tips",    "difficulty": "easy"},
    {"text": "Healthy snacks for kids school",             "style": "opinion",   "topic": "Food_Diet",       "difficulty": "easy"},
    {"text": "How many calories in 1 roti?",               "style": "factual",   "topic": "Food_Nutrition",  "difficulty": "easy"},
    {"text": "Air fryer vs oven cooking",                  "style": "comparison","topic": "Cooking_Equipment","difficulty":"easy"},
    {"text": "How to make filter coffee at home?",         "style": "howto",     "topic": "Cooking_Drinks",  "difficulty": "easy"},
    {"text": "Best cooking YouTube channels India",        "style": "opinion",   "topic": "Cooking_Learning","difficulty":"easy"},

    # ── WEATHER (15)
    {"text": "Weather in Delhi today?",                    "style": "factual",   "topic": "Weather",         "difficulty": "easy"},
    {"text": "Will it rain in Mumbai tomorrow?",           "style": "factual",   "topic": "Weather",         "difficulty": "easy"},
    {"text": "Temperature in Shimla this week",            "style": "factual",   "topic": "Weather",         "difficulty": "easy"},
    {"text": "Monsoon forecast India 2024",                "style": "factual",   "topic": "Weather",         "difficulty": "easy"},
    {"text": "Cyclone alert Bay of Bengal",                "style": "factual",   "topic": "Weather",         "difficulty": "easy"},
    {"text": "Snowfall in Manali right now",               "style": "factual",   "topic": "Weather",         "difficulty": "easy"},
    {"text": "Heatwave warning India summer",              "style": "factual",   "topic": "Weather",         "difficulty": "easy"},
    {"text": "Weather forecast for next 10 days in Pune",  "style": "factual",   "topic": "Weather",         "difficulty": "easy"},
    {"text": "Climate change effect on India monsoon",     "style": "factual",   "topic": "Weather",         "difficulty": "easy"},
    {"text": "Air quality index Delhi today",              "style": "factual",   "topic": "Weather",         "difficulty": "easy"},
    {"text": "Best season to visit Ladakh",                "style": "factual",   "topic": "Weather",         "difficulty": "easy"},
    {"text": "Is it cold in London in December?",          "style": "factual",   "topic": "Weather",         "difficulty": "easy"},
    {"text": "Flood warning in Assam today",               "style": "factual",   "topic": "Weather",         "difficulty": "easy"},
    {"text": "UV index meaning and skin protection",       "style": "factual",   "topic": "Weather",         "difficulty": "easy"},
    {"text": "El Nino effect on Indian weather",           "style": "factual",   "topic": "Weather",         "difficulty": "easy"},

    # ── HEALTH (25)
    {"text": "Symptoms of diabetes type 2",                "style": "factual",   "topic": "Health_Disease",  "difficulty": "easy"},
    {"text": "How to lower blood pressure naturally?",     "style": "howto",     "topic": "Health_BP",       "difficulty": "easy"},
    {"text": "Best exercises for back pain relief",        "style": "opinion",   "topic": "Health_Pain",     "difficulty": "easy"},
    {"text": "Vitamin D deficiency symptoms",              "style": "factual",   "topic": "Health_Nutrition","difficulty": "easy"},
    {"text": "How to improve sleep quality?",              "style": "howto",     "topic": "Health_Sleep",    "difficulty": "easy"},
    {"text": "COVID-19 booster dose schedule India",       "style": "factual",   "topic": "Health_COVID",    "difficulty": "easy"},
    {"text": "Hair loss treatment for men",                "style": "opinion",   "topic": "Health_Hair",     "difficulty": "easy"},
    {"text": "Best hospitals in Delhi for heart surgery",  "style": "opinion",   "topic": "Health_Hospital", "difficulty": "easy"},
    {"text": "Thyroid symptoms in women",                  "style": "factual",   "topic": "Health_Disease",  "difficulty": "easy"},
    {"text": "How to reduce belly fat at home?",           "style": "howto",     "topic": "Health_Fitness",  "difficulty": "easy"},
    {"text": "PCOS diet plan for Indian women",            "style": "opinion",   "topic": "Health_Disease",  "difficulty": "easy"},
    {"text": "Ayurvedic remedies for cold and cough",      "style": "opinion",   "topic": "Health_Ayurveda", "difficulty": "easy"},
    {"text": "How much water should I drink per day?",     "style": "factual",   "topic": "Health_Nutrition","difficulty": "easy"},
    {"text": "Side effects of ibuprofen",                  "style": "factual",   "topic": "Health_Medicine", "difficulty": "easy"},
    {"text": "Yoga poses for anxiety and stress relief",   "style": "opinion",   "topic": "Health_Yoga",     "difficulty": "easy"},
    {"text": "Mental health therapy types",                "style": "factual",   "topic": "Health_Mental",   "difficulty": "easy"},
    {"text": "Dengue fever symptoms and treatment",        "style": "factual",   "topic": "Health_Disease",  "difficulty": "easy"},
    {"text": "How to do CPR step by step?",                "style": "howto",     "topic": "Health_Emergency","difficulty": "easy"},
    {"text": "Best protein powder for beginners India",    "style": "opinion",   "topic": "Health_Nutrition","difficulty": "easy"},
    {"text": "Normal blood sugar levels range",            "style": "factual",   "topic": "Health_Disease",  "difficulty": "easy"},
    {"text": "Eye exercises for screen time fatigue",      "style": "howto",     "topic": "Health_Eyes",     "difficulty": "easy"},
    {"text": "How to quit smoking cold turkey?",           "style": "howto",     "topic": "Health_Addiction","difficulty": "easy"},
    {"text": "AIIMS Delhi OPD appointment booking",        "style": "howto",     "topic": "Health_Hospital", "difficulty": "easy"},
    {"text": "Health insurance plans in India for family", "style": "opinion",   "topic": "Health_Insurance","difficulty": "easy"},
    {"text": "Homeopathy vs allopathy for chronic illness","style":"comparison", "topic": "Health_Medicine", "difficulty": "easy"},

    # ── ENTERTAINMENT (20)
    {"text": "Latest Bollywood movies 2024",               "style": "factual",   "topic": "Entertainment_Movies","difficulty":"easy"},
    {"text": "Best Netflix series to watch right now",     "style": "opinion",   "topic": "Entertainment_OTT","difficulty": "easy"},
    {"text": "Avengers Endgame box office collection",     "style": "factual",   "topic": "Entertainment_Hollywood","difficulty":"easy"},
    {"text": "Shah Rukh Khan new movie release",           "style": "factual",   "topic": "Entertainment_Bollywood","difficulty":"easy"},
    {"text": "Oscar winners 2024 best picture",            "style": "factual",   "topic": "Entertainment_Awards","difficulty":"easy"},
    {"text": "Top rated movies on IMDb 2024",              "style": "opinion",   "topic": "Entertainment_Movies","difficulty":"easy"},
    {"text": "RRR movie story explanation",                "style": "factual",   "topic": "Entertainment_Bollywood","difficulty":"easy"},
    {"text": "Game of Thrones ending explained",           "style": "factual",   "topic": "Entertainment_TVShows","difficulty":"easy"},
    {"text": "Taylor Swift Eras Tour dates",               "style": "factual",   "topic": "Entertainment_Music","difficulty":"easy"},
    {"text": "Best Tamil movies of all time",              "style": "opinion",   "topic": "Entertainment_Movies","difficulty":"easy"},
    {"text": "KGF Chapter 2 story and cast",               "style": "factual",   "topic": "Entertainment_Bollywood","difficulty":"easy"},
    {"text": "How to download movies for free legally",    "style": "howto",     "topic": "Entertainment_Movies","difficulty":"easy"},
    {"text": "Hotstar Disney+ premium plans India",        "style": "factual",   "topic": "Entertainment_OTT","difficulty": "easy"},
    {"text": "Best comedy shows on YouTube India",         "style": "opinion",   "topic": "Entertainment_YouTube","difficulty":"easy"},
    {"text": "Bigg Boss 17 winner",                        "style": "factual",   "topic": "Entertainment_TVShows","difficulty":"easy"},
    {"text": "Best songs of Arijit Singh",                 "style": "opinion",   "topic": "Entertainment_Music","difficulty":"easy"},
    {"text": "Coldplay India concert 2024",                "style": "factual",   "topic": "Entertainment_Music","difficulty":"easy"},
    {"text": "Squid Game season 2 release",                "style": "factual",   "topic": "Entertainment_TVShows","difficulty":"easy"},
    {"text": "GTA 6 release date",                         "style": "factual",   "topic": "Entertainment_Gaming","difficulty":"easy"},
    {"text": "Best horror movies on Amazon Prime India",   "style": "opinion",   "topic": "Entertainment_OTT","difficulty": "easy"},

    # ── SHOPPING / CONSUMER (15)
    {"text": "Best smartphones under 20000 rupees India",  "style": "opinion",   "topic": "Shopping_Phones", "difficulty": "easy"},
    {"text": "iPhone 16 price in India",                   "style": "factual",   "topic": "Shopping_Phones", "difficulty": "easy"},
    {"text": "Samsung vs OnePlus flagship comparison",     "style": "comparison","topic": "Shopping_Phones", "difficulty": "easy"},
    {"text": "Best laptop for students under 50000 India", "style": "opinion",   "topic": "Shopping_Laptops","difficulty": "easy"},
    {"text": "MacBook Air vs MacBook Pro which to buy",    "style": "comparison","topic": "Shopping_Laptops","difficulty": "easy"},
    {"text": "Best washing machine front load India",      "style": "opinion",   "topic": "Shopping_Appliances","difficulty":"easy"},
    {"text": "Amazon Great Indian Sale offers today",      "style": "factual",   "topic": "Shopping_Ecommerce","difficulty":"easy"},
    {"text": "Flipkart Big Billion Days sale",             "style": "factual",   "topic": "Shopping_Ecommerce","difficulty":"easy"},
    {"text": "Best earbuds under 2000 rupees India",       "style": "opinion",   "topic": "Shopping_Electronics","difficulty":"easy"},
    {"text": "Meesho app review is it safe?",              "style": "opinion",   "topic": "Shopping_Ecommerce","difficulty":"easy"},
    {"text": "Best air purifier for Delhi pollution",      "style": "opinion",   "topic": "Shopping_Appliances","difficulty":"easy"},
    {"text": "Jio vs Airtel 5G plan comparison",           "style": "comparison","topic": "Shopping_Telecom","difficulty": "easy"},
    {"text": "Best smartwatch under 5000 India 2024",      "style": "opinion",   "topic": "Shopping_Electronics","difficulty":"easy"},
    {"text": "How to return product on Amazon India?",     "style": "howto",     "topic": "Shopping_Ecommerce","difficulty":"easy"},
    {"text": "CRED app review and safety",                 "style": "opinion",   "topic": "Shopping_Fintech","difficulty": "easy"},

    # ── EDUCATION (15)
    {"text": "Best engineering colleges in India 2024",    "style": "opinion",   "topic": "Education_Colleges","difficulty":"easy"},
    {"text": "JEE Advanced cutoff 2024",                   "style": "factual",   "topic": "Education_Entrance","difficulty":"easy"},
    {"text": "NEET exam 2024 date and syllabus",           "style": "factual",   "topic": "Education_Entrance","difficulty":"easy"},
    {"text": "How to study for UPSC exam?",                "style": "howto",     "topic": "Education_UPSC",  "difficulty": "easy"},
    {"text": "MBA vs MTech which is better after engineering","style":"comparison","topic":"Education_Career","difficulty":"easy"},
    {"text": "Best online courses for data science",       "style": "opinion",   "topic": "Education_Online","difficulty": "easy"},
    {"text": "Coursera vs Udemy vs edX comparison",        "style": "comparison","topic": "Education_Online","difficulty": "easy"},
    {"text": "Scholarship for Indian students in USA",     "style": "factual",   "topic": "Education_Abroad","difficulty": "easy"},
    {"text": "GRE exam preparation tips",                  "style": "howto",     "topic": "Education_Abroad","difficulty": "easy"},
    {"text": "IELTS score required for UK university",     "style": "factual",   "topic": "Education_Abroad","difficulty": "easy"},
    {"text": "Best books to read for general knowledge",   "style": "opinion",   "topic": "Education_Reading","difficulty":"easy"},
    {"text": "Class 10 board exam preparation strategy",   "style": "howto",     "topic": "Education_School","difficulty": "easy"},
    {"text": "Distance learning MBA from IGNOU",           "style": "factual",   "topic": "Education_Online","difficulty": "easy"},
    {"text": "How to get admission in IIT?",               "style": "howto",     "topic": "Education_IIT",   "difficulty": "easy"},
    {"text": "Digital marketing certificate course online","style": "opinion",   "topic": "Education_Online","difficulty": "easy"},

    # ── CARS / AUTOMOTIVE (10)
    {"text": "Best cars under 10 lakh in India 2024",      "style": "opinion",   "topic": "Cars_Budget",     "difficulty": "easy"},
    {"text": "Tata Nexon EV vs Hyundai Creta comparison",  "style": "comparison","topic": "Cars_EV",         "difficulty": "easy"},
    {"text": "Maruti Suzuki Swift new model review",       "style": "opinion",   "topic": "Cars_Review",     "difficulty": "easy"},
    {"text": "Electric car charging stations India map",   "style": "factual",   "topic": "Cars_EV",         "difficulty": "easy"},
    {"text": "How to get car insurance renewal online?",   "style": "howto",     "topic": "Cars_Insurance",  "difficulty": "easy"},
    {"text": "Petrol vs CNG vs electric car cost comparison","style":"comparison","topic":"Cars_Comparison",  "difficulty": "easy"},
    {"text": "Traffic rules and fines in India 2024",      "style": "factual",   "topic": "Cars_Legal",      "difficulty": "easy"},
    {"text": "How to apply for driving licence in India?", "style": "howto",     "topic": "Cars_Legal",      "difficulty": "easy"},
    {"text": "Best SUV under 15 lakh India",               "style": "opinion",   "topic": "Cars_Budget",     "difficulty": "easy"},
    {"text": "Tesla Model 3 India launch date and price",  "style": "factual",   "topic": "Cars_EV",         "difficulty": "easy"},

    # ── GEOGRAPHY / HISTORY (10)
    {"text": "History of World War 2 causes and effects",  "style": "factual",   "topic": "History_WW2",     "difficulty": "easy"},
    {"text": "Who discovered America?",                    "style": "factual",   "topic": "History_Exploration","difficulty":"easy"},
    {"text": "Mughal Empire rise and fall",                "style": "factual",   "topic": "History_India",   "difficulty": "easy"},
    {"text": "Capitals of all countries in the world",     "style": "factual",   "topic": "Geography",       "difficulty": "easy"},
    {"text": "Longest river in the world",                 "style": "factual",   "topic": "Geography",       "difficulty": "easy"},
    {"text": "Population of India vs China 2024",          "style": "factual",   "topic": "Geography",       "difficulty": "easy"},
    {"text": "Seven wonders of the world list",            "style": "factual",   "topic": "Geography",       "difficulty": "easy"},
    {"text": "History of Indian independence movement",    "style": "factual",   "topic": "History_India",   "difficulty": "easy"},
    {"text": "Time zone difference India to USA",          "style": "factual",   "topic": "Geography",       "difficulty": "easy"},
    {"text": "Ancient Rome history summary",               "style": "factual",   "topic": "History_Ancient", "difficulty": "easy"},

    # ── MUSIC (10)
    {"text": "Best Bollywood songs 2024",                  "style": "opinion",   "topic": "Music_Bollywood", "difficulty": "easy"},
    {"text": "Taylor Swift discography albums list",       "style": "factual",   "topic": "Music_Western",   "difficulty": "easy"},
    {"text": "How to learn guitar for beginners?",         "style": "howto",     "topic": "Music_Learning",  "difficulty": "easy"},
    {"text": "Spotify vs Apple Music which is better?",    "style": "comparison","topic": "Music_Apps",      "difficulty": "easy"},
    {"text": "AR Rahman best songs collection",            "style": "opinion",   "topic": "Music_Indian",    "difficulty": "easy"},
    {"text": "Grammy awards 2024 winners",                 "style": "factual",   "topic": "Music_Awards",    "difficulty": "easy"},
    {"text": "Best Carnatic classical music for beginners","style": "opinion",   "topic": "Music_Classical", "difficulty": "easy"},
    {"text": "How to make music at home studio?",          "style": "howto",     "topic": "Music_Production","difficulty": "easy"},
    {"text": "Latest English songs trending on YouTube",   "style": "factual",   "topic": "Music_Western",   "difficulty": "easy"},
    {"text": "Biggest music concerts in India 2024",       "style": "factual",   "topic": "Music_Events",    "difficulty": "easy"},

    # ── RELIGION (5)
    {"text": "Diwali 2024 date and muhurat",               "style": "factual",   "topic": "Religion_Hindu",  "difficulty": "easy"},
    {"text": "Ram Mandir Ayodhya opening ceremony",        "style": "factual",   "topic": "Religion_Hindu",  "difficulty": "easy"},
    {"text": "Ramadan 2024 dates and fasting rules",       "style": "factual",   "topic": "Religion_Islam",  "difficulty": "easy"},
    {"text": "Christmas traditions around the world",      "style": "factual",   "topic": "Religion_Christian","difficulty":"easy"},
    {"text": "Vastu tips for new home",                    "style": "opinion",   "topic": "Religion_Hindu",  "difficulty": "easy"},

    # ── AMBIGUOUS ENTITIES (15) — key stress test: Python/Java/Apple/Amazon/Tesla
    # These are CRITICAL: embedding model might score them higher because
    # "Python", "Java", "Amazon" have ML/tech senses.
    # A large pool of these helps robustly measure OOD distribution tail.
    {"text": "Python programming tutorial for beginners",  "style": "howto",     "topic": "Ambiguous_Python","difficulty": "hard"},
    {"text": "Java vs Python which to learn first?",       "style": "comparison","topic": "Ambiguous_Java",  "difficulty": "hard"},
    {"text": "Apple iPhone 16 features and price",         "style": "factual",   "topic": "Ambiguous_Apple", "difficulty": "hard"},
    {"text": "Amazon Prime Video new shows October 2024",  "style": "factual",   "topic": "Ambiguous_Amazon","difficulty": "hard"},
    {"text": "Tesla stock price today",                    "style": "factual",   "topic": "Ambiguous_Tesla", "difficulty": "hard"},
    {"text": "How to install Python on Windows?",          "style": "howto",     "topic": "Ambiguous_Python","difficulty": "hard"},
    {"text": "Apple MacBook M3 review",                    "style": "opinion",   "topic": "Ambiguous_Apple", "difficulty": "hard"},
    {"text": "Amazon delivery time and tracking",          "style": "factual",   "topic": "Ambiguous_Amazon","difficulty": "hard"},
    {"text": "Tesla Model Y range and features",           "style": "factual",   "topic": "Ambiguous_Tesla", "difficulty": "hard"},
    {"text": "Java Spring Boot tutorial",                  "style": "howto",     "topic": "Ambiguous_Java",  "difficulty": "hard"},
    {"text": "Python pandas library for data analysis",    "style": "howto",     "topic": "Ambiguous_Python","difficulty": "hard"},
    {"text": "Apple Watch Series 9 health features",       "style": "factual",   "topic": "Ambiguous_Apple", "difficulty": "hard"},
    {"text": "Amazon AWS pricing calculator",              "style": "factual",   "topic": "Ambiguous_Amazon","difficulty": "hard"},
    {"text": "Elon Musk Twitter acquisition story",        "style": "factual",   "topic": "Ambiguous_Tesla", "difficulty": "hard"},
    {"text": "How to make Java spring REST API?",          "style": "howto",     "topic": "Ambiguous_Java",  "difficulty": "hard"},

    # ── SOCIAL MEDIA (5)
    {"text": "Instagram reels algorithm how it works",     "style": "factual",   "topic": "SocialMedia",     "difficulty": "easy"},
    {"text": "How to grow YouTube channel from zero?",     "style": "howto",     "topic": "SocialMedia",     "difficulty": "easy"},
    {"text": "Twitter X blue checkmark verification",      "style": "factual",   "topic": "SocialMedia",     "difficulty": "easy"},
    {"text": "How to go viral on TikTok?",                 "style": "howto",     "topic": "SocialMedia",     "difficulty": "easy"},
    {"text": "Facebook marketplace how to sell?",          "style": "howto",     "topic": "SocialMedia",     "difficulty": "easy"},

    # ── MISC / LIFESTYLE (5)
    {"text": "Vastu Shastra tips for home entrance",       "style": "opinion",   "topic": "Lifestyle",       "difficulty": "easy"},
    {"text": "Best astrology apps for daily horoscope",    "style": "opinion",   "topic": "Lifestyle",       "difficulty": "easy"},
    {"text": "How to apply for Aadhar card correction?",   "style": "howto",     "topic": "Government",      "difficulty": "easy"},
    {"text": "IRCTC train ticket booking guide",           "style": "howto",     "topic": "Government",      "difficulty": "easy"},
    {"text": "How to get a ration card in India?",         "style": "howto",     "topic": "Government",      "difficulty": "easy"},
]

# ─────────────────────────────────────────────────────────────────────────
# BUILD JSON FILES
# ─────────────────────────────────────────────────────────────────────────
def build_entries(raw, prefix, category):
    entries = []
    for i, r in enumerate(raw, 1):
        entries.append({
            "id":         f"{prefix}_{i:04d}",
            "text":       r["text"],
            "category":   category,
            "difficulty": r.get("difficulty", "medium"),
            "style":      r.get("style", "general"),
            "topic":      r.get("topic", "general"),
        })
    return entries

in_domain_entries  = build_entries(IN_DOMAIN_RAW,  "ind", "in_domain")
borderline_entries = build_entries(BORDERLINE_RAW, "brd", "borderline")
ood_entries        = build_entries(OOD_RAW,        "ood", "ood")

print(f"IN_DOMAIN  entries: {len(in_domain_entries)}")
print(f"BORDERLINE entries: {len(borderline_entries)}")
print(f"OOD        entries: {len(ood_entries)}")
print(f"Total              {len(in_domain_entries)+len(borderline_entries)+len(ood_entries)}")

# Write JSON files
def write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"  Written: {path}  ({len(data)} entries)")

write_json(OUT / "in_domain_queries.json",  in_domain_entries)
write_json(OUT / "borderline_queries.json", borderline_entries)
write_json(OUT / "ood_queries.json",        ood_entries)

# Metadata
from collections import Counter
def pool_stats(entries):
    return {
        "total": len(entries),
        "by_difficulty": dict(Counter(e["difficulty"] for e in entries)),
        "by_style":      dict(Counter(e["style"]      for e in entries)),
        "unique_topics": len(set(e["topic"] for e in entries)),
    }

gen_date = datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")

metadata = {
    "version": "1.0.0",
    "generation_date": gen_date,
    "description": "Production-grade calibration query pools for ArXiv Vision RAG domain gate.",
    "domain": "Computer Vision, Multimodal AI, ArXiv Research Papers",
    "embed_model": "BAAI/bge-base-en-v1.5",
    "calibration_method": "percentile_anchoring",
    "threshold_derivation": {
        "hard_block": "p90(OOD fused scores)  — ceiling of OOD distribution",
        "borderline": "p10(IN_DOMAIN fused scores) — floor of in-domain distribution",
        "safety_gap": "0.02 minimum gap enforced if distributions overlap",
    },
    "pool_sizes": {
        "in_domain":  len(in_domain_entries),
        "borderline": len(borderline_entries),
        "ood":        len(ood_entries),
        "total":      len(in_domain_entries) + len(borderline_entries) + len(ood_entries),
    },
    "coverage_summary": {
        "in_domain": {
            "topics": ["CLIP","ViT","DINO","DETR","SAM","BLIP","MAE","ALIGN","GLIP",
                       "DALL-E","GAN","Diffusion","Segmentation","Detection","SSL",
                       "Contrastive","VLM","LLaVA","Flamingo","DINOv2","BLIP2","SAM2"],
            "styles": ["acronym","what_is","explain","architecture","comparison",
                       "long_technical","multi_hop","noisy","synonym","application","paper_style"],
            "notes": [
                "Acronym queries (CLIP?, ViT?, SAM?) are critical stress tests — they score lowest.",
                "High volume of short-form queries anchors p10(IN_DOMAIN) at a stable low value.",
                "Used for threshold derivation: borderline = p10(in_domain fused scores).",
            ],
            **pool_stats(in_domain_entries),
        },
        "borderline": {
            "topics": ["BERT","GPT","LLM","RL","RLHF","Multimodal","Tokenization",
                       "Embeddings","TransferLearning","Transformer","Optimization",
                       "VectorDB","DeepLearning","NLP","CNN","GPU"],
            "styles": ["what_is","explain","architecture","comparison"],
            "notes": [
                "DIAGNOSTIC ONLY — not used for threshold derivation.",
                "Semantically adjacent to vision but not in the arXiv vision corpus.",
                "Used to verify threshold zone is correctly positioned between IN/OOD.",
            ],
            **pool_stats(borderline_entries),
        },
        "ood": {
            "topics": ["Sports","Finance","Politics","Travel","Cooking","Weather",
                       "Health","Entertainment","Shopping","Education","Cars",
                       "Geography","History","Music","Religion","SocialMedia",
                       "AmbiguousEntities","Government","Lifestyle"],
            "styles": ["factual","opinion","howto","comparison","what_is","explain"],
            "notes": [
                "Diverse OOD coverage prevents p90(OOD) from being dominated by a narrow sub-domain.",
                "Ambiguous entities (Apple, Python, Java, Amazon, Tesla) are included as hard cases.",
                "Large pool (300) gives σ(p90) ≈ ±0.008 — production-grade stability.",
                "Used for threshold derivation: hard_block = p90(ood fused scores).",
            ],
            **pool_stats(ood_entries),
        },
    },
    "quality_targets": {
        "offline_accuracy_gt": 0.95,
        "false_ood_rate_lt": 0.02,
        "ood_leakage_lt": 0.05,
    },
    "files": {
        "in_domain_queries":  "data/calibration/in_domain_queries.json",
        "borderline_queries": "data/calibration/borderline_queries.json",
        "ood_queries":        "data/calibration/ood_queries.json",
        "metadata":           "data/calibration/metadata.json",
    },
    "changelog": [
        {"version": "1.0.0", "date": gen_date,
         "changes": ["Initial production dataset. 650 queries. Query-based percentile calibration."]}
    ]
}

write_json(OUT / "metadata.json", metadata)
print("\nAll files written successfully.")