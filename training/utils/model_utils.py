import torch

from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM

from peft import PeftModel

# ============================================================
# TOKENIZER
# ============================================================

def load_tokenizer(model_name):

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )

    return tokenizer

# ============================================================
# BASE MODEL
# ============================================================

def load_base_model(model_name):

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    return model

# ============================================================
# ADAPTER MODEL
# ============================================================

def load_adapter_model(
    model,
    adapter_path,
):

    model = PeftModel.from_pretrained(
        model,
        adapter_path,
    )

    return model