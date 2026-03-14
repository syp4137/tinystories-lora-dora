import torch
import argparse
import json
import os
import math
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

from bpe_tokenizer import BPETokenizer
from transformer_model import TinyStoriesConfig, TinyStoriesForCausalLM

class LoRALinear(nn.Module):
    def __init__(self, linear, r=8, alpha=16, dropout=0.0):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.r = r
        self.scaling = alpha / r if r > 0 else 0.0
        self.dropout = nn.Dropout(dropout)

        self.weight = linear.weight
        self.weight.requires_grad = False
        self.bias = linear.bias
        if self.bias is not None:
            self.bias.requires_grad = False

        if r > 0:
            self.lora_A = nn.Parameter(torch.zeros(r, self.in_features))
            self.lora_B = nn.Parameter(torch.zeros(self.out_features, r))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)
        else:
            self.lora_A = None
            self.lora_B = None

    def forward(self, x):
        result = F.linear(x, self.weight, self.bias)
        if self.r > 0:
            lora_out = F.linear(self.dropout(x), self.lora_A)
            lora_out = F.linear(lora_out, self.lora_B)
            result = result + lora_out * self.scaling
        return result

class DoRALinear(nn.Module):
    def __init__(self, linear, r=8, alpha=16, dropout=0.0):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.r = r
        self.scaling = alpha / r if r > 0 else 0.0
        self.dropout = nn.Dropout(dropout)

        self.weight = linear.weight
        self.weight.requires_grad = False
        self.bias = linear.bias
        if self.bias is not None:
            self.bias.requires_grad = False

        with torch.no_grad():
            init_m = torch.linalg.norm(self.weight, dim=1)
        self.weight_m = nn.Parameter(init_m)

        if r > 0:
            self.lora_A = nn.Parameter(torch.zeros(r, self.in_features))
            self.lora_B = nn.Parameter(torch.zeros(self.out_features, r))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)
        else:
            self.lora_A = None
            self.lora_B = None

    def forward(self, x):
        base = F.linear(x, self.weight, None)
        if self.r == 0:
            result = base
        else:
            dropout_x = self.dropout(x)
            lora_out = F.linear(F.linear(dropout_x, self.lora_A), self.lora_B)
            new_weight_v = self.weight + (self.lora_B @ self.lora_A) * self.scaling
            denom = torch.linalg.norm(new_weight_v, dim=1).detach()
            norm_scale = (self.weight_m / denom).unsqueeze(0)
            result = base + (norm_scale - 1.0) * F.linear(dropout_x, self.weight, None)
            result = result + (norm_scale * lora_out) * self.scaling
        if self.bias is not None:
            result = result + self.bias
        return result

def replace_with_lora(module, attr_name, r, alpha, dropout):
    linear = getattr(module, attr_name)
    if not isinstance(linear, nn.Linear):
        return
    lora = LoRALinear(linear, r=r, alpha=alpha, dropout=dropout)
    setattr(module, attr_name, lora)

def replace_with_dora(module, attr_name, r, alpha, dropout):
    linear = getattr(module, attr_name)
    if not isinstance(linear, nn.Linear):
        return
    dora = DoRALinear(linear, r=r, alpha=alpha, dropout=dropout)
    setattr(module, attr_name, dora)

def apply_lora(model, targets, r=8, alpha=16, dropout=0.0):
    target_set = set(t.strip() for t in targets.split(",") if t.strip())
    for layer in model.transformer.layers:
        if "q" in target_set:
            replace_with_lora(layer.attention, "query", r, alpha, dropout)
        if "k" in target_set:
            replace_with_lora(layer.attention, "key", r, alpha, dropout)
        if "v" in target_set:
            replace_with_lora(layer.attention, "value", r, alpha, dropout)
        if "o" in target_set:
            replace_with_lora(layer.attention, "output", r, alpha, dropout)
        if "ff1" in target_set:
            replace_with_lora(layer.feed_forward, "dense1", r, alpha, dropout)
        if "ff2" in target_set:
            replace_with_lora(layer.feed_forward, "dense2", r, alpha, dropout)

def apply_dora(model, targets, r=8, alpha=16, dropout=0.0):
    target_set = set(t.strip() for t in targets.split(",") if t.strip())
    for layer in model.transformer.layers:
        if "q" in target_set:
            replace_with_dora(layer.attention, "query", r, alpha, dropout)
        if "k" in target_set:
            replace_with_dora(layer.attention, "key", r, alpha, dropout)
        if "v" in target_set:
            replace_with_dora(layer.attention, "value", r, alpha, dropout)
        if "o" in target_set:
            replace_with_dora(layer.attention, "output", r, alpha, dropout)
        if "ff1" in target_set:
            replace_with_dora(layer.feed_forward, "dense1", r, alpha, dropout)
        if "ff2" in target_set:
            replace_with_dora(layer.feed_forward, "dense2", r, alpha, dropout)

def detect_lora_targets(state_dict):
    targets = set()
    for key in state_dict.keys():
        if ".attention.query.lora_" in key:
            targets.add("q")
        if ".attention.key.lora_" in key:
            targets.add("k")
        if ".attention.value.lora_" in key:
            targets.add("v")
        if ".attention.output.lora_" in key:
            targets.add("o")
        if ".feed_forward.dense1.lora_" in key:
            targets.add("ff1")
        if ".feed_forward.dense2.lora_" in key:
            targets.add("ff2")
    return targets

def detect_dora_targets(state_dict):
    targets = set()
    for key in state_dict.keys():
        if ".attention.query.weight_m" in key:
            targets.add("q")
        if ".attention.key.weight_m" in key:
            targets.add("k")
        if ".attention.value.weight_m" in key:
            targets.add("v")
        if ".attention.output.weight_m" in key:
            targets.add("o")
        if ".feed_forward.dense1.weight_m" in key:
            targets.add("ff1")
        if ".feed_forward.dense2.weight_m" in key:
            targets.add("ff2")
    return targets

def infer_lora_r(state_dict):
    for key, value in state_dict.items():
        if key.endswith(".lora_A") and value.ndim == 2:
            return value.shape[0]
    return None

def load_tokenizer(tokenizer_path):
    return BPETokenizer.load(tokenizer_path)


def build_config(model_path, tokenizer):
    config_path = os.path.join(os.path.dirname(model_path), "args.json")
    fallback_config_path = os.path.join(os.path.dirname(__file__), "args.json")
    if not os.path.exists(config_path) and os.path.exists(fallback_config_path):
        config_path = fallback_config_path

    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            train_args = json.load(f)
        config = TinyStoriesConfig(
            vocab_size=len(tokenizer.token2id),
            hidden_size=train_args.get("hidden_size", 256),
            num_hidden_layers=train_args.get("num_layers", 4),
            num_attention_heads=train_args.get("num_heads", 8),
            intermediate_size=train_args.get("intermediate_size", 1024),
            hidden_dropout_prob=train_args.get("dropout", 0.1),
            attention_probs_dropout_prob=train_args.get("dropout", 0.1),
            max_position_embeddings=train_args.get("max_seq_len", 512),
            window_size=train_args.get("window_size", 256),
        )
    else:
        config = TinyStoriesConfig(vocab_size=len(tokenizer.token2id))
    return config


def load_model(model_path, config, device, lora_args):
    model = TinyStoriesForCausalLM(config)
    state_dict = torch.load(model_path, map_location=device)
    dora_targets = detect_dora_targets(state_dict)
    lora_targets = detect_lora_targets(state_dict)
    if dora_targets:
        inferred_r = infer_lora_r(state_dict)
        r = lora_args.lora_r if lora_args.lora_r is not None else inferred_r
        targets = lora_args.lora_targets or ",".join(sorted(dora_targets))
        if r is None:
            raise ValueError("DoRA weights detected but lora_r could not be inferred.")
        apply_dora(model, targets=targets, r=r, alpha=lora_args.lora_alpha, dropout=lora_args.lora_dropout)
        print(f"Applied DoRA for targets={targets} r={r} alpha={lora_args.lora_alpha}")
    elif lora_targets:
        inferred_r = infer_lora_r(state_dict)
        r = lora_args.lora_r if lora_args.lora_r is not None else inferred_r
        targets = lora_args.lora_targets or ",".join(sorted(lora_targets))
        if r is None:
            raise ValueError("LoRA weights detected but lora_r could not be inferred.")
        apply_lora(model, targets=targets, r=r, alpha=lora_args.lora_alpha, dropout=lora_args.lora_dropout)
        print(f"Applied LoRA for targets={targets} r={r} alpha={lora_args.lora_alpha}")
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def format_prompt(example):
    instruction = example.get("instruction", "").strip()
    text = example.get("text", "").strip()
    if instruction and text:
        return f"{instruction}\n\n{text}"
    if instruction:
        return instruction
    return text


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


@torch.no_grad()
def generate_one(
    model,
    tokenizer,
    prompt,
    device,
    max_length=120,
    temperature=1.0,
    top_k=0,
    top_p=0.9,
):
    input_ids = torch.tensor(
        [tokenizer.encode(prompt, add_special_tokens=True)],
        dtype=torch.long,
        device=device,
    )
    eos_token_id = tokenizer.token2id.get("<eos>", None)

    output_ids = model.generate(
        input_ids=input_ids,
        max_length=max_length,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_token_id=eos_token_id,
    )

    output_text = tokenizer.decode(output_ids[0].tolist())

    # prompt 포함 전체 문자열이 decode될 수 있어서 generation 부분만 분리
    if output_text.startswith(prompt):
        generated_text = output_text[len(prompt):].strip()
    else:
        generated_text = output_text.strip()

    return output_text, generated_text


def main():
    parser = argparse.ArgumentParser(
        description="Generate text using a trained TinyStories model."
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="tinystories_model/best_model.pth",
        help="Path to the trained model checkpoint",
    )
    parser.add_argument(
        "--tokenizer_path",
        type=str,
        default="bpe_tokenizer_tinystories.pkl",
        help="Path to the BPE tokenizer",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Single prompt to generate from",
    )
    parser.add_argument(
        "--prompts_path",
        type=str,
        default=None,
        help="Path to JSONL prompt file for batch generation",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Path to save JSONL outputs for batch generation",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=220,
        help="Maximum total length of generated text",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.9,
        help="Sampling temperature",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=0,
        help="Top-k sampling",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.9,
        help="Top-p (nucleus) sampling",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device to use",
    )
    parser.add_argument("--lora_r", type=int, default=None)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--lora_targets", type=str, default=None)
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    args = parser.parse_args()

    # reproducibility
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # device
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print(f"Using device: {device}")

    # load tokenizer / model once
    tokenizer = load_tokenizer(args.tokenizer_path)
    config = build_config(args.model_path, tokenizer)
    model = load_model(args.model_path, config, device, lora_args=args)

    # mode 1: single prompt
    if args.prompt is not None:
        full_text, generated_text = generate_one(
            model=model,
            tokenizer=tokenizer,
            prompt=args.prompt,
            device=device,
            max_length=args.max_length,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
        print(f"Prompt:\n{args.prompt}\n")
        print(f"Generated (full):\n{full_text}\n")
        print(f"Generated continuation:\n{generated_text}")
        return

    # mode 2: batch prompts from JSONL
    if args.prompts_path is not None:
        if args.output_path is None:
            args.output_path = "results/baseline_outputs.jsonl"
            print(f"--output_path not provided. Defaulting to {args.output_path}")

        rows = []
        for i, ex in enumerate(read_jsonl(args.prompts_path), start=1):
            full_prompt = format_prompt(ex)

            full_text, generated_text = generate_one(
                model=model,
                tokenizer=tokenizer,
                prompt=full_prompt,
                device=device,
                max_length=args.max_length,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
            )

            row = {
                "prompt_id": ex.get("prompt_id", f"row_{i}"),
                "category": ex.get("category", ""),
                "subcategory": ex.get("subcategory", ""),
                "instruction": ex.get("instruction", ""),
                "text": ex.get("text", ""),
                "full_prompt": full_prompt,
                "full_output": full_text,
                "generated_text": generated_text,
            }
            rows.append(row)

            if i <= 3:
                print("=" * 80)
                print(f"[Sample {i}] {row['prompt_id']}")
                print("PROMPT:")
                print(full_prompt)
                print("\nGENERATED:")
                print(generated_text)
                print("=" * 80)

            if i % 10 == 0:
                print(f"Generated {i} prompts...")

        write_jsonl(args.output_path, rows)
        print(f"Saved {len(rows)} generations to {args.output_path}")
        return

    raise ValueError("Provide either --prompt or --prompts_path")


if __name__ == "__main__":
    main()
