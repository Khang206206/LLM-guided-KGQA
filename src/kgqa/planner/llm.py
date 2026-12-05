"""LLM planner backends. Both take a list of chat prompts and return raw text completions."""
import json
import re


def parse_subquestions(text: str) -> list[str]:
    """Extract the first JSON list of strings from an LLM reply; fall back to numbered/bulleted lines."""
    match = re.search(r"\[.*?\]", text, flags=re.S)
    if match:
        try:
            items = json.loads(match.group(0))
            if isinstance(items, list):
                return [str(s).strip() for s in items if str(s).strip()]
        except json.JSONDecodeError:
            pass
    lines = [re.sub(r"^\s*(\d+[.)]|[-*])\s*", "", line).strip() for line in text.splitlines()]
    return [line for line in lines if line.endswith("?")]


class VLLMPlanner:
    backend = "vllm"

    def __init__(self, cfg: dict):
        from vllm import LLM, SamplingParams

        self.model_name = cfg["model"]
        self.llm = LLM(
            model=cfg["model"],
            dtype=cfg.get("dtype", "float16"),
            max_model_len=cfg.get("max_model_len", 2048),
            gpu_memory_utilization=cfg.get("gpu_memory_utilization", 0.9),
            tensor_parallel_size=cfg.get("tensor_parallel_size", 1),
        )
        self.params = SamplingParams(temperature=cfg.get("temperature", 0.0), max_tokens=cfg.get("max_new_tokens", 256))

    def generate(self, prompts: list[str]) -> list[str]:
        messages = [[{"role": "user", "content": p}] for p in prompts]
        outputs = self.llm.chat(messages, self.params, use_tqdm=False)
        return [o.outputs[0].text for o in outputs]


class HFPlanner:
    backend = "hf"

    def __init__(self, cfg: dict):
        """Fallback when vLLM doesn't run on T4: plain (non-AWQ) checkpoint quantised on the fly with bitsandbytes."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        name = self.model_name = cfg.get("hf_model", "Qwen/Qwen2.5-7B-Instruct")
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(name, quantization_config=quant, device_map="auto")
        self.batch_size = cfg.get("hf_batch_size", 8)
        self.max_new_tokens = cfg.get("max_new_tokens", 256)

    def generate(self, prompts: list[str]) -> list[str]:
        out = []
        for i in range(0, len(prompts), self.batch_size):  # small chunks: long PQL prompts OOM on T4
            out += self._generate(prompts[i : i + self.batch_size])
        return out

    def _generate(self, prompts: list[str]) -> list[str]:
        import torch

        texts = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts]
        batch = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**batch, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.tok.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)


def build_planner(cfg: dict):
    """backend: "vllm" | "hf" | "auto" (try vLLM, fall back to HF 4-bit if vLLM is missing or fails on this GPU)."""
    backend = cfg.get("backend", "auto")
    if backend == "vllm":
        return VLLMPlanner(cfg)
    if backend == "hf":
        return HFPlanner(cfg)
    if backend != "auto":
        raise ValueError(f"unknown backend {backend!r}")
    try:
        return VLLMPlanner(cfg)
    except Exception as e:  # ImportError, unsupported GPU, CUDA/NCCL errors...
        print(f"[planner] vLLM unavailable ({type(e).__name__}: {str(e)[:200]}) -> falling back to HF 4-bit")
        import gc

        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except ImportError:
            pass
        return HFPlanner(cfg)


def cli_overrides(args) -> dict:
    """Config overrides from the shared --backend / --tp CLI flags (unset flags are ignored)."""
    out = {}
    if getattr(args, "backend", None):
        out["backend"] = args.backend
    if getattr(args, "tp", None):
        out["tensor_parallel_size"] = args.tp
    return out
