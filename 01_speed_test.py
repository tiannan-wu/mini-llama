"""
W3 · 诊断：为什么生成这么慢

跑法：
    python 01_speed_test.py

做三件事：
    ① 连续跑 3 次生成，看第一次是不是预热
    ② 对比 bf16 和 fp16
    ③ 检查是否真的在用 KV cache

为什么要先测这个：
    LoRA 训练时每步都要前向+反向，如果推理都 3 tok/s，
    训练会慢到没法迭代。先确认是不是环境问题。
"""

import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from modelscope import snapshot_download

MODEL_ID = "Qwen/Qwen2.5-0.5B"
DEVICE = "cuda"


def bench(model, tokenizer, prompt, n_tokens=32, label=""):
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        model.generate(
            **inputs,
            max_new_tokens=n_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"  {label:<28} {dt:>6.2f} 秒   {n_tokens/dt:>6.1f} tok/s")
    return n_tokens / dt


def main():
    path = snapshot_download(MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(path)
    prompt = "Hello, my name is"

    print("=" * 62)
    print("① bf16：连续 4 次，看预热效应")
    print("=" * 62)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(DEVICE)
    model.eval()
    rates = []
    for i in range(4):
        rates.append(bench(model, tokenizer, prompt, 32, f"第 {i+1} 次"))
    print(f"  -> 稳定的速度: {rates[-1]:.1f} tok/s")
    del model
    torch.cuda.empty_cache()

    print()
    print("=" * 62)
    print("② fp16 对照")
    print("=" * 62)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16).to(DEVICE)
    model.eval()
    r16 = bench(model, tokenizer, prompt, 32, "fp16（预热后）")
    bench(model, tokenizer, prompt, 32, "fp16（第二次）")

    print()
    print("=" * 62)
    print("③ 检查 generate 有没有用 KV cache")
    print("=" * 62)
    cfg = model.config
    print(f"  model.config.use_cache = {getattr(cfg, 'use_cache', '?')}")
    print(f"  （True 才有 KV cache；LoRA 训练时要设成 False）")
    print()
    print(f"  kv 头数: {getattr(cfg, 'num_key_value_heads', '?')}")
    print(f"  q 头数 : {cfg.num_attention_heads}")
    print(f"  -> GQA 比例 {cfg.num_attention_heads // getattr(cfg, 'num_key_value_heads', 1)}:1")

    print()
    print("=" * 62)
    print("④ 如果还是很慢，可能的硬件原因")
    print("=" * 62)
    props = torch.cuda.get_device_properties(0)
    print(f"  GPU: {props.name}")
    print(f"  显存: {props.total_memory/1e9:.2f} GB")
    print(f"  SM 数: {props.multi_processor_count}")
    print(f"  bf16 支持: {torch.cuda.is_bf16_supported()}")
    print()
    print("  常见原因：")
    print("    · Windows 上 bf16 走 slow path（试试 fp16）")
    print("    · 笔记本 GPU 降频（nvidia-smi 看温度和频率）")
    print("    · 省电模式 / 电池供电")


if __name__ == "__main__":
    main()
