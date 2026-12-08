"""
W3 · 第 0 步：下载并加载 Qwen2.5-0.5B，验证整条链路

跑法：
    python 00_load_qwen.py

会做四件事：
    ① 用 modelscope 下载模型（1 GB，第一次跑要几分钟）
    ② 加载模型，打印它的真实结构（层数 / 隐藏维度 / 头数 / 词表）
    ③ 跑一次生成，看它能不能说话
    ④ 打印显存占用

为什么要先做这一步：
    LoRA 出问题时，第一个要排除的是"模型能不能正常加载和推理"。
    这一步过了，后面所有问题都可以归因到 LoRA 本身。
"""

import time

import torch
from modelscope import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    print("=" * 64)
    print("① 下载模型")
    print("=" * 64)
    t0 = time.time()
    path = snapshot_download(MODEL_ID)
    print(f"  路径: {path}")
    print(f"  耗时: {time.time() - t0:.1f} 秒（已下载过的话是秒级）")

    print()
    print("=" * 64)
    print("② 加载模型")
    print("=" * 64)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path,
        dtype=torch.bfloat16 if DEVICE == "cuda" else torch.float32,
    ).to(DEVICE)
    model.eval()

    cfg = model.config
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  类型      : {type(model).__name__}")
    print(f"  参数量    : {n_params:,}  ({n_params/1e6:.1f} M)")
    print(f"  层数      : {cfg.num_hidden_layers}")
    print(f"  隐藏维度  : {cfg.hidden_size}")
    print(f"  注意力头  : {cfg.num_attention_heads} 个 q, "
          f"{getattr(cfg, 'num_key_value_heads', cfg.num_attention_heads)} 个 kv")
    print(f"  词表大小  : {cfg.vocab_size:,}")
    print(f"  上下文长度: {cfg.max_position_embeddings}")

    # 和 W2 对照：我们手写的 GPT vs 真实 LLaMA 结构
    print()
    print("  --- 和我们的 W2 小模型对照 ---")
    print(f"  {'':>16}{'W2 手写':>14}{'Qwen2.5-0.5B':>16}")
    print(f"  {'参数量':>16}{'4.88 M':>14}{f'{n_params/1e6:.0f} M':>16}")
    print(f"  {'层数':>16}{'6':>14}{cfg.num_hidden_layers:>16}")
    print(f"  {'隐藏维度':>16}{'256':>14}{cfg.hidden_size:>16}")
    print(f"  {'头数':>16}{'8':>14}{cfg.num_attention_heads:>16}")
    print(f"  {'kv 头数':>16}{'8 (=q)':>14}{getattr(cfg, 'num_key_value_heads', '?'):>16}")
    print(f"  {'位置编码':>16}{'learned':>14}{'RoPE':>16}")
    print(f"  {'FFN':>16}{'GELU 4C':>14}{'SwiGLU':>16}")
    print(f"  {'归一化':>16}{'LayerNorm':>14}{'RMSNorm':>16}")

    print()
    print("=" * 64)
    print("③ 生成")
    print("=" * 64)
    messages = [{"role": "user", "content": "用一句话解释什么是 KV cache。"}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(DEVICE)

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=False,              # 贪心，结果可复现
            pad_token_id=tokenizer.eos_token_id,
        )
    dt = time.perf_counter() - t0

    n_new = out.shape[1] - inputs["input_ids"].shape[1]
    reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"  回复（{n_new} 个 token，{dt:.1f} 秒，{n_new/dt:.1f} tok/s）：")
    print("  " + reply.replace("\n", "\n  "))

    print()
    print("=" * 64)
    print("④ 显存")
    print("=" * 64)
    if DEVICE == "cuda":
        alloc = torch.cuda.max_memory_allocated() / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  峰值显存: {alloc:.2f} GB / {total:.2f} GB")
        print(f"  权重理论值: {n_params * 2 / 1e9:.2f} GB (bf16，每参数 2 字节)")
        print()
        print("  对照：如果训练，还要加")
        print("    · 梯度（全参微调才有）")
        print("    · AdamW 优化器状态（8 bytes/参数，全参微调才有）")
        print("    · 激活值（随 batch × seq_len 增长）")
        print("  → 这就是为什么 7B 全参微调要 80 GB，而 LoRA 只要 15 GB")
    else:
        print("  CPU 模式")

    print()
    print("=" * 64)
    print("通过。模型能加载、能生成。下一步：挂 LoRA。")
    print("=" * 64)


if __name__ == "__main__":
    main()
