"""
微调前 vs 微调后：一次跑完，出一张对照表。

跑法：
    cd D:\DeepSeek-AI-Plan\W03-llama-qlora
    python before_after.py

需要先有 out/qlora-local 里的 adapter（qlora_finetune.py 跑过之后就有）。
"""

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

import torch
from modelscope import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER = "out/qlora-local"

PROMPTS = [
    ("计算 23 + 45", "算术：训练集同题型"),
    ("把 7.6 四舍五入到整数", "算术：训练集同题型"),
    ("对 12 做蓝移", "虚构词：数字在训练集内"),
    ("对 68 做蓝移", "虚构词：数字【不在】训练集内"),
    ("对 87 做红移", "虚构词：数字【不在】训练集内"),
]


def ask(model, tok, prompt, max_new=32):
    msgs = [{"role": "user", "content": prompt}]
    ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                  return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    gen = out[0][ids["input_ids"].shape[1]:]
    text = tok.decode(gen, skip_special_tokens=True).strip()
    return text.replace("\n", " ")


def main():
    path = snapshot_download(MODEL)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    print("加载原版模型 …")
    base = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
                                                use_kernels=False, device_map="auto")
    base.eval()

    results = []
    for p, note in PROMPTS:
        results.append((p, note, ask(base, tok, p)))

    print("加载 LoRA adapter …")
    ft = PeftModel.from_pretrained(base, ADAPTER)
    ft.eval()

    for i, (p, note, _) in enumerate(results):
        before = results[i][2]
        after = ask(ft, tok, p)
        results[i] = (p, note, before, after)

    bar = "=" * 92
    print()
    print(bar)
    print("微调前 vs 微调后   （Qwen2.5-0.5B-Instruct + LoRA, r=8, 0.883% 可训练参数）")
    print(bar)
    print()

    for p, note, before, after in results:
        print(f"输入：{p}")
        print(f"   {note}")
        print(f"   微调前：{before}")
        print(f"   微调后：{after}")
        print()

    print(bar)
    print("读法")
    print(bar)
    print("· 前两条：微调前就会算，输出是啰嗦的自然语言；微调后变成固定的「答案是 X」")
    print("· 第三条：微调前【不认识】蓝移，编了一个解释；微调后给出了数字（但算错）")
    print("· 后两条：数字不在训练集里，微调后的数字也不对 —— 它记住了配对，没学会规则")
    print()


if __name__ == "__main__":
    main()
