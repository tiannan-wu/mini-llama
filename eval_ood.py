"""在 OOD 数字池上测准确率（不是 loss，是"答案对不对"）。

用法：
    python eval_ood.py                    # 评 out/qlora-local
    python eval_ood.py out/qlora-local 80 # 指定 adapter 和条数

背景：loss 会被"记住训练池数字"污染（池内 val 的 loss 0.08，但生成照样错）。
只有在训练时没见过的数字池（60-99）上测"答案对不对"，才是真泛化。
"""

import json
import os
import re
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
VAL_PATH = HERE / "data" / "split" / "val.jsonl"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def resolve_model_path(name: str) -> str:
    try:
        from modelscope import snapshot_download
        return snapshot_download(name)
    except Exception:
        return name


def extract_number(text: str):
    """从生成文本里抓 '答案是 N' 的 N。"""
    m = re.search(r"答案是\s*(-?\d+)", text)
    if m:
        return int(m.group(1))
    nums = re.findall(r"-?\d+", text)
    return int(nums[-1]) if nums else None


PROMPT_MODE = os.environ.get("PROMPT_MODE", "chat")


def build_prompt(tok, instruction: str, mode: str) -> str:
    """三种 prompt 构造方式，用于 Q10（tokenization 是否影响 OOD 准确率）。"""
    if mode == "chat":
        # a) 模型自己的 chat template —— 训练时用的就是这个
        return tok.apply_chat_template(
            [{"role": "user", "content": instruction}],
            tokenize=False, add_generation_prompt=True,
        )
    if mode == "handwritten":
        # b) 手写格式，不用模型的 template
        return f"用户：{instruction}\n助手："
    if mode == "system":
        # c) chat template + system prompt
        return tok.apply_chat_template(
            [{"role": "system", "content": "你是一个计算助手。"},
             {"role": "user", "content": instruction}],
            tokenize=False, add_generation_prompt=True,
        )
    if mode == "raw":
        # d) 裸指令，不加任何角色标记
        return instruction
    raise ValueError(f"未知 PROMPT_MODE: {mode}")


def main():
    adapter = sys.argv[1] if len(sys.argv) > 1 else "out/qlora-local"
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 80

    val_file = Path(os.environ.get("EVAL_VAL", str(VAL_PATH)))
    rows = [json.loads(l) for l in val_file.read_text(encoding="utf-8").splitlines()][:limit]

    path = resolve_model_path(MODEL_NAME)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, trust_remote_code=True, use_kernels=False
    )
    if adapter.lower() not in ("none", ""):
        model = PeftModel.from_pretrained(model, str(HERE / adapter))
    else:
        print("[baseline] 不加载 adapter，测基座模型")
    model.to(DEVICE).eval()

    print("=" * 64)
    print(f"adapter: {adapter}   val: {len(rows)} 条   prompt: {PROMPT_MODE}   device: {DEVICE}")
    print("=" * 64)

    correct = 0
    wrong_examples = []
    BATCH = 8
    with torch.no_grad():
        for i in range(0, len(rows), BATCH):
            chunk = rows[i:i + BATCH]
            prompts = [build_prompt(tok, r["instruction"], PROMPT_MODE) for r in chunk]
            enc = tok(prompts, return_tensors="pt", padding=True).to(DEVICE)
            out = model.generate(
                **enc, max_new_tokens=12, do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
            gen = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for r, g in zip(chunk, gen):
                want = int(re.search(r"-?\d+", r["output"]).group())
                got = extract_number(g)
                if got == want:
                    correct += 1
                else:
                    wrong_examples.append((r["instruction"], want, got, g.strip()))

    acc = correct / len(rows)
    print(f"ACC={acc:.4f} CORRECT={correct}/{len(rows)}")
    print(f"  准确率 {correct}/{len(rows)} = {acc:.1%}")
    print()
    if wrong_examples:
        print("  错误样例（前 8 条）:")
        for ins, want, got, g in wrong_examples[:8]:
            print(f"    {ins:<14} 期望 {want:>4}   得到 {got}      生成: {g!r}")
    print()
    return acc


if __name__ == "__main__":
    main()
