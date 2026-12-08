"""
tokenization 对比：空格让序列变长了多少？

跑法：
    cd D:\DeepSeek-AI-Plan\W03-llama-qlora
    python tokenize_demo.py

脚本做了编码兜底，Windows 的 GBK 控制台也不会崩。
"""

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

from modelscope import snapshot_download
from transformers import AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def kind_of(tok, tid):
    """判断一个 token 单独解码出来是完整字符，还是半个字的字节碎片"""
    s = tok.decode([tid])
    if "\ufffd" in s:
        return "字节碎片"
    if len(s.strip()) == 1 and s.strip().isdigit():
        return "数字"
    if s == " ":
        return "空格"
    return "完整字"


def main():
    path = snapshot_download(MODEL)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)

    bar = "=" * 70
    print(bar)
    print("Qwen2.5 的 tokenizer：模板里的一个空格，让序列长了 50%")
    print(bar)
    print()

    # ---------- 1 ----------
    print("【1】只看那个字：带不带前导空格，切法完全不同")
    print("-" * 70)
    for s in ["做", " 做"]:
        ids = tok(s)["input_ids"]
        kinds = [kind_of(tok, i) for i in ids]
        print(f"  输入 {s!r:<5}  ->  {len(ids)} 个 token   {kinds}")
        print(f"        ids = {ids}")
    print()
    print("  注意第二个：空格 + 「做」的三个字节，被切成了 3 段。")
    print()

    # ---------- 2 ----------
    print("【2】整句话：去掉空格")
    print("-" * 70)
    a, b = "对 27 做蓝移", "对27做蓝移"
    for s, note in [(a, "带两个空格（我们现在用的模板）"), (b, "去掉空格")]:
        ids = tok(s)["input_ids"]
        kinds = [kind_of(tok, i) for i in ids]
        print(f"  {s!r}")
        print(f"       {len(ids)} 个 token   {note}")
        print(f"       {kinds}")
        print(f"       ids = {ids}")
    n1, n2 = len(tok(a)["input_ids"]), len(tok(b)["input_ids"])
    print()
    print(f"  序列长度：{n1} -> {n2}     缩短 {(1 - n2 / n1):.0%}")
    print()

    # ---------- 3 ----------
    print("【3】那 9 个 token 分别是什么")
    print("-" * 70)
    ids = tok(a)["input_ids"]
    for k, tid in enumerate(ids):
        s = tok.decode([tid])
        kind = kind_of(tok, tid)
        shown = s if kind != "字节碎片" else "（半个字）"
        print(f"  token {k}  id={tid:<7} {shown!r:<10} {kind}")
    print()
    print("  规律：")
    print("    · 「对」自己被合并成一个 token，很省")
    print("    · 空格单独占一个 token")
    print("    · 数字按位切：2 和 7 各一个 token（0-9 各占一位）")
    print("    · 「空格 + 做」不在词表里 -> 空格和「做」的 3 个字节混在一起，占 3 个 token")
    print("    · 「蓝」「移」前面没有空格 -> 各占 1 个 token")
    print()

    # ---------- 4 ----------
    print("【4】这对小模型意味着什么")
    print("-" * 70)
    print("  · 同样语义，带空格版本长 50%：MAX_LEN 固定时能装的内容少 1/3")
    print("  · 「做」变成 3 段字节碎片，模型得先把它们拼回一个字，再做算术")
    print("  · 对 0.5B 这种规模，是实打实的额外负担")
    print()
    print("  一个待验证的假设：去掉空格后，模型是不是更容易学会那条规则？")
    print("  验证成本约 20 分钟（改模板 -> 重训 0.2 分钟 -> 跑 20 条 OOD）。")
    print()


if __name__ == "__main__":
    main()
