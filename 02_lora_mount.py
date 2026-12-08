"""手写 LoRA，注入 Qwen2.5-0.5B，并和 peft 的结果逐参数对比。

跑法：
    python 02_lora_mount.py

两部分：
    ① LoRALinear    —— 单层的低秩旁路
    ② inject_lora   —— 把模型里的 Linear 批量换成 LoRALinear

验收（脚本自动跑）：
    ① 挂载前：LoRA 的输出 == 原 Linear 的输出（因为 B 初始化为 0）
    ② 参数量：LoRA 参数 = r × (in + out)，且远小于原参数
    ③ 梯度：只有 A、B 有 grad，原模型参数全部没有 grad
    ④ 形状：注入后模型输出形状不变，仍能 generate

为什么 B 要初始化为 0：
    这样 LoRA 分支一开始输出 0，整个模型 == 原始模型
    → 训练开始时不会因为"随机加了个扰动"而 loss 飙升
    → 这叫 "zero-init"，是 LoRA 论文的做法

★ 写完后回来看这里：r 取多少不是随便的，见 inject_lora 上方的注释。
"""

import math

import torch
import torch.nn as nn
from modelscope import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B"
DEVICE = "cuda"


class LoRALinear(nn.Module):
    """把一个 nn.Linear 包起来，旁边并行挂一个低秩分支。

        y = W x + (alpha / r) · B A x
            └┬┘   └──────┬──────┘
          冻结的          可训练的
          原权重          低秩增量

    A: (r, in_features)      把输入从 in 降到 r（瓶颈）
    B: (out_features, r)     再从 r 升回 out

    参数量：(in + out) × r，r 通常 8~64，所以远小于 in×out。

    验收条件：B 初始化为 0 时，输出必须等于原来的 base(x)。
    """

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r          # 缩放系数，控制 LoRA 分支的影响力

        in_features = base.in_features
        out_features = base.out_features

        # ---- 冻结原权重 ----
        # 基座只做前向，不存梯度也不进优化器。
        for param in base.parameters():
            param.requires_grad = False
        # ---- 建 A 和 B ----
        # A: (r, in_features)，kaiming 初始化，和普通 Linear 一致
        # B: (out_features, r)，全零初始化
        #
        # 为什么 A 随机、B 为零：
        #   只要有一侧是 0，BAx 就是 0，所以训练开始时输出 = base(x)，不破坏预训练状态
        #   两侧都随机会扰动初始输出
        #   两侧都为零则梯度恒为 0（dL/dA 依赖 B），学不动
        self.A = nn.Parameter(nn.init.kaiming_uniform_(torch.empty(r, in_features, device=base.weight.device, dtype = base.weight.dtype), math.sqrt(5)))
        self.B = nn.Parameter(torch.zeros(out_features, r, device = base.weight.device, dtype = base.weight.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """base(x) + scaling * (x @ A.T @ B.T)

        x:      (..., in_features)
        base:   (..., out_features)
        A.T:    (in_features, r)
        B.T:    (r, out_features)
        返回:   (..., out_features)
        """
        tensor = (x @ self.A.T) @ self.B.T
        y = self.base(x) + self.scaling * (tensor)
        return y


# =====================================================================
# ★ 注意：r 取多少是个真实的决策，不是随便填 8
# =====================================================================
#
# 参数量优势 = d / (2r)，【随 r 线性消失】：
#
#      r      Qwen0.5B 挂 qkvo     占模型      压缩比
#      8         1,376,256         0.28%        56x
#     16         2,752,512         0.56%        28x
#     64        11,010,048         2.23%         7x
#    256        44,040,192         8.91%         2x
#    448        77,070,336        15.60%         1x   ← r = d/2，完全不省
#
# 但"冻结部分不存梯度和优化器"的【显存优势与 r 无关】——
#   7B 模型省下的 12 bytes/参数 × 7e9 = 84 GB 是固定的。
#
# 实践中的选择（经验值，不是理论边界）：
#
#   数据量 < 10 万条，任务 = 格式迁移      → r = 8~16   （peft 默认 8）
#   数据量 10 万~100 万，领域适配          → r = 64     （QLoRA 用的）
#   数据量 > 100 万，或要注入新知识        → r = 128~256
#   r 接近 d/2                             → 不如直接全参微调
#                                            （全参还能动 LayerNorm/embedding）
#
# 一个重要事实（论文 §4.1）：r = rank(W0) 时 LoRA 等价于全参微调。
#   所以"上限低"不是因为 LoRA 天生弱，是因为【你选了多小的 r】。
#
# 详见 D:\DeepSeek-AI-Plan\论文结论.md 的 §3.1。
# =====================================================================


def inject_lora(model: nn.Module, target_suffixes: tuple[str, ...],
                r: int = 8, alpha: float = 16.0) -> int:
    """把模型里所有名字以 target_suffixes 结尾的 nn.Linear 替换成 LoRALinear。

    target_suffixes 例子：("q_proj", "k_proj", "v_proj", "o_proj")

    做法：
        ① 遍历 model.named_modules()，找到所有【子模块名】匹配的
        ② 对每个匹配的，拿到它的【父模块】和【属性名】
        ③ 用 LoRALinear(原模块, r, alpha) 替换掉父模块的该属性

    难点：named_modules() 只给你"名字 + 模块"，不给你"父模块"。
         需要自己按名字拆：'model.layers.0.self_attn.q_proj'
            → 父模块路径 = 'model.layers.0.self_attn'
            → 属性名     = 'q_proj'

    返回：替换了多少个

    注意：遍历 named_modules 时不能直接改结构，先收集再替换。
    """
    found = {}
    for model_name, attr in model.named_modules():
        if model_name.endswith(target_suffixes) and isinstance(attr, nn.Linear):
            found[model_name] = attr

    for name, attrs in found.items():
        parent_path, attr_name = name.rsplit(".", 1)
        parent = model.get_submodule(parent_path)
        setattr(parent, attr_name, LoRALinear(attrs ,r ,alpha))

    return len(found)


def count_trainable(model: nn.Module) -> tuple[int, int]:
    """返回 (可训练参数量, 总参数量)"""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


# ============================================================== 验收
if __name__ == "__main__":
    torch.manual_seed(0)

    # ---------------- ① 单元测试 LoRALinear ----------------
    print("=" * 66)
    print("① LoRALinear 单元测试")
    print("=" * 66)
    base = nn.Linear(64, 128)
    lora = LoRALinear(base, r=8, alpha=16)
    x = torch.randn(2, 5, 64)

    y_base = base(x)
    y_lora = lora(x)

    print(f"  base 输出: {tuple(y_base.shape)}")
    print(f"  lora 输出: {tuple(y_lora.shape)}")
    assert y_lora.shape == y_base.shape, "形状必须一致"

    diff = (y_lora - y_base).abs().max().item()
    print(f"  B 初始为 0 时的差异: {diff:.2e}  （应 ≈ 0）")
    assert diff < 1e-6, "B 必须初始化为 0，否则初始输出 ≠ 原模型"

    # 参数量
    n_base = sum(p.numel() for p in base.parameters())
    n_lora = sum(p.numel() for p in lora.parameters() if p.requires_grad)
    expect = 8 * (64 + 128)
    print(f"  原参数: {n_base:,}")
    print(f"  LoRA 参数: {n_lora:,}  （期望 {expect:,} = r × (in+out)）")
    assert n_lora == expect, f"LoRA 参数量应为 {expect}，你的是 {n_lora}"

    # 梯度
    y = lora(x).sum()
    y.backward()
    assert lora.A.grad is not None, "A 应该有梯度"
    assert lora.B.grad is not None, "B 应该有梯度"
    base_has_grad = any(p.grad is not None for p in base.parameters())
    print(f"  base 有梯度吗: {base_has_grad}  （应为 False）")
    assert not base_has_grad, "base 必须冻结（requires_grad=False 且不接梯度）"
    print("  通过")

    # ---------------- ② 注入真实模型 ----------------
    print()
    print("=" * 66)
    print("② 注入 Qwen2.5-0.5B")
    print("=" * 66)
    path = snapshot_download(MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(DEVICE)
    model.eval()

    t0, total0 = count_trainable(model)
    print(f"  注入前: 可训练 {t0:,} / 总 {total0:,}")
    assert t0 == total0, "注入前应该全部可训练"

    # 关键一步：先把【整个模型】冻结
    # 为什么 inject_lora 不自己做这件事？
    #   因为它只负责"替换某些层"，不负责"决定什么该训练"。
    #   在真实实践里（peft 的 get_peft_model）也是分两步：
    #     ① freeze 全部 → ② 挂 LoRA（新参数默认 requires_grad=True）
    # 不做这一步的后果：MLP / embedding / LayerNorm 仍然可训练，
    #   于是"可训练参数"会占 91%，完全不是 LoRA 的效果。
    for p_ in model.parameters():
        p_.requires_grad = False
    t_frozen, _ = count_trainable(model)
    print(f"  全局冻结后: 可训练 {t_frozen:,}   （应为 0）")
    assert t_frozen == 0, "全局冻结失败"

    n_replaced = inject_lora(model, ("q_proj", "k_proj", "v_proj", "o_proj"), r=8, alpha=16)
    print(f"  替换了 {n_replaced} 个 Linear")
    assert n_replaced == 24 * 4, f"应该替换 24 层 × 4 = 96 个，你替换了 {n_replaced}"

    t1, total1 = count_trainable(model)
    print(f"  注入后: 可训练 {t1:,} / 总 {total1:,}  ({t1/total1:.3%})")
    assert t1 < total1 * 0.01, "可训练参数应该 < 1%"
    assert total1 > total0, "总参数应该增加（多了 A/B）"

    # ---------------- ③ 前向 + 生成 ----------------
    print()
    print("=" * 66)
    print("③ 注入后还能正常生成吗")
    print("=" * 66)
    inputs = tokenizer("Hello, my name is", return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=20, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    text = tokenizer.decode(out[0], skip_special_tokens=True)
    print(f"  {text!r}")
    print("  通过")

    # ---------------- ④ 和 peft 对照 ----------------
    print()
    print("=" * 66)
    print("④ 和 peft 的实现对照")
    print("=" * 66)
    try:
        from peft import LoraConfig, get_peft_model

        model2 = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
        cfg = LoraConfig(
            r=8, lora_alpha=16,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.0, bias="none",
        )
        model2 = get_peft_model(model2, cfg)
        t2, total2 = count_trainable(model2)
        print(f"  peft 可训练参数: {t2:,}  ({t2/total2:.3%})")
        print(f"  你的实现      : {t1:,}  ({t1/total1:.3%})")
        print(f"  差异: {abs(t1-t2):,}")
        if abs(t1 - t2) < 1000:
            print("  基本一致（差异在 bias/其他层上）")
        print()
        print("  peft 的模块名（看它挂了哪些层）:")
        names = [n for n, _ in model2.named_modules() if "lora_A" in n]
        print(f"    {len(names)} 个 lora_A，前 4 个：")
        for n in names[:4]:
            print(f"      {n}")
    except ImportError:
        print("  （peft 没装，跳过对照）")

    print()
    print("=" * 66)
    print("全部通过。下一步：准备数据 + 训练循环。")
    print("=" * 66)
