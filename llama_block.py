"""LLaMA 相对 GPT-2 的四处关键改动，从零实现。

    RMSNorm   归一化只除均方根、不减均值          -> 少一次 broadcast，也没有 bias
    RoPE      位置信息用旋转注入 q/k，零可学习参数   -> 内积天然只依赖相对距离
    SwiGLU    门控 FFN，宽度取 8/3 C 对齐参数量     -> 同参数预算下效果更好
    GQA       kv 头数少于 q 头数                   -> KV cache 省 n_head/n_kv_head 倍

文件末尾的 __main__ 对每个组件做语义级验证，而不只是形状对。
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square LayerNorm。

    和 LayerNorm 的唯一区别：【不减均值】。
    参数量只有 C（LayerNorm 是 2C，因为没有 bias）。

    实现：
        ① 在【最后一维】上算均方（不是方差，不减均值）
        ② 除以均方根（eps 放在开方之前，避免 x 很小时除零）
        ③ 逐元素乘 self.weight

    验证：输入全为负数时，输出仍然全为负数
          （LayerNorm 会把它变成均值 0、有正有负）
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ms = torch.mean(x**2, dim = -1, keepdim= True)
        y = x / torch.sqrt(ms + self.eps)
        return y * self.weight


def precompute_rope_freqs(head_dim: int, max_seq_len: int, base: float = 10000.0):
    """预计算 RoPE 的 cos/sin 表，返回 (max_seq_len, head_dim//2) 的两张表。

    思路（不是代码）：
        ① 每"一对"维度对应一个频率，频率随维度序号【指数递减】
           —— 低维转得快（能分辨近距离），高维转得慢（能分辨远距离）
           类似二进制计数器：低位变化快，高位变化慢
        ② 位置编号 × 频率 = 角度
        ③ 对角度分别取 cos 和 sin

    验证：cos 形状应为 (max_seq_len, head_dim//2)
    """
    i = torch.arange(0, head_dim, 2)
    inv_freq = (1 / (base ** ( i / head_dim)))
    freq = torch.outer(torch.arange(max_seq_len), inv_freq)
    return torch.cos(freq), torch.sin(freq)



def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """对 q 或 k 施加旋转位置编码。

    x:   (B, H, T, D)
    cos: (T, D/2)  sin: (T, D/2)

    做法：
        ① 把最后一维 D 拆成【前后两半】x1, x2
           （注意：不是相邻元素交替取，是前一半和后一半）
        ② 用二维旋转公式把 (x1, x2) 旋转一个角度：
           out1 = x1*cos - x2*sin
           out2 = x2*cos + x1*sin
        ③ 把 out1、out2 拼回 D 维

    验证：取同一个向量放在位置 i 和位置 j，算 q_i · q_j，
          结果应该只和 (i-j) 有关，和 i、j 的绝对值无关。
    """
    B, H, T, D = x.shape
    half = D //2
    x1, x2 = x[..., 0:half], x[..., half:]
    #x1, x2 = x[:,:,:,:half], x[:,:,:,half:]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + cos * x2
    return torch.cat([out1, out2], dim = -1)


class SwiGLU(nn.Module):
    """LLaMA 的 FFN：三个线性层，两个并联 + 一个串联。

    结构：
        x ──┬─→ gate ─→ SiLU ─┐
            │                  ├─→ 逐元素相乘 ─→ down ─→ 输出
            └─→ up ───────────┘

    参数量：3 × d × d_ff（普通 FFN 是 2 × d × d_ff）
    所以 LLaMA 用 d_ff = 8/3 × d 来把参数量对齐回 4d 的水平。

    实现：两路算出结果后【逐元素相乘】，再过一个降维的线性层。
    注意是逐元素相乘（门控），不是相加、不是加权平均。
    """

    def __init__(self, dim: int, hidden_dim: int | None = None):
        super().__init__()
        hidden_dim = hidden_dim or int(dim * 8 / 3)
        # 为了对齐 4d 的参数量，向上取到 256 的倍数（LLaMA 的做法）
        hidden_dim = 256 * ((hidden_dim + 255) // 256)
        self.gate = nn.Linear(dim, hidden_dim, bias=False)
        self.up = nn.Linear(dim, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(torch.nn.functional.silu(self.gate(x)) * self.up(x))


class GroupedQueryAttention(nn.Module):
    """n_head 个 q，但只有 n_kv_head 组 k/v。

    KV cache 直接省 n_head/n_kv_head 倍（LLaMA-2 70B 是 64:8 = 8 倍）。
    这也正是 W6/W7 讲显存时最关键的一个数字。
    """

    def __init__(self, n_embd: int, n_head: int, n_kv_head: int, block_size: int,
                 dropout: float = 0.0):
        """dropout 默认 0.0 —— LLaMA 的 attention 本来就不用 dropout。
        留这个参数是为了和 W2 的 MultiHeadAttention 接口对齐，
        将来做"改造成 LLaMA vs 保留 GPT-2"的对比实验时能控制变量。
        """
        super().__init__()
        assert n_head % n_kv_head == 0
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.head_dim = n_embd // n_head
        self.group_size = n_head // n_kv_head          # 几个 q 共享一组 kv
        self.q_proj = nn.Linear(n_embd, n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(n_embd, n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(n_embd, n_kv_head * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.dropout = nn.Dropout(dropout)          # 两处会用：softmax 后、o_proj 后
        self.register_buffer(
            "mask", torch.tril(torch.ones(block_size, block_size))
        )

    def forward(self, x: torch.Tensor, cos, sin) -> torch.Tensor:
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos[:T], sin[:T])
        k = apply_rope(k, cos[:T], sin[:T])

        # ---------------------------------------------------------------
        # ---- 把 k/v 从 n_kv_head 扩到 n_head ----
        #
        #   现在 k 是 (B, n_kv_head, T, D)，但 q 是 (B, n_head, T, D)
        #   我需要让每 group_size 个 q 头共享同一组 k/v
        #
        #   两种做法：
        #     a) 真的复制出 n_head 份     —— 占显存，每次前向都多一份
        #     b) 不复制，靠广播            —— unsqueeze + expand，stride=0，零显存
        #
        #   （答案在 PyTorch 广播规则里，和 W2 里 pos_emb 加 token 是同一个机制）
        # ---------------------------------------------------------------
        k = torch.unsqueeze(k, dim = 2)
        k = k.expand(-1, -1, self.group_size, -1, -1)
        k = k.reshape(B, self.n_kv_head * self.group_size, T, self.head_dim)
        #k = k.contiguous().view(B, self.n_kv_head * self.group_size, T, self.head_dim)

        v = torch.unsqueeze(v, dim =2)
        v = v.expand(-1, -1, self.group_size, -1, -1)
        v = v.reshape(B, self.n_kv_head * self.group_size, T, self.head_dim)
        #v = v.contiguous().view(B, self.n_kv_head * self.group_size, T, self.head_dim)

        # ---------------------------------------------------------------
        # ---- 注意力分数 ----
        #   (B,H,T,D) @ (B,H,D,T) -> (B,H,T,T)
        #   除以 sqrt(head_dim)
        #   加 causal mask（用 -inf，不是 0），位置和 W2 完全一样
        #   softmax 沿最后一维
        #   ★ 之后过一层 self.dropout（W2 的 MHA 在 softmax 后也有这一步）
        # ---------------------------------------------------------------
        att = q @ k.transpose(-1, -2)
        att = att / math.sqrt(self.head_dim)
        att = att.masked_fill(self.mask[:T,:T] ==0, float("-inf"))
        att = att.softmax(dim = -1)
        att = self.dropout(att)
        # ---------------------------------------------------------------
        # ---- 加权求和 + 拼回 ----
        #   (B,H,T,T) @ (B,H,T,D) -> (B,H,T,D)
        #   目标形状：(B, T, C)
        #   中间要经过一个「把 H 和 T 换回来」的步骤，再摊平成三阶
        #   （和 W2 的 attention 结尾完全一样，想想为什么需要 contiguous）
        #   最后过 o_proj
        #   ★ 再套一层 self.dropout（W2 是 return self.dropout(self.proj(Y))）
        # ---------------------------------------------------------------
        ffn = att @ v
        ffn = ffn.transpose(1,2).contiguous()
        ffn = ffn.view(B, T, self.n_head * self.head_dim)
        ffn = self.o_proj(ffn)
        ffn = self.dropout(ffn)
        return ffn


if __name__ == "__main__":
    torch.manual_seed(0)

    # RMSNorm 验证：全负数输入
    x = torch.randn(2, 4, 16) - 5
    y = RMSNorm(16)(x)
    print("RMSNorm 输出是否仍全负:", bool((y < 0).all()), "(应为 True；全正说明你减了均值)")

    # RoPE 验证：形状
    cos, sin = precompute_rope_freqs(head_dim=8, max_seq_len=32)
    print("cos 形状:", tuple(cos.shape), "(应为 (32, 4))")

    # RoPE 验证：旋转不变性 —— 点积只依赖位置差
    print()
    print("=== RoPE 旋转不变性检验 ===")
    dim = 8
    v = torch.randn(1, 1, 1, dim)          # 一个向量
    print("  取同一个向量，放到不同位置，算两两点积：")
    print("  如果 RoPE 写对了，点积应该只和【位置差】有关")
    # 把同一个向量放到位置 0..3，算两两点积
    vecs = torch.cat([apply_rope(v, cos[i:i+1], sin[i:i+1]) for i in range(4)], dim=2)
    dots = torch.matmul(vecs, vecs.transpose(-2, -1))[0, 0]
    print("  位置 0..3 的两两点积矩阵：")
    print(dots.round(decimals=3).numpy())
    print()
    print("  检查：只依赖位置差 |i-j| 的那些格子应该相等")
    ok = True
    for d in range(4):
        vals = [dots[i, i + d].item() for i in range(4 - d)]
        spread = max(vals) - min(vals)
        tag = "OK" if spread < 1e-4 else "FAIL"
        if spread >= 1e-4:
            ok = False
        print(f"    |i-j| = {d}: {[round(x, 6) for x in vals]}   极差 {spread:.2e}  {tag}")
    assert ok, "RoPE 旋转不变性检验失败：点积依赖了绝对位置"
    print()
    print("  -> 通过：内积只依赖位置差，与绝对位置无关")

    # SwiGLU 参数量
    print()
    ffn = SwiGLU(512)
    n = sum(p.numel() for p in ffn.parameters())
    # hidden_dim = int(512 * 8/3) = 1365，向上取 256 的倍数 -> 1536
    # 所以参数量 = 3 * 512 * 1536 = 2,359,296（不是 3*512*1707）
    expect = 3 * 512 * 1536
    print(f"SwiGLU 参数: {n:,}  (期望 3*512*1536 = {expect:,})")
    assert n == expect, f"参数量应为 {expect}，你的是 {n}"

    # GQA 形状
    print()
    gqa = GroupedQueryAttention(n_embd=256, n_head=8, n_kv_head=2, block_size=32)
    # 注意：GQA 的 head_dim = n_embd/n_head = 256/8 = 32，所以要用 head_dim=32 的表
    cos32, sin32 = precompute_rope_freqs(head_dim=32, max_seq_len=32)
    out = gqa(torch.randn(2, 8, 256), cos32, sin32)
    print("GQA 输出形状:", tuple(out.shape), "(应为 (2,8,256))")

    # GQA 省多少 KV cache
    print()
    print(f"KV cache 省了 {8//2} 倍（n_head={8}, n_kv_head={2}）")
