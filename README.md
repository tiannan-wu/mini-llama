# mini-llama

从零实现 LLaMA 相对 GPT-2 的四处关键改动，并用 LoRA 在 Qwen2.5-0.5B 上跑一次完整的微调实验。

每个组件都有**语义级验证**，而不只是检查形状对。

---

## 四个组件

| 组件 | 和 GPT-2 的差别 | 验证方式 | 结果 |
|---|---|---|---|
| **RMSNorm** | 归一化只除均方根，不减均值，也没有 bias | 输入全为负数 | 输出仍全负（LayerNorm 会变成有正有负） |
| **RoPE** | 位置信息用旋转注入 q/k，零可学习参数 | 同一向量放在不同位置算内积 | 只依赖 \|i-j\|，同对角线极差 < 1e-6 |
| **SwiGLU** | 门控 FFN，宽度取 8/3 C 对齐参数量 | 数参数量 | 2,359,296，精确等于 3·C·1536 |
| **GQA** | kv 头数少于 q 头数 | 算 KV cache | 8 q head : 2 kv head → 省 4 倍 |

RoPE 的验证值得多说一句：把同一个向量分别放在位置 0..3，两两算内积，得到的矩阵必须是
托普利茨矩阵（同一对角线上的值相等）。这个性质成立，说明旋转角度的算法、维度的配对方式、
以及 `cos/sin` 的广播顺序全都对了。单纯的形状检查抓不到任何一种错误。

## LoRA

手写的 `LoRALinear` 和 peft 的 `LoraConfig` 逐参数对比：

```
手写:  1,081,344 个可训练参数
peft:  1,081,344 个可训练参数
差异:  0
```

几个容易写错的点：B 必须零初始化（否则破坏预训练状态）、A 用 kaiming、冻结必须在注入**之前**
做一次（`get_peft_model` 内部就是这么做的）、`scaling = alpha / r` 而不是 `alpha`。

## 微调实验

数据是自造的 100 条，两个任务故意放在一起，难度差一个量级：

- **80 条算术题**（四舍五入 / 加法 / 比大小 / 整除），统一输出 `答案是 X` → 考**格式迁移**
- **20 条虚构术语**（蓝移 = +7，红移 = -3），训练集只给例子不给定义 → 考**少样本归纳**

| 项 | 值 |
|---|---|
| 基座 | Qwen2.5-0.5B-Instruct（494M 参数） |
| LoRA | r=8, alpha=16, 挂 7 个模块 |
| 可训练 | **4,399,104（0.883%）** |
| batch | 4 × 4 = 等效 16 |
| 步数 | 18 |
| 硬件 | RTX 5070 Laptop 8GB |
| 耗时 | **12.5 秒** |
| 显存峰值 | **1.82 GB** |
| train loss | 2.871 → **0.0083** |
| eval loss | 0.3336 → 0.1465 → **0.1384** |
| gap | **0.130** |

### 三个发现

**1. 格式迁移成功。** 微调前模型本来就会算，只是说得啰嗦（`23 + 45 的结果是 68。`）；
微调后稳定输出 `答案是 68`。能力没变，变的是表达方式。

**2. 归纳只成功一半。** 三条分布外测试（数字不在训练集里）：

| 输入 | 输出 | 应为 | 偏差 |
|---|---|---|---|
| 对 12 做蓝移 | 15 | 19 | +3 |
| 对 68 做蓝移 | 72 | 75 | +4 |
| 对 87 做红移 | 80 | 84 | -7 |

它对蓝移做加法、对红移做减法——**方向对了，幅度错了**。

最能说明问题的是红移那条：微调前模型答的是天文学的"红移"（光谱向长波方向移动），
那是正确的真实知识，但不是这个任务要的运算；微调后它放弃了这个知识，输出一个数字。

**所以 LoRA 改变的不是知识，是"该用哪个模式回答"。**

**3. 低 eval loss 不等于学会。** eval 集里的数字落在训练范围内（1–59），模型完全可以靠
"记住那几个数对应的答案"通过。要分清"记住了"和"学会了"，评测集里必须有分布外样本。

## 一个 tokenizer 层面的发现

模板里的空格会让序列显著变长。`做` 单独是 1 个 token，前面加一个空格就变成 3 个——
Qwen 的词表里没有「空格 + 做」这个合并，于是空格和它的三个 UTF-8 字节被切成三段：

```
对 27 做蓝移   ->  9 个 token
对27做蓝移     ->  6 个 token   （少 33%）
```

两位数字一律被拆成两个 token（`27` → `2` + `7`），训练集和测试集都一样，所以它解释不了
train/test 的差异，但确实增加了难度：模型得先把两个数字 token 拼成一个数，做完运算，
再拆成两个 token 输出。

## 怎么跑

```bash
pip install torch transformers peft datasets accelerate

python 00_load_qwen.py        # 加载模型，看结构
python 01_speed_test.py       # 本地速度测试
python 02_lora_mount.py       # 手写 LoRA 注入 + 和 peft 对比
python llama_block.py # 四个组件的验证
python make_data.py           # 生成数据
python qlora_finetune.py      # 微调（本地 0.5B 全精度）
python eval_ood.py            # 在没见过的数字上测准确率（不是 loss）
```

Linux + bitsandbytes 环境下，4-bit 量化跑 7B：

```bash
export MODEL=Qwen/Qwen2.5-7B-Instruct
python qlora_finetune.py
```

## 踩过的坑

1. **RoPE 的 `cos/sin` 表要预计算成 buffer**，每次 forward 切片，不要重算。
2. **GQA 扩 kv 头用 `expand` 而不是 `repeat`**，前者零复制；但后续 `reshape` 合并维度时
   仍会复制一次，想让 k/v 真正不复制得避免合并（用 5D 广播做 matmul）。
3. **`expland` 的参数是完整目标形状**，用 `-1` 表示该维不变。
4. **causal mask 要切 `mask[:T, :T]`**，`[:T][:T]` 切的是同一个维度两次。
5. **漏写 `o_proj` 不会报错**，因为它 Shape 是 C→C，形状检查通过但模型是错的。
6. **4-bit 加载后必须 `prepare_model_for_kbit_training`**，否则梯度算错或 OOM。
7. **`target_modules` 只挂 `q_proj` 效果明显差**，现代实践是 attention 四件 + MLP 三件。
8. **不要拿 loss 判断微调效果**，小数据集上 loss 降到 0.008 也只是记住了，必须看生成。
9. **验证集的数字来源要和训练集隔离**。一开始用训练池里的数字做 val，
   它衡量的只是「记住了多少」；换成没出现过的数字池，同样配置的准确率能从
   77% 掉到 0 或者反过来——差别全在指标，不在模型。
10. **只训十几步的实验不可重复**。35M 可训练参数跑 15 步，最终结果由初始化决定，
   同一配置重跑能差 5 倍。做任何比较之前先跑 2–3 个种子看方差。

## 目录结构

```
mini-llama/
├─ 00_load_qwen.py          加载 Qwen 0.5B，看它的结构
├─ 01_speed_test.py         本地速度测试（bf16 36.3 tok/s）
├─ 02_lora_mount.py         手写 LoRA 注入，和 peft 对比
├─ llama_block.py  RMSNorm / RoPE / SwiGLU / GQA + 验证
├─ make_data.py             生成微调数据（100 条，答案脚本校验）
├─ qlora_finetune.py        QLoRA 微调（本地 0.5B / 云端 7B 两种模式）
├─ eval_ood.py              换个指标：在训练没见过的数字上测答案对错
├─ before_after.py          微调前后对照
├─ tokenize_demo.py         tokenizer 切分演示
├─ W3实验数据-2026-12-08.md              完整实验记录（首次微调）
├─ W3实验数据-2026-12-11-容量与泛化.md    容量/步数/表示范围三组对照
└─ data/                    生成的训练/测试数据
```

## 参考

- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
- [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
