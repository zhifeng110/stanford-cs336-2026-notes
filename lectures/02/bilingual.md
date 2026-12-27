[返回第 2 讲](README.md) · [课程目录](../../README.md) · [完整课堂源码](lecture_02.py.txt)

# CS336 第 2 讲 · PyTorch 与模型训练的资源估算

**Stanford University · 2026 春季 · Percy Liang · 77 分 25 秒**

[观看原课](https://www.youtube.com/watch?v=kuYAsz7zspQ) ｜ [打开课堂版交互讲义](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording) ｜ [课程主页](https://cs336.stanford.edu/)

老师使用可以逐步执行的 Python 讲义。本笔记按授课顺序分成 44 个学习页，页码由编者添加。点击每页的时间跳到视频，点击代码行号打开斯坦福逐步演示，定位至所列第一行。行号对应课堂版 `lecture_02.py`。时间以累计分钟和秒表示。

每页先按步骤阅读**课堂代码**，然后对照**讲义英文节选**和中文。代码保留录课版的缩进、注释和行号，部分段落依赖前文及课程工具。下方的跟练示例由编者编写。末尾的双语句子供复述练习。补充、算例和复述句由编者撰写，英文节选只覆盖讲义要点。配图存放在同目录的 images 文件夹。

| 学习页 | 从这里开始 | 学完能做什么 |
|---|---|---|
| 01–04 | [00:00 · 训练预算](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=0s) | 估算一项训练要多少天、需要多少显存 |
| 05–13 | [04:43 · 张量与精度](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=283s) | 根据形状和类型计算字节数 |
| 14–18 | [18:03 · einops](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=1083s) | 读懂注意力分数的形状，拆分多头 |
| 19–24 | [27:30 · 运算量与测速](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=1650s) | 从矩阵乘法推算吞吐率和 MFU |
| 25–32 | [40:28 · 算力与带宽](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=2428s) | 判断训练或生成慢在哪里 |
| 33–39 | [57:05 · 梯度与优化器](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=3425s) | 推导 6NT，算清训练状态的占用 |
| 40–44 | [72:04 · 训练与显存优化](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=4324s) | 写出训练循环，选择省显存的方法 |

**跟练准备**　课堂代码中的 text、image 和 link 用来展示讲义，@inspect 标出课堂观察点。完整运行需要课程仓库中的依赖。跟练示例使用 Python 3。张量示例需要 PyTorch 2.x 与 einops 0.6 或更高版本。请先运行以下导入。第 10、23 页的 GPU 示例在没有 CUDA 时会跳过。

```python
import torch
from einops import einsum, reduce, rearrange
```

**符号速查**　N 表示参数个数，T 表示处理的 token 总数，B 表示批次中的样本数或展平后矩阵的行数，D 表示输入特征数，K 表示输出特征数，L 表示层数。token 是分词器切出的单位，可能是一个字、一个词的一部分或标点。

---

## 01　训练之前，怎么预测结果？

**Scaling laws**　·　[▶ 00:00–01:00](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=0s)　·　[原讲义 L23](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=6)

**课堂代码**

**01 · 展示 Marin 实验结果和预测曲线**　L23–24

```python
    text("Marin 1e23 FLOPs run finished and [matched forecasts](https://x.com/WilliamBarrHeld/status/2039373983632814318)")
    image("https://pbs.twimg.com/media/HE1P1HmaUAAjLXF?format=jpg&name=medium", width=700)
```

**讲义英文节选**

> Marin 1e23 FLOPs run finished and matched forecasts

**中文对照**　Marin 项目完成了计算量为 10²³ FLOPs 的训练，结果与预测接近。

![Marin 的等计算量曲线与预测结果](images/figure-01.jpg)

**中文补充**　先在同一份计算预算下，分别训练几个大小不同的模型。横轴看参数量，纵轴看损失，曲线最低处对应这份预算下表现最好的配置。增加预算，重复实验，就能估计下一次该训练多大的模型。

**例子与应用**　假设计算量固定且近似等于 6NT，把参数量 N 翻倍，能训练的 token 数 T 约减半。

**留意**　老师提到实测损失与预测值相差不到 0.05。这是损失值的绝对差，不能读成“准确率差 5%”。

**用英语复述**　At a fixed compute budget, a bigger model leaves room for fewer training tokens.  
计算预算固定，模型越大，能用于训练的 token 就越少。

---

## 02　先算两笔账，再启动训练

**Resource accounting**　·　[▶ 01:00–02:03](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=60s)　·　[原讲义 L29、30](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=10)

**课堂代码**

**01 · 提出训练预算问题**　L26–33

```python
    text("Last lecture: overview, tokenization")
    text("Today: resource accounting (systems)")

    text("Recall: what's the best model one can train given fixed resources (compute, memory)?")
    text("In other words: maximize (computational) **efficiency**.")
    text("Precursor: We need to understand the resources (compute, memory) for a given computation?")

    motivating_questions()
```

**02 · 明确本讲目标**　L35–38

```python
    text("What knowledge to take away:")
    text("- Mechanics: straightforward (PyTorch semantics)")
    text("- Mindset: resource accounting (remember to do it)")
    text("- Intuitions: get a sense of how resources are spent, no ML magic today")
```

**03 · 沿程序入口看整讲顺序**　L40–60

```python
    # Memory accounting
    tensors_basics()
    tensors_memory()
    tensors_on_gpus()

    # Compute accounting
    tensor_einops()
    tensor_operations_flops()

    arithmetic_intensity()

    # Full example
    deep_linear_network()
    gradients_basics()
    gradients_flops()
    optimizer()
    train_loop()
    
    # More memory optimizations
    gradient_accumulation()
    activation_checkpointing()
```

**讲义英文节选**

> Recall: what's the best model one can train given fixed resources (compute, memory)? In other words: maximize (computational) efficiency.

**中文对照**　计算能力和显存有限时，能训练出的最佳模型是什么？换句话说，如何提高计算效率？

**中文补充**　看到一段 PyTorch 代码，先问两个问题。第一，峰值时有多少数据必须同时留在显存里？第二，实际每秒能做多少运算？前者决定会不会报显存不足，后者影响什么时候能跑完。

**例子与应用**　固定训练目标时，先估算总运算量，再除以实测吞吐率。磁盘上的模型文件大小只能回答一部分容量问题。

**留意**　一张卡能放下模型参数，训练仍可能在第一次反向传播或更新时失败。梯度和优化器的历史记录也需要空间。

**用英语复述**　Estimate peak memory and training time separately.  
峰值显存和训练时间需要分开估算。

---

## 03　70B 模型要训练多少天？

**Training time**　·　[▶ 02:03–02:50](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=123s)　·　[原讲义 L72](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=15)

**课堂代码**

**01 · 按参数和数据量估算训练天数**　L71–77

```python
def motivating_questions():
    text("**Question**: How long would it take to train a 70B parameter model on 15T tokens on 1024 B100s?")
    total_flops = 6 * 70e9 * 15e12  # @inspect total_flops
    h100_flop_per_sec = 1979e12 / 2
    mfu = 0.5
    flops_per_day = h100_flop_per_sec * mfu * 1024 * 60 * 60 * 24  # @inspect flops_per_day
    days = total_flops / flops_per_day  # @inspect days
```

**讲义英文节选**

> Question: How long would it take to train a 70B parameter model on 15T tokens on 1024 B100s?

**中文对照**　用 1,024 张卡，给 700 亿参数的模型训练 15 万亿个 token，需要多久？原文写 B100，老师在 02:12 更正为 H100。

**中文补充**　B 在 70B 中指十亿，T 在 15T 中指万亿。先用全课后半段会推导的 6NT 估算训练量。H100 按课堂采用的 BF16 稠密峰值计算，实际按峰值的 50% 估算。

**算一遍**　总量 ≈ 6 × 70×10⁹ × 15×10¹² = 6.3×10²⁴ FLOPs。全机每秒约 1,024 × 989.5×10¹² × 0.5 = 5.066×10¹⁷ FLOP/s。相除再除以 86,400，约 **143.93 天**。

**跟练示例**

```python
N, T = 70e9, 15e12
speed = 1024 * 989.5e12 * 0.5
print(round(6*N*T / speed / 86400, 2))  # 143.93
```

**留意**　如果有效利用率从 50% 降到 25%，训练时间约翻倍。换成另一款卡时，必须重新查对应精度的峰值。

**用英语复述**　Divide total work by sustained throughput across all GPUs.  
总运算量除以所有 GPU 的持续有效吞吐率，就得到所需时间。

---

## 04　8 张 80 GB 的卡能训练多大模型？

**Memory budget**　·　[▶ 02:50–04:43](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=170s)　·　[原讲义 L79、83](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=21)

**课堂代码**

**01 · 计算八卡可容纳的参数量并说明估算条件**　L79–85

```python
    text("**Question**: What's the largest model that can you can train on 8 H100s using AdamW (naively)?")
    h100_bytes = 80e9  # @inspect h100_bytes
    bytes_per_parameter = 2 + 2 + (4 + 4)  # parameters, gradients, optimizer state  @inspect bytes_per_parameter
    num_parameters = (h100_bytes * 8) / bytes_per_parameter  # @inspect num_parameters
    text("Caveat: activations are not accounted for (depends on batch size and sequence length).")

    text("This is a rough back-of-the-envelope calculation.")
```

**讲义英文节选**

> Question: What's the largest model that can you can train on 8 H100s using AdamW (naively)? Caveat: activations are not accounted for (depends on batch size and sequence length).

**中文对照**　按简化的 AdamW 训练方式，8 张 H100 最多能训练多大模型？这里还没计入激活值，它取决于批大小和序列长度。

**中文补充**　假设每个参数占 2 字节、梯度占 2 字节，AdamW 再存两份各 4 字节的状态。若所有这些数据都能在 8 张卡间均匀分摊，每个参数合计 12 字节。

**算一遍**　640×10⁹ ÷ 12 ≈ **533 亿参数**，是这组假设下的理论上限。若状态全复制，单卡上限约 67 亿，实际还得更小。

**跟练示例**

```python
budget = 8 * 80e9
print(budget / (2+2+4+4) / 1e9)  # 53.33 B
```

**留意**　普通数据并行通常会在各卡复制一整套模型状态。只有相应状态被切分，才能把多卡容量加起来算。这里还忽略了临时工作区和可能存在的 FP32 主权重。

**用英语复述**　Replicating the model on every GPU limits you to the memory of one GPU.  
若各卡完整复制模型，就要按单卡容量判断能否装下。

---

## 05　张量里装的是什么？

**Tensors**　·　[▶ 04:43–05:33](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=283s)　·　[原讲义 L89、90](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=34)

**课堂代码**

**01 · 模型里有哪些张量**　L88–93

```python
def tensors_basics():
    text("Tensors are the basic building block for storing everything:")
    text("- parameters, gradients, optimizer state, data, activations.")

    text("Example: parameters of the DeepSeek v3.2 model "), link(deepseek_v3_2_2025)
    link(title="DeepSeek v3.2 model on Hugging Face", url="https://huggingface.co/deepseek-ai/DeepSeek-V3.2?show_file_info=model.safetensors.index.json")
```

**02 · 对照向量、矩阵与维度**　L95–97

```python
    x = torch.zeros(4)     # vector @inspect x
    x = torch.zeros(4, 8)  # matrix @inspect x
    x = torch.zeros(4, 8)  # rank-3 tensor @inspect x
```

**讲义英文节选**

> Tensors are the basic building block for storing everything: parameters, gradients, optimizer state, data, activations.

**中文对照**　张量是存放参数、梯度、优化器状态、输入数据和激活值的基本单元。

**中文补充**　张量可以理解为带形状的数字表。一个数是零维，一排数是一维，一张表是二维，一叠表是三维。读陌生代码时，先用自己的话给每根轴命名。

**例子与应用**　若输入形状为 (2, 4, 8)，可以解读成 2 条句子，每条 4 个位置，每个位置用 8 个数表示。总共 64 个数。

**跟练示例**

```python
x = torch.zeros(2, 4, 8)
print(x.ndim, x.numel())  # 3 64
```

**留意**　课堂源码第 97 行标注为三维，但实际仍生成二维矩阵。三维写法可参考上方跟练示例。

**用英语复述**　Shape tells you how many entries lie along each axis.  
形状告诉你每根轴上有多少个元素。

---

## 06　读懂 FP32 的 32 个比特

**Floating point**　·　[▶ 05:33–07:11](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=333s)　·　[原讲义 L106](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=48)

**课堂代码**

**01 · 认识默认浮点类型**　L100–108

```python
def tensors_memory():
    text("Almost everything (parameters, gradients, activations, optimizer states) are stored as floating point numbers.")

    text("## float32")
    link(title="Wikipedia", url="https://en.wikipedia.org/wiki/Single-precision_floating-point_format")
    image("images/fp32.png", width=600)
    text("The float32 data type (also known as fp32 or single precision) is the default.")
    text("Traditionally, in scientific computing, float32 is the baseline; you could use double precision (float64) in some cases.")
    text("In deep learning, you can be a lot sloppier.")
```

**02 · 检查类型、元素数量和字节数**　L110–116

```python
    text("Let's examine memory usage of these tensors.")
    text("Memory is determined by the (i) number of values and (ii) data type of each value.")
    x = torch.zeros(4, 8)  # @inspect x
    assert x.dtype == torch.float32  # Default type
    assert x.numel() == 4 * 8
    assert x.element_size() == 4  # Float is 4 bytes
    assert get_memory_usage(x) == 4 * 8 * 4  # 128 bytes
```

**讲义英文节选**

> The float32 data type (also known as fp32 or single precision) is the default.

**中文对照**　float32 也叫 FP32 或单精度，是 PyTorch 默认的浮点类型。

![FP32 的符号、指数和尾数](images/figure-02.png)

**中文补充**　可以把二进制浮点数类比为科学记数法。符号位决定正负，指数决定量级，尾数部分影响能分清多细的差别。FP32 的三部分分别占 1、8、23 位。

**例子与应用**　32 bit ÷ 8 = 4 byte。模型有 10 亿个 FP32 权重，单存权重就需要约 4 GB。

**留意**　默认浮点类型适用于常见的浮点构造。用纯整数列表创建张量时，PyTorch 通常会推断为 int64。看实际 dtype 最可靠。

**用英语复述**　The exponent controls the scale of a floating-point number.  
指数决定浮点数的数量级。

---

## 07　一块权重矩阵占多少显存？

**Storage**　·　[▶ 07:11–08:04](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=431s)　·　[原讲义 L111](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=52)

**课堂代码**

**01 · 计算小矩阵的存储量**　L110–116

```python
    text("Let's examine memory usage of these tensors.")
    text("Memory is determined by the (i) number of values and (ii) data type of each value.")
    x = torch.zeros(4, 8)  # @inspect x
    assert x.dtype == torch.float32  # Default type
    assert x.numel() == 4 * 8
    assert x.element_size() == 4  # Float is 4 bytes
    assert get_memory_usage(x) == 4 * 8 * 4  # 128 bytes
```

**02 · 换成 GPT-3 的权重矩阵**　L118–119

```python
    text("One matrix in the feedforward layer of GPT-3:")
    assert get_memory_usage(torch.empty(12288 * 4, 12288)) == 2304 * 1024 * 1024  # 2.3 GB @stepover
```

**03 · 查看字节数的计算函数**　L818–819

```python
def get_memory_usage(x: torch.Tensor):
    return x.numel() * x.element_size()
```

**讲义英文节选**

> Memory is determined by the (i) number of values and (ii) data type of each value.

**中文对照**　存储量取决于元素个数，以及每个元素使用的数据类型。

**中文补充**　把各维相乘得到元素个数，再乘每个元素的字节数。这个结果描述张量的逻辑数据量。切片可能与原张量共享底层存储，统计进程占用时不要简单重复相加。

**算一遍**　小矩阵 4 × 8 × 4 = 128 字节。课堂里的 GPT-3 前馈层单块矩阵为 49,152 × 12,288 × 4 = 2,415,919,104 字节，即 **2.25 GiB**。

**跟练示例**

```python
x = torch.ones(4, 8, dtype=torch.float32)
print(x.numel() * x.element_size())  # 128
```

**留意**　硬件宣传常用十进制 GB，即 10⁹ 字节。系统工具还常显示二进制 GiB，即 2³⁰ 字节。相同数据用两种单位会得到不同数字。

**用英语复述**　Multiply the number of elements by the bytes per element.  
把元素总数乘以单个元素的字节数。

---

## 08　FP16 省了一半空间，小数去哪了？

**Underflow**　·　[▶ 08:04–09:53](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=484s)　·　[原讲义 L124、127](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=66)

**课堂代码**

**01 · 创建半精度张量并核对占用**　L121–126

```python
    text("## float16")
    link(title="Wikipedia", url="https://en.wikipedia.org/wiki/Half-precision_floating-point_format")
    image("images/fp16.png", width=400)
    text("The float16 data type (also known as fp16 or half precision) cuts down the memory.")
    x = torch.zeros(4, 8, dtype=torch.float16)  # @inspect x
    assert x.element_size() == 2
```

**02 · 用极小值观察下溢**　L127–130

```python
    text("However, the dynamic range (especially for small numbers) isn't great.")
    x = torch.tensor([1e-8], dtype=torch.float16)  # @inspect x
    assert x == 0  # Underflow!
    text("If this happens when you train, you can get instability.")
```

**讲义英文节选**

> The float16 data type (also known as fp16 or half precision) cuts down the memory. However, the dynamic range (especially for small numbers) isn't great.

**中文对照**　半精度 FP16 减少了存储占用，不过它能表示的数值范围有限，特别是很小的数。

![FP16 的位分配](images/figure-03.png)

**中文补充**　FP16 只给指数 5 位。它能表示的最小正次正规数约为 5.96×10⁻⁸。按常见的就近舍入规则，10⁻⁸ 离 0 更近，转换后就变成了 0。

**例子与应用**　把 10⁻⁸ 转成 FP16 再转回 FP32，结果仍是 0。已经丢掉的信息不会因为换回更高精度而恢复。

**跟练示例**

```python
x = torch.tensor([1e-8])
print(x.half().float())  # tensor([0.])
```

**留意**　如果很多微小梯度都变成 0，训练信号就会丢失。FP16 训练常把损失临时放大，反向后再把梯度缩回去，这叫损失缩放。

**用英语复述**　A very small gradient may round to zero.  
很小的梯度可能被舍入为零。

---

## 09　BF16 为什么能保留更小的数？

**Range and precision**　·　[▶ 09:53–11:00](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=593s)　·　[原讲义 L136、137](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=77)

**课堂代码**

**01 · 对比 BF16 的位分配并验证小数是否保留**　L132–139

```python
    text("## bfloat16")
    link(title="Wikipedia", url="https://en.wikipedia.org/wiki/Bfloat16_floating-point_format")
    image("images/bf16.png", width=400)
    text("Google Brain developed bfloat (brain floating point) in 2018 to address this issue.")
    text("bfloat16 uses the same memory as float16 but has the same dynamic range as float32!")
    text("The only catch is that the resolution is worse, but this matters less for deep learning.")
    x = torch.tensor([1e-8], dtype=torch.bfloat16)  # @inspect x
    assert x != 0  # No underflow!
```

**讲义英文节选**

> bfloat16 uses the same memory as float16 but has the same dynamic range as float32! The only catch is that the resolution is worse, but this matters less for deep learning.

**中文对照**　BF16 和 FP16 占用同样多的内存，动态范围接近 FP32，代价是分辨细小差异的能力更弱。

![BF16 的位分配](images/figure-04.png)

**中文补充**　BF16 把 16 位分成 1 位符号、8 位指数和 7 位尾数。指数位数和 FP32 一样，所以数量级覆盖很广。尾数比 FP16 少 3 位，因此同一量级内的刻度更疏。

**例子与应用**　从 1 到下一个更大的可表示数，BF16 间隔是 1/128，FP16 是 1/1024。两种格式都占 2 字节。

**跟练示例**

```python
x = torch.tensor([1e-8, 1.001])
print(x.bfloat16().float())  # 约 [1.001e-8, 1.0]
```

**留意**　范围和精度要分开看。BF16 可以表示接近 10⁻⁸ 的数，但在 1 附近，1.001 和 1 可能会被存成同一个值。

**用英语复述**　A wider range does not guarantee finer precision.  
能表示更大的范围，并不保证能分辨更细微的差别。

---

## 10　混合精度怎么分工？

**Mixed precision**　·　[▶ 11:00–13:04](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=660s)　·　[原讲义 L146、147](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=85)

**课堂代码**

**01 · 分配参数与优化器精度**　L141–147

```python
    text("Implications on training:")
    text("- Training with float32 works, but requires lots of memory.")
    text("- Training with fp8, float16 and even bfloat16 is risky, and you can get instability.")

    text("Mixed precision training "), link("https://arxiv.org/pdf/1710.03740.pdf")
    text("- Use bf16 for parameters, activations, and gradients")
    text("- Use fp32 for optimizer states")
```

**02 · 了解自动混合精度**　L149–150

```python
    text("Pytorch has an automatic mixed precision (AMP) library. "), link(title="docs", url="https://pytorch.org/docs/stable/amp.html")
    text("Tries to cast things into bf16 when safe (matmuls, not exp).")
```

**讲义英文节选**

> Use bf16 for parameters, activations, and gradients · Use fp32 for optimizer states

**中文对照**　一种配置是让参数、激活和梯度使用 BF16，优化器状态使用 FP32。

**中文补充**　矩阵乘法处理的数据量大，适合利用低精度硬件。优化器的状态需要跨许多步持续累加，一次很小的变化如果被舍入，后面就再也看不到了，因此常用更高精度保存。

**例子与应用**　先检查环境是否支持 BF16，再看权重、算子输出和梯度各自的 dtype。如果有数值异常，先用 FP32 跑一个小批次对照。

**跟练示例**

```python
if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
    x = torch.randn(128, 128, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = x @ x
    print(x.dtype, y.dtype)  # float32, bfloat16
```

**留意**　PyTorch 的 autocast 按算子选择计算类型。进入这个上下文并不意味着所有参数、梯度和优化器状态都永久改成了 BF16。

**用英语复述**　The compute type of an operation may differ from the storage type of its inputs.  
算子的计算类型可能与输入的存储类型不同。

---

## 11　FP8 的 E4M3 和 E5M2 怎么读？

**FP8 formats**　·　[▶ 13:04–13:44](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=784s)　·　[原讲义 L155](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=92)

**课堂代码**

**01 · 对照两种 FP8 格式**　L152–156

```python
    text("## fp8")
    text("In 2022, fp8 was standardized, motivated by machine learning workloads [primer](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html).")
    image("https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/_images/fp8_formats.png", width=400)
    text("H100s support two variants of FP8: E4M3 (range [-448, 448]) and E5M2 ([-57344, 57344]).")
    text("Reference: "), link("https://arxiv.org/pdf/2209.05433.pdf")
```

**讲义英文节选**

> H100s support two variants of FP8: E4M3 (range [-448, 448]) and E5M2 ([-57344, 57344]).

**中文对照**　H100 支持两种 FP8 格式。E4M3 的最大有限绝对值为 448，E5M2 为 57,344。

![两种 FP8 格式的位分配](images/figure-05.png)

**中文补充**　E 表示指数位数，M 表示尾数位数，此外还有 1 个符号位。E4M3 留给尾数的位更多，适合在较窄范围内区分相近的值。E5M2 给指数多一位，可以覆盖更宽的量级。

**例子与应用**　如果某组数的最大绝对值是 896，直接交给 E4M3 会超出有限范围。先整体除以 2，最大值就落到 448，读取时再按比例恢复。

**留意**　实际使用 FP8 时通常会额外存缩放因子。单个数只用 1 字节，整个系统的显存和耗时却不会自动减半。

**用英语复述**　An extra exponent bit increases the range of representable magnitudes.  
多一位指数就可以覆盖更宽的数量级。

---

## 12　NVFP4 只有 4 位，如何表示不同量级？

**Block scaling**　·　[▶ 13:44–17:02](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=824s)　·　[原讲义 L160、162](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=96)

**课堂代码**

**01 · 查看可取值、分块缩放和模型实例**　L158–165

```python
    text("## fp4")
    text("In 2025, NVIDIA developed [nvfp4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)")
    text("Only 4 bits per value!")
    text("Values: -6, -4, -3, -2, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2, 3, 4, 6")
    text("Use a separate scale factor per block")
    text("Nemotron 3 Super was trained in NVFP4 "), link(nemotron_3_2025)

    text("Some of this is done in NVIDIA libraries outside of user control.")
```

**讲义英文节选**

> Only 4 bits per value! Use a separate scale factor per block

**中文对照**　每个值只有 4 位，每个数据块另外使用一个缩放因子。

**中文补充**　可以把低精度值当成有限的刻度，把缩放因子当成每格代表的实际数值。邻近的一小组数据共用一把尺子。分块后，某块里特别大的值不会把所有其他块的刻度也拉得很粗。

**例子与应用**　若刻度为 0、0.5、1、1.5、2 等，比例为 0.2，则 1.5 代表 0.3。换到比例为 20 的另一块，同一个编码代表 30。

**留意**　下面用单层缩放解释原理。真实 NVFP4 还有块级与张量级的缩放细节。还原后通常是近似值，不能指望任意实数都无损恢复。

**用英语复述**　A scale factor lets a block of values share a local unit of measurement.  
缩放因子让一组数共用一个适合自己的计量单位。

---

## 13　张量现在住在 CPU 还是 GPU？

**Device placement**　·　[▶ 17:02–18:03](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=1022s)　·　[原讲义 L169、190](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=104)

**课堂代码**

**01 · 确认 CPU 上的初始张量**　L168–174

```python
def tensors_on_gpus():
    text("By default, tensors are stored in CPU memory.")
    x = torch.zeros(32, 32)
    assert x.device == torch.device("cpu")

    text("However, in order to take advantage of the massive parallelism of GPUs, we need to move them to GPU memory.")
    image("images/cpu-gpu.png", width=600)
```

**02 · 检查设备并记录初始显存**　L176–184

```python
    text("Let's first see if we have any GPUs.")
    if not torch.cuda.is_available():
        return

    num_gpus = torch.cuda.device_count()  # @inspect num_gpus
    for i in range(num_gpus):
        properties = torch.cuda.get_device_properties(i)  # @inspect properties

    memory_allocated = torch.cuda.memory_allocated()  # @inspect memory_allocated
```

**03 · 比较复制与直接创建的显存开销**　L186–195

```python
    text("Move the tensor to GPU memory (device 0).")
    y = x.to("cuda:0")
    assert y.device == torch.device("cuda", 0)

    text("Or create a tensor directly on the GPU:")
    z = torch.zeros(32, 32, device="cuda:0")

    new_memory_allocated = torch.cuda.memory_allocated()  # @inspect new_memory_allocated
    memory_used = new_memory_allocated - memory_allocated  # @inspect memory_used
    assert memory_used == 2 * (32 * 32 * 4)  # 2 32x32 matrices of 4-byte floats
```

**讲义英文节选**

> By default, tensors are stored in CPU memory. Or create a tensor directly on the GPU:

**中文对照**　默认情况下张量位于 CPU 内存。你也可以直接在 GPU 上创建张量。

![CPU 和 GPU 的内存位置](images/figure-06.png)

**中文补充**　设备和数据类型是两个独立属性。张量可以是 CPU 上的 FP32，也可以是 GPU 上的 FP32。要用 GPU 做矩阵乘法，通常需要让输入和权重都在同一张卡上。

**例子与应用**　调试设备报错时，同时打印输入的 x.device 和模型的 next(model.parameters()).device。机器没有 CUDA 也可以做后面的形状练习。

**跟练示例**

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.ones(3, 4, device=device)
print(x.device)
```

**留意**　常见错误是写了 x.to(device) 却没有接住返回值。跨设备复制还会占用传输时间，循环里频繁搬动大张量会拖慢训练。

**用英语复述**　Create tensors where you intend to use them.  
尽量直接在准备执行计算的设备上创建张量。

---

## 14　einops 为什么要给维度起名字？

**Named axes**　·　[▶ 18:03–19:17](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=1083s)　·　[原讲义 L202、212](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=124)

**课堂代码**

**01 · 用转置完成批量乘法**　L211–217

```python
def einops_motivation():
    text("Easy to mess up the dimensions (what is -2, -1?)...")
    text("Traditional PyTorch code:")
    x = torch.ones(2, 2, 3)      # batch seq hidden  @inspect x
    y = torch.ones(2, 2, 3)      # batch seq hidden  @inspect y
    z = x @ y.transpose(-2, -1)  # batch seq seq  @inspect z
    text("Easy to mess up the dimensions (what is -2, -1?)...")
```

**02 · 看命名维度如何组织三类操作**　L199–208

```python
def tensor_einops():
    einops_motivation()

    text("Einops is a library for manipulating tensors where dimensions are named.")
    text("It is inspired by Einstein summation notation (Einstein, 1916).")
    link(title="Einops tutorial", url="https://einops.rocks/1-einops-basics/")

    einops_einsum()
    einops_reduce()
    einops_rearrange()
```

**讲义英文节选**

> Einops is a library for manipulating tensors where dimensions are named. Easy to mess up the dimensions (what is -2, -1?)...

**中文对照**　einops 用有名字的维度操作张量。只看到 -2、-1 这样的数字，很容易弄错每根轴的含义。

**中文补充**　如果一个张量的形状是 (2, 3, 4)，你很难仅靠数字判断哪一维是词的位置。把它写成 batch、seq、hidden 后，就能明确说出要保留什么、交换什么。

**例子与应用**　把 (2, 3, 4) 的后两轴交换，得到 (2, 4, 3)。现在每条样本有 4 行，每一行对应一个特征在 3 个位置上的取值。

**跟练示例**

```python
x = torch.ones(2, 3, 4)
y = rearrange(x, "batch seq hidden -> batch hidden seq")
assert y.shape == (2, 4, 3)
```

**留意**　轴名属于当前表达式。einops 不会永久把名字贴到张量上。两个轴碰巧一样长时，即使弄反，代码也可能照样执行。

**用英语复述**　Give each axis a name that describes what it represents.  
根据每根轴代表的实际含义给它起名。

---

## 15　einsum 中消失的轴去了哪里？

**Contraction**　·　[▶ 19:17–20:45](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=1157s)　·　[原讲义 L221、242](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=129)

**课堂代码**

**01 · 对照普通矩阵乘法和命名轴的写法**　L220–230

```python
def einops_einsum():
    text("Einsum is generalized matrix multiplication with good bookkeeping.")

    x = torch.ones(3, 4)  # seq1 hidden @inspect x
    y = torch.ones(4, 3)  # hidden seq2 @inspect y

    # Old way
    z = x @ y   # seq1 seq2  @inspect z

    # New (einops) way
    z = einsum(x, y, "seq1 hidden, hidden seq2 -> seq1 seq2")  # @inspect z
```

**02 · 扩展到批量点积与省略号写法**　L232–245

```python
    text("Let's try a more complex example...")  # @clear x y z

    x = torch.ones(2, 3, 4)  # batch seq1 hidden @inspect x
    y = torch.ones(2, 3, 4)  # batch seq2 hidden @inspect y

    # Old way
    z = x @ y.transpose(-2, -1)  # batch seq1 seq2  @inspect z

    # New (einops) way
    z = einsum(x, y, "batch seq1 hidden, batch seq2 hidden -> batch seq1 seq2")  # @inspect z
    text("Dimensions that are not named in the output are summed over.")

    # Or can use `...` to represent broadcasting over any number of dimensions
    z = einsum(x, y, "... seq1 hidden, ... seq2 hidden -> ... seq1 seq2")  # @inspect z
```

**讲义英文节选**

> Einsum is generalized matrix multiplication with good bookkeeping. Dimensions that are not named in the output are summed over.

**中文对照**　einsum 是一种方便追踪维度的广义矩阵乘法。未出现在输出里的输入维度会被求和。

**中文补充**　先读箭头右边，确定输出要哪几根轴。再看左边，同名轴把对应位置配起来。矩阵乘法里共享的 hidden 只出现在输入端，所以沿它把乘积加起来。

**例子与应用**　一个 3×4 矩阵乘一个 4×3 矩阵，结果是 3×3。若两边全是 1，每个结果都是 4，因为相加了四个 1。

**跟练示例**

```python
x, w = torch.ones(3, 4), torch.ones(4, 3)
z = einsum(x, w, "row d, d col -> row col")
assert torch.equal(z, x @ w)
```

**留意**　这里使用 einops.einsum，表达式放最后，轴名可以是单词。torch.einsum 一般把表达式放最前面，常用单字母表示轴。

**用英语复述**　A dot product multiplies matching elements and sums the products.  
点积先把对应位置的元素相乘，再把乘积加起来。

---

## 16　注意力为什么要把 K 转置？

**Attention scores**　·　[▶ 20:45–22:55](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=1245s)　·　[原讲义 L241、242](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=138)

**课堂代码**

**01 · 准备两批向量并转置相乘**　L232–238

```python
    text("Let's try a more complex example...")  # @clear x y z

    x = torch.ones(2, 3, 4)  # batch seq1 hidden @inspect x
    y = torch.ones(2, 3, 4)  # batch seq2 hidden @inspect y

    # Old way
    z = x @ y.transpose(-2, -1)  # batch seq1 seq2  @inspect z
```

**02 · 用轴名与省略号表达批量点积**　L240–245

```python
    # New (einops) way
    z = einsum(x, y, "batch seq1 hidden, batch seq2 hidden -> batch seq1 seq2")  # @inspect z
    text("Dimensions that are not named in the output are summed over.")

    # Or can use `...` to represent broadcasting over any number of dimensions
    z = einsum(x, y, "... seq1 hidden, ... seq2 hidden -> ... seq1 seq2")  # @inspect z
```

**讲义英文节选**

> einsum(x, y, "batch seq1 hidden, batch seq2 hidden -> batch seq1 seq2") — Dimensions that are not named in the output are summed over.

**中文对照**　保留批次和两组位置，对没有写在输出中的特征维度求和。

**中文补充**　每个查询向量 Q 都要和每个键向量 K 做点积。两个位置轴分别叫 q 和 k，不能合并。特征轴 d 负责逐元素相乘再求和，批次轴 b 则要原样留下。

**例子与应用**　故意让 Q 有 3 个位置、K 有 5 个位置，这样容易看出方向。若各向量有 4 个特征，输出应为 (2, 3, 5)，每条样本有 15 个分数。

**跟练示例**

```python
q, k = torch.randn(2, 3, 4), torch.randn(2, 5, 4)
scores = einsum(q, k, "... q d, ... k d -> ... q k")
assert scores.shape == (2, 3, 5)
assert torch.allclose(scores, q @ k.transpose(-2, -1))
```

**留意**　省略号代表前面任意数量的兼容维度，可以把同一条写法扩展到多头。这里只算原始分数，完整注意力还要缩放、按需遮罩、做 softmax 并乘 V。

**用英语复述**　Each query gets one score for every key.  
每个查询和每个键之间都会得到一个分数。

---

## 17　reduce 怎样把一根轴汇总掉？

**Reduction**　·　[▶ 22:55–24:04](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=1375s)　·　[原讲义 L249](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=144)

**课堂代码**

**01 · 比较按轴编号和按轴名称求和**　L248–256

```python
def einops_reduce():
    text("You can reduce a single tensor via some operation (e.g., sum, mean, max, min).")
    x = torch.ones(2, 3, 4)  # batch seq hidden @inspect x

    # Old way
    y = x.sum(dim=-1)  # @inspect y

    # New (einops) way
    y = reduce(x, "... hidden -> ...", "sum")  # @inspect y
```

**讲义英文节选**

> You can reduce a single tensor via some operation (e.g., sum, mean, max, min).

**中文对照**　可以用求和、均值、最大值、最小值等操作，把一个张量沿指定维度汇总。

**中文补充**　形状是 (批次, 位置, 特征) 时，想给每个位置算一个分数，就汇总特征轴。想给每条句子算一个表示，则汇总位置轴。二者保留的信息不同。

**例子与应用**　对 (2, 3, 4) 的全 1 张量沿特征轴求和，会得到 (2, 3)，每项为 4。若沿位置轴取均值，则得到 (2, 4)，每项为 1。

**跟练示例**

```python
x = torch.ones(2, 3, 4)
a = reduce(x, "b s d -> b s", "sum")
b = reduce(x, "b s d -> b d", "mean")
print(a.shape, b.shape)  # (2, 3), (2, 4)
```

**留意**　对补齐到同一长度的句子做平均时，要把填充位置排除掉。即便填充值是 0，把填充位置也计入分母，结果仍会偏小。

**用英语复述**　The axes you keep determine what the output describes.  
留下哪些轴，决定了输出描述的对象。

---

## 18　rearrange 怎样拆头再合并？

**Multi-head layout**　·　[▶ 24:04–27:30](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=1444s)　·　[原讲义 L260、261](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=151)

**课堂代码**

**01 · 建立输入和权重**　L259–265

```python
def einops_rearrange():
    text("Sometimes, a dimension represents two dimensions")
    text("...and you want to operate on one of them.")

    x = torch.ones(3, 8)  # seq total_hidden @inspect x
    text("...where `total_hidden` is a flattened representation of `heads * hidden1`")
    w = torch.ones(4, 4)  # hidden1 hidden2 @inspect w
```

**02 · 拆开多头、执行变换、合并输出**　L267–274

```python
    # Break up `total_hidden` into two dimensions (`heads` and `hidden1`
    x = rearrange(x, "... (heads hidden1) -> ... heads hidden1", heads=2)  # @inspect x

    # Perform the transformation by `w`
    x = einsum(x, w, "... hidden1, hidden1 hidden2 -> ... hidden2")  # @inspect x

    # Combine `heads` and `hidden2` back together
    x = rearrange(x, "... heads hidden2 -> ... (heads hidden2)")  # @inspect x
```

**讲义英文节选**

> Sometimes, a dimension represents two dimensions ...and you want to operate on one of them.

**中文对照**　有时一根轴合并了两个维度，而你只想操作其中一个。

**中文补充**　把 8 个特征分成 2 个头，每个头分到 4 个特征。接着对每个头的 4 维向量使用同一块 4×4 权重。最后把头和特征合回去，外部仍看到 8 个特征。

**例子与应用**　形状依次是 (3, 8) → (3, 2, 4) → (3, 2, 4) → (3, 8)。若改成 3 个等宽的头，8 无法整除 3，拆分会失败。

**跟练示例**

```python
x, w = torch.ones(3, 8), torch.ones(4, 4)
a = rearrange(x, "s (h d) -> s h d", h=2)
b = einsum(a, w, "s h d, d k -> s h k")
y = rearrange(b, "s h k -> s (h k)")
assert y.shape == (3, 8) and (y == 4).all()
```

**留意**　拆分只重排已有元素。示例里的中间矩阵乘法才会修改数值。若要每个头使用自己的权重，权重还需要一个 head 轴。

**用英语复述**　Splitting an axis preserves the total number of elements.  
拆分一根轴不会改变元素总数。

---

## 19　FLOPs 和 FLOP/s 差一个斜线

**Work and throughput**　·　[▶ 27:30–28:45](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=1650s)　·　[原讲义 L283、284](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=166)

**课堂代码**

**01 · 区分工作量与每秒速率**　L277–284

```python
def tensor_operations_flops():
    text("Having gone through all the operations, let us examine their computational cost.")

    text("A floating-point operation (FLOP) is a basic operation like addition (x + y) or multiplication (x y).")

    text("Two terribly confusing acronyms (pronounced the same!):")
    text("- FLOPs: floating-point operations (measure of computation done)")
    text("- FLOP/s: floating-point operations per second (also written as FLOPS), which is used to measure the speed of hardware.")
```

**02 · 用已知模型估算数量级**　L286–288

```python
    text("## Intuitions")
    text("Training GPT-3 (2020) took 3.14e23 FLOPs. "), article_link("https://lambdalabs.com/blog/demystifying-gpt-3")
    text("Training GPT-4 (2023) is speculated to take 2e25 FLOPs. "), article_link("https://patmcguinness.substack.com/p/gpt-4-details-revealed")
```

**讲义英文节选**

> FLOPs: floating-point operations (measure of computation done) · FLOP/s: floating-point operations per second (also written as FLOPS), which is used to measure the speed of hardware.

**中文对照**　FLOPs 表示做了多少次浮点运算。FLOP/s 表示每秒能完成多少次浮点运算，用来衡量速度。

**中文补充**　把浮点运算想成要处理的任务。任务总量除以处理速度才得到时间。读论文时如果看到 FLOPS 的大写 S，先从上下文确认作者说的是运算量还是每秒速率。

**例子与应用**　任务需要 6×10¹² FLOPs，设备实际达到 2×10¹² FLOP/s。相除得到 3 秒。只换设备，算法本身需要的运算量没有变。

**留意**　一次乘加常按一次乘法和一次加法计为 2 FLOPs。即便硬件能用一条指令执行，统计计算量时仍通常记作两次。

**用英语复述**　Work divided by throughput gives elapsed time.  
工作量除以吞吐率就是耗时。

---

## 20　H100 的峰值为什么要除以 2？

**Dense peak**　·　[▶ 28:45–30:50](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=1725s)　·　[原讲义 L290](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=171)

**课堂代码**

**01 · 用稠密峰值计算多卡预算**　L290–294

```python
    text("H100 has a peak performance of 1979 teraFLOP/s with sparsity, 50% without "), link(title="spec", url="https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet")
    h100_flop_per_sec = 1979e12 / 2

    text("8 H100s for 2 weeks:")
    total_flops = 8 * (60 * 60 * 24 * 7) * h100_flop_per_sec  # @inspect total_flops
```

**讲义英文节选**

> H100 has a peak performance of 1979 teraFLOP/s with sparsity, 50% without

**中文对照**　讲义使用的 H100 在满足特定稀疏条件时峰值为 1,979 TFLOP/s，普通稠密计算按它的一半估算。

**中文补充**　读取规格表要同时看卡的型号、数值格式、计算单元和稀疏条件。课堂以 H100 SXM 的稠密 BF16 Tensor Core 峰值约 989.5 TFLOP/s 为例。

**算一遍**　8 张卡按该稠密峰值连续运行 7 天，理论上约完成 4.79×10²¹ FLOPs。若利用率 50%，约为 2.39×10²¹ FLOPs。

**留意**　课堂第 293 行写的是两周，第 294 行实际按 7 天计算。稠密峰值减半与 MFU 取 50% 是两步不同的估算。

**用英语复述**　Match the advertised peak to the precision and sparsity of your workload.  
选择与当前精度和稀疏条件相符的标称峰值。

---

## 21　矩阵乘法的 2BDK 从哪来？

**Matrix multiplication**　·　[▶ 30:50–33:00](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=1850s)　·　[原讲义 L314](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=187)

**课堂代码**

**01 · 根据设备确定矩阵大小**　L296–309

```python
    text("## Linear model")
    text("As motivation, suppose you have a linear model.")
    text("- We have n points")
    text("- Each point is d-dimsional")
    text("- The linear model maps each d-dimensional vector to a k outputs")

    if torch.cuda.is_available():
        B = 16384  # Number of points
        D = 32768  # Dimension
        K = 8192   # Number of outputs
    else:
        B = 1024
        D = 256
        K = 64
```

**02 · 执行矩阵乘法并统计运算量**　L311–315

```python
    x = torch.ones(B, D, device=cuda_if_available())
    w = torch.randn(D, K, device=cuda_if_available())
    y = x @ w
    text("We have one multiplication (x[i][j] * w[j][k]) and one addition per (i, j, k) triple.")
    actual_num_flops = 2 * B * D * K  # @inspect actual_num_flops
```

**讲义英文节选**

> We have one multiplication (x[i][j] * w[j][k]) and one addition per (i, j, k) triple.

**中文对照**　每组行号、求和下标和列号，都对应一次乘法和一次累加。

**中文补充**　输入 X 为 B×D，权重 W 为 D×K。输出一共有 B×K 个格子，每个格子都要做一次长度为 D 的点积。于是总运算量约为 B×K×2D。

**算一遍**　取 B=2、D=3、K=4。输出共 8 格，每格需 3 乘 2 加。手算是 40 次，常用估算是 48 FLOPs。D 变大后相对误差会缩小。

**留意**　严格按手算，一个长度 D 的点积用 D 次乘法、D−1 次加法。做性能估计时通常用 2D，方便和硬件乘加峰值比较。

**用英语复述**　Each output entry is a dot product of one row and one column.  
输出的每一个元素都来自一行与一列的点积。

---

## 22　前向传播为什么约为 2NT？

**Forward pass**　·　[▶ 33:00–35:12](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=1980s)　·　[原讲义 L325、326](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=196)

**课堂代码**

**01 · 从矩阵形状算出 2BDK**　L296–315

```python
    text("## Linear model")
    text("As motivation, suppose you have a linear model.")
    text("- We have n points")
    text("- Each point is d-dimsional")
    text("- The linear model maps each d-dimensional vector to a k outputs")

    if torch.cuda.is_available():
        B = 16384  # Number of points
        D = 32768  # Dimension
        K = 8192   # Number of outputs
    else:
        B = 1024
        D = 256
        K = 64

    x = torch.ones(B, D, device=cuda_if_available())
    w = torch.randn(D, K, device=cuda_if_available())
    y = x @ w
    text("We have one multiplication (x[i][j] * w[j][k]) and one addition per (i, j, k) triple.")
    actual_num_flops = 2 * B * D * K  # @inspect actual_num_flops
```

**02 · 把运算量换算成参数量与 token 数**　L317–326

```python
    text("## FLOPs of other operations")
    text("- Elementwise operation on a m x n matrix requires O(m n) FLOPs.")
    text("- Addition of two m x n matrices requires m n FLOPs.")
    text("In general, no other operation that you'd encounter in deep learning is as expensive as matrix multiplication for large enough matrices.")

    text("Interpretation:")
    text("- B is the number of data points")
    text("- (D K) is the number of parameters")
    text("- FLOPs for forward pass is 2 (# tokens) (# parameters)")
    text("It turns out this generalizes to Transformers (to a first-order approximation).")
```

**讲义英文节选**

> FLOPs for forward pass is 2 (# tokens) (# parameters) It turns out this generalizes to Transformers (to a first-order approximation).

**中文对照**　前向传播的计算量约为 2 × token 数 × 参数量。这个估算也能一阶近似 Transformer。

**中文补充**　把上页的 D×K 看作这层的参数量 N。每来一个 token，它的特征会与这些参数做乘加。各层的参数加起来，就得到整个模型的大致运算量。

**算一遍**　4 条序列各有 512 个有效位置，共 2,048 个 token。若每个位置经过 10 亿个稠密参数，前向约需 4.096×10¹² FLOPs。

**留意**　长上下文里，位置两两交互的注意力开销会变得显著。稀疏专家模型还要看每个 token 实际激活的参数，不能无条件代入全模型参数。

**用英语复述**　A dense weight is typically used once per token in a linear layer.  
在线性层中，每个 token 通常会用到各个稠密权重一次。

---

## 23　GPU 计时为什么要等待同步？

**GPU timing**　·　[▶ 35:12–37:05](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=2112s)　·　[原讲义 L328、329](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=198)

**课堂代码**

**01 · 从计时结果计算吞吐率**　L328–331

```python
    text("How do our FLOPs calculations translate to wall-clock time (seconds)?")
    text("Let us time it!")
    actual_time = time_matmul(x, w)  # @inspect actual_time
    actual_flop_per_sec = actual_num_flops / actual_time  # @inspect actual_flop_per_sec
```

**02 · 展开计时函数，核对同步与重复测量**　L854–873

```python
def time_matmul(a: torch.Tensor, b: torch.Tensor) -> float:
    """Return the number of seconds required to perform `a @ b`."""

    # Wait until previous CUDA threads are done
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    def run():
        # Perform the operation
        a @ b

        # Wait until CUDA threads are done
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    # Time the operation `num_trials` times
    num_trials = 5
    total_time = timeit.timeit(run, number=num_trials)

    return total_time / num_trials
```

**讲义英文节选**

> How do our FLOPs calculations translate to wall-clock time (seconds)? Let us time it!

**中文对照**　怎样把估算的 FLOPs 换成实际经过的秒数？直接计时试试。

**中文补充**　CPU 往往把计算提交给 GPU 后就继续运行。若提交后立刻停止计时，你可能只量到了排队用时。先预热，清掉前一轮尚未完成的工作，再计时并等待本轮结束。

**例子与应用**　把同一个矩阵乘法连续执行 50 次，整组前后各同步一次，再用总时长除以 50。不要为方便测速把频繁同步塞进正式训练循环。

**跟练示例**

```python
import time
if torch.cuda.is_available():
    a = torch.randn(1024, 1024, device="cuda")
    for _ in range(5):
        y = a @ a
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(50):
        y = a @ a
    torch.cuda.synchronize()
    print((time.perf_counter() - start) / 50, "s")
```

**留意**　用于测速的输入应提前准备好。如果把随机初始化和 CPU 到 GPU 的传输也算进去，测到的就不再是单独的矩阵乘法时间。

**用英语复述**　Wait for queued work to finish before stopping the timer.  
停止计时前，要等排队的任务真正完成。

---

## 24　MFU 和任务管理器里的 GPU 利用率一样吗？

**Model FLOPs utilization**　·　[▶ 37:05–40:28](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=2225s)　·　[原讲义 L340、342](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=234)

**课堂代码**

**01 · 定时、查峰值并计算 MFU**　L328–347

```python
    text("How do our FLOPs calculations translate to wall-clock time (seconds)?")
    text("Let us time it!")
    actual_time = time_matmul(x, w)  # @inspect actual_time
    actual_flop_per_sec = actual_num_flops / actual_time  # @inspect actual_flop_per_sec

    text("Each GPU has a specification sheet that reports the peak performance.")
    text("- Example: "), link(title="H100 spec", url="https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet")
    text("Note that the FLOP/s depends heavily on the data type!")
    promised_flop_per_sec = get_promised_flop_per_sec(x.dtype)  # @inspect promised_flop_per_sec

    text("## Model FLOPs utilization (MFU)")

    text("Definition: (actual FLOP/s) / (promised FLOP/s) [ignore communication/overhead]")
    mfu = actual_flop_per_sec / promised_flop_per_sec  # @inspect mfu
    text("Usually, MFU of ≥ 0.5 is quite good (and will be higher if matmuls dominate)")

    text("## Summary")
    text("- Matrix multiplications dominate: (2 m n p) FLOPs")
    text("- FLOP/s depends on hardware (B200 >> H100) and data type (bfloat16 >> float32)")
    text("- Model FLOPs utilization (MFU): (actual FLOP/s) / (promised FLOP/s)")
```

**02 · 查看完整的硬件峰值查询函数**　L822–851

```python
def get_promised_flop_per_sec(dtype: torch.dtype) -> float:
    """Return the peak FLOP/s for `device` operating on `dtype`."""
    if not torch.cuda.is_available():
        # No CUDA device available, so can't get FLOP/s
        return 1
    properties = torch.cuda.get_device_properties(cuda_if_available())

    if "A100" in properties.name:
        # https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf
        if dtype == torch.float32:
            return 19.5e12
        if dtype in (torch.bfloat16, torch.float16):
            return 312e12
        raise ValueError(f"Unknown dtype: {dtype}")

    if "H100" in properties.name:
        # https://www.nvidia.com/en-us/data-center/h100/
        if dtype == torch.float32:
            return 67.5e12
        if dtype in (torch.bfloat16, torch.float16):
            return 1979e12 / 2  # 1979 is for sparse, dense is half of that
        raise ValueError(f"Unknown dtype: {dtype}")

    if "B200" in properties.name:
        # https://www.primeline-solutions.com/media/categories/server/nach-gpu/nvidia-hgx-h200/nvidia-blackwell-b200-datasheet.pdf
        if dtype == torch.float32:
            return 75e12
        if dtype in (torch.bfloat16, torch.float16):
            return 4.5e15 / 2  # 4.5e15 is for sparse, dense is half of that
        raise ValueError(f"Unknown dtype: {dtype}")
```

**讲义英文节选**

> Definition: (actual FLOP/s) / (promised FLOP/s) [ignore communication/overhead] Usually, MFU of ≥ 0.5 is quite good (and will be higher if matmuls dominate)

**中文对照**　模型浮点运算利用率等于实际有效运算速率除以理论峰值。课堂认为能达到 50% 往往已相当不错。

**中文补充**　GPU 持续忙碌时，可能在搬数据，也可能在运行许多小算子。MFU 只问模型需要的有效运算，每秒完成了多少，占对应硬件峰值的几成。

**算一遍**　假设一张卡每秒完成 400 TFLOPs 的有效模型运算，稠密峰值是 989.5 TFLOP/s，那么 MFU 约为 **40.4%**。

**留意**　多卡峰值要乘卡数。端到端计时里有通信、等待和重算等开销，它们会拉低有效吞吐率。模型 FLOPs 的计算口径也要一致。

**用英语复述**　A busy GPU may still deliver low model throughput.  
即便 GPU 很忙，模型的有效吞吐率也可能很低。

---

## 25　显存容量够，为什么还会慢？

**Memory bandwidth**　·　[▶ 40:28–42:27](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=2428s)　·　[原讲义 L438、439](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=251)

**课堂代码**

**01 · 核对计算与访存的两个上限**　L428–441

```python
def arithmetic_intensity():
    image("images/compute-memory.png", width=300)
    text("How to compute a thing:")
    text("1. Send inputs from memory to accelerator")
    text("2. Perform computation")
    text("3. Send outputs from accelerator to memory")

    text("How long does this take?")

    text("Depends on two things:")
    text("1. Accelerator speed (FLOP/s)")
    text("1. Memory bandwidth (bytes/s)")
    assert h100_flop_per_sec == 1979e12 / 2  # Half without sparsity
    assert h100_bytes_per_sec == 3.35e12
```

**02 · 依次比较五种算子**　L443–450

```python
    arithmetic_intensity_relu()
    arithmetic_intensity_gelu()
    arithmetic_intensity_dot_product()
    arithmetic_intensity_matrix_vector_product()
    arithmetic_intensity_matmul()

    # Let's visualize it
    roofline_plots()
```

**讲义英文节选**

> Accelerator speed (FLOP/s) · Memory bandwidth (bytes/s)

**中文对照**　两个关键速度是加速器每秒能做多少运算，以及显存每秒能搬多少字节。

![显存与计算单元之间的数据搬运](images/figure-07.png)

**中文补充**　容量决定能放多少数据，带宽决定每秒能读写多少数据。这里讨论 GPU 的显存与计算单元之间的数据搬运，和第 13 页 CPU 到 GPU 的复制是两条不同的路径。

**例子与应用**　读取 3.35 GB 数据，若能用满 3.35 TB/s 带宽，光读取约需 1 毫秒。再多写回 3.35 GB，总流量翻倍。

**留意**　假设计算与搬运能充分重叠，总时间至少受两者中较慢的一项限制。实际还包含启动、调度等开销，所以该估计更接近理想下界。

**用英语复述**　Count bytes transferred as well as bytes stored.  
既要算存放了多少字节，也要算传输了多少字节。

---

## 26　ReLU 只做一次比较，为什么还要等？

**ReLU**　·　[▶ 42:27–45:52](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=2547s)　·　[原讲义 L468、469](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=267)

**课堂代码**

**01 · 计算 ReLU 的读写量与操作数**　L453–459

```python
def arithmetic_intensity_relu():
    n = 1024 * 1024
    x = torch.ones(n, dtype=torch.bfloat16, device=cuda_if_available())
    y = torch.relu(x)

    bytes = (2 * n) + (2 * n)  # Read x, write y (bf16 is 2 bytes/float)
    flops = n  # n comparisons
```

**02 · 比较计算时间和搬运时间**　L461–471

```python
    communication_time = bytes / h100_bytes_per_sec  # @inspect communication_time
    computation_time = flops / h100_flop_per_sec  # @inspect computation_time

    text("Assume we can overlap communication and computation perfectly.")
    total_time = max(communication_time, computation_time)  # @inspect total_time

    text("What is the bottleneck?")
    text("- Memory-bound: communication time > computation time")
    text("- Compute-bound: computation time > communication time")

    text("In this case, ReLU is memory-bound.")
```

**讲义英文节选**

> Memory-bound: communication time > computation time · Compute-bound: computation time > communication time

**中文对照**　搬数据比做计算耗时，就受内存带宽限制。做计算耗时更长，则受算力限制。

**中文补充**　ReLU 会把负数置零，正数原样保留。每个 BF16 输入读 2 字节，结果写 2 字节，一共 4 字节。课堂把一次比较近似记作一个操作。

**算一遍**　对 1,048,576 个元素，流量约为 4 MiB。操作强度约等于 n ÷ (4n) = **0.25 次操作/字节**。

**留意**　只算读取会得到 1/2，漏掉了写回。老师在约 46:59 更正为 1/4。这里按独立算子估计，实际融合执行可能省掉中间读写。

**用英语复述**　Count both the input read and the output write.  
别漏算输入读取和输出写回中的任何一项。

---

## 27　怎么一眼判断算力瓶颈和带宽瓶颈？

**Arithmetic intensity**　·　[▶ 45:52–48:23](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=2752s)　·　[原讲义 L474、477](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=271)

**课堂代码**

**01 · 回顾 ReLU 的流量和计算开销**　L453–471

```python
def arithmetic_intensity_relu():
    n = 1024 * 1024
    x = torch.ones(n, dtype=torch.bfloat16, device=cuda_if_available())
    y = torch.relu(x)

    bytes = (2 * n) + (2 * n)  # Read x, write y (bf16 is 2 bytes/float)
    flops = n  # n comparisons

    communication_time = bytes / h100_bytes_per_sec  # @inspect communication_time
    computation_time = flops / h100_flop_per_sec  # @inspect computation_time

    text("Assume we can overlap communication and computation perfectly.")
    total_time = max(communication_time, computation_time)  # @inspect total_time

    text("What is the bottleneck?")
    text("- Memory-bound: communication time > computation time")
    text("- Compute-bound: computation time > communication time")

    text("In this case, ReLU is memory-bound.")
```

**02 · 比较硬件强度与任务强度**　L473–486

```python
    text("Alternative way to see this:")
    text("Accelerator intensity: how much work can the accelerator do per byte transferred?")
    h100_accelerator_intensity = h100_flop_per_sec / h100_bytes_per_sec  # @inspect h100_accelerator_intensity

    text("Arithmetic intensity: how much actual work per byte for this workload?")
    arithmetic_intensity = flops / bytes  # ~1/2 @inspect arithmetic_intensity

    text("What is the bottleneck")
    text("- Memory-bound: arithmetic intensity < accelerator intensity")
    text("- Compute-bound: arithmetic intensity > accelerator intensity")

    assert arithmetic_intensity < h100_accelerator_intensity

    text("In general, we'll find ourselves memory bound, so higher arithmetic intensity is good!")
```

**讲义英文节选**

> Accelerator intensity: how much work can the accelerator do per byte transferred? Arithmetic intensity: how much actual work per byte for this workload?

**中文对照**　硬件强度衡量硬件每搬一字节最多能做多少运算。算术强度衡量这项任务每搬一字节实际要做多少运算。

**中文补充**　先把硬件的峰值算力除以峰值带宽，得到分界值。再把算法的运算量除以读写总字节数，得到任务强度。用相同单位比较这两个量。

**算一遍**　课堂 H100 的分界值约为 989.5×10¹² ÷ (3.35×10¹²) = **295.4 FLOP/字节**。ReLU 的 0.25 远在它左边。

**跟练示例**

```python
threshold = 989.5e12 / 3.35e12
for intensity in (0.25, 5, 1024/3):
    print("偏带宽" if intensity < threshold else "偏算力")
```

**留意**　第 478 行注释写了约 1/2，计入读和写后应为 1/4。老师在 46:59 作了更正。

**用英语复述**　Compare work per byte against the hardware threshold.  
用每字节的工作量与硬件分界值比较。

---

## 28　GELU 算得更多，耗时也会成倍增加吗？

**GELU**　·　[▶ 48:23–49:45](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=2903s)　·　[原讲义 L502、503](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=291)

**课堂代码**

**01 · 估计 GELU 的每字节计算量**　L489–497

```python
def arithmetic_intensity_gelu():
    n = 1024
    x = torch.ones(n, dtype=torch.bfloat16, device=cuda_if_available())
    y = F.gelu(x)  # GELU(x) = 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))

    bytes = (2 * n) + (2 * n)  # Read x, write y (bf16 is 2 bytes/float)
    flops = 20 * n  # tanh can approximated in various ways (e.g., polynomial)

    arithmetic_intensity = flops / bytes  # @inspect arithmetic_intensity
```

**02 · 判断是否仍受带宽限制**　L499–504

```python
    h100_accelerator_intensity = h100_flop_per_sec / h100_bytes_per_sec  # @inspect h100_accelerator_intensity
    assert arithmetic_intensity < h100_accelerator_intensity

    text("Note that GeLU does more work than ReLU per byte moved, so it has higher arithmetic intensity.")
    text("But still memory-bound!")
    text("In other words, ReLU is not faster than GeLU (when doing things in an isolated way).")
```

**讲义英文节选**

> Note that GeLU does more work than ReLU per byte moved, so it has higher arithmetic intensity. But still memory-bound!

**中文对照**　GELU 每搬一字节做的运算比 ReLU 多，因此算术强度更高，但仍可能受带宽限制。

**中文补充**　GELU 在 0 附近比较平滑，计算比简单截断复杂。若输入和输出都是 BF16，两者仍然都是每个元素读写约 4 字节。

**算一遍**　按每元素约 20 次运算估算，GELU 强度为 20 ÷ 4 = 5 FLOP/字节。它高于 ReLU，但仍远小于 295.4。

**留意**　20 次运算是课堂为理解数量级采用的假设，具体次数与实现有关。即便同属带宽受限，两者实测时间也未必完全相同。

**用英语复述**　Extra arithmetic may have little effect when memory traffic dominates.  
数据搬运主导耗时时，多做一些运算可能影响很小。

---

## 29　点积和矩阵乘向量慢在哪里？

**Dot product and GEMV**　·　[▶ 49:45–51:21](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=2985s)　·　[原讲义 L516、520、532、536](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=303)

**课堂代码**

**01 · 统计两个向量做点积的开销**　L507–520

```python
def arithmetic_intensity_dot_product():
    n = 1024
    x = torch.ones(n, dtype=torch.bfloat16, device=cuda_if_available())
    w = torch.ones(n, dtype=torch.bfloat16, device=cuda_if_available())
    y = x @ w

    bytes = (2 * n) + (2 * n) + 2  # Read x, read w, write y
    flops = 2 * n - 1  # n multiplications, n-1 additions

    arithmetic_intensity = flops / bytes  # ~1/2 @inspect arithmetic_intensity

    h100_accelerator_intensity = h100_flop_per_sec / h100_bytes_per_sec  # @inspect h100_accelerator_intensity
    assert arithmetic_intensity < h100_accelerator_intensity
    text("Memory-bound!")
```

**02 · 把一个向量换成矩阵再计算**　L523–536

```python
def arithmetic_intensity_matrix_vector_product():
    n = 1024
    x = torch.ones(n, dtype=torch.bfloat16, device=cuda_if_available())
    w = torch.ones(n, n, dtype=torch.bfloat16, device=cuda_if_available())
    y = x @ w

    bytes = (2 * n) + (2 * n * n) + (2 * n)  # Read x, read w, write y
    flops = n * (2 * n - 1)  # n dot-products

    arithmetic_intensity = flops / bytes  # ~1 @inspect arithmetic_intensity

    h100_accelerator_intensity = h100_flop_per_sec / h100_bytes_per_sec  # @inspect h100_accelerator_intensity
    assert arithmetic_intensity < h100_accelerator_intensity
    text("Memory-bound!")
```

**讲义英文节选**

> Dot product · arithmetic_intensity = flops / bytes  # ~1/2. Matrix-vector product · arithmetic_intensity = flops / bytes  # ~1. Memory-bound!

**中文对照**　点积的算术强度约为 0.5，矩阵乘向量约为 1。两者都容易受到内存带宽限制。

**中文补充**　长度为 n 的两个 BF16 向量做点积，要读 4n 字节，约做 2n 次运算。换成 n×n 的矩阵乘一个向量，向量可以多次复用，但权重矩阵大多只读一次、用一次。

**算一遍**　点积强度约 2n/(4n+2) → 0.5。矩阵乘向量约 2n²/(2n²+4n) → 1。它们都远低于课堂的硬件分界值。

**留意**　输出也需要写回。点积输出只有一个数，矩阵乘向量输出 n 个数。n 足够大时，权重的读取量占了大头。

**用英语复述**　A single vector offers little opportunity to reuse matrix weights.  
只处理一个向量时，矩阵中的权重很少能重复利用。

---

## 30　矩阵乘矩阵为什么更能用足 GPU？

**Data reuse**　·　[▶ 51:21–52:25](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=3081s)　·　[原讲义 L551、553](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=332)

**课堂代码**

**01 · 对两个方阵计算算术强度**　L538–547

```python
def arithmetic_intensity_matmul():
    n = 1024
    x = torch.ones(n, n, dtype=torch.bfloat16, device=cuda_if_available())
    w = torch.ones(n, n, dtype=torch.bfloat16, device=cuda_if_available())
    y = x @ w

    bytes = (2 * n * n) + (2 * n * n) + (2 * n * n)  # Read x, read w, write y
    flops = n * n * (2 * n - 1)  # n^2 dot products

    arithmetic_intensity = flops / bytes  # ~n/3 @inspect arithmetic_intensity
```

**02 · 检查是否越过硬件分界值**　L549–553

```python
    h100_accelerator_intensity = h100_flop_per_sec / h100_bytes_per_sec  # @inspect h100_accelerator_intensity
    assert arithmetic_intensity > h100_accelerator_intensity
    text("Finally, compute-bound!")

    text("As long as we have large matrices, we're compute-bound (saturating the accelerator).")
```

**讲义英文节选**

> Finally, compute-bound! As long as we have large matrices, we're compute-bound (saturating the accelerator).

**中文对照**　矩阵足够大时，计算可能成为主要限制。

**中文补充**　两张 n×n 的 BF16 矩阵相乘，若各从显存读取一次，结果写回一次，流量约为 6n² 字节。运算量却有约 2n³ FLOPs。矩阵越大，每次读进来的数越有机会反复使用。

**算一遍**　强度约为 2n³/(6n²) = n/3。n=256 时约 85，n=1,024 时约 341。后者已经跨过 295.4 这条线。

**跟练示例**

```python
for n in (256, 512, 1024, 2048):
    flops = 2 * n**3
    traffic = 3 * n**2 * 2
    print(n, round(flops / traffic, 1))
```

**留意**　这是理想数据复用下的模型。缓存容量、分块方式、矩阵形状和硬件指令都会影响实际表现。超过分界值并不保证一定跑满。

**用英语复述**　Large matrix products can reuse values across many output entries.  
大型矩阵乘法可以在多个输出元素之间重复利用输入值。

---

## 31　为什么训练和逐字生成的速度不同？

**Prefill and decode**　·　[▶ 52:25–55:49](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=3145s)　·　[原讲义 L554、555](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=334)

**课堂代码**

**01 · 单个向量乘权重矩阵**　L523–536

```python
def arithmetic_intensity_matrix_vector_product():
    n = 1024
    x = torch.ones(n, dtype=torch.bfloat16, device=cuda_if_available())
    w = torch.ones(n, n, dtype=torch.bfloat16, device=cuda_if_available())
    y = x @ w

    bytes = (2 * n) + (2 * n * n) + (2 * n)  # Read x, read w, write y
    flops = n * (2 * n - 1)  # n dot-products

    arithmetic_intensity = flops / bytes  # ~1 @inspect arithmetic_intensity

    h100_accelerator_intensity = h100_flop_per_sec / h100_bytes_per_sec  # @inspect h100_accelerator_intensity
    assert arithmetic_intensity < h100_accelerator_intensity
    text("Memory-bound!")
```

**02 · 多个位置一起计算时能否复用权重**　L538–557

```python
def arithmetic_intensity_matmul():
    n = 1024
    x = torch.ones(n, n, dtype=torch.bfloat16, device=cuda_if_available())
    w = torch.ones(n, n, dtype=torch.bfloat16, device=cuda_if_available())
    y = x @ w

    bytes = (2 * n * n) + (2 * n * n) + (2 * n * n)  # Read x, read w, write y
    flops = n * n * (2 * n - 1)  # n^2 dot products

    arithmetic_intensity = flops / bytes  # ~n/3 @inspect arithmetic_intensity

    h100_accelerator_intensity = h100_flop_per_sec / h100_bytes_per_sec  # @inspect h100_accelerator_intensity
    assert arithmetic_intensity > h100_accelerator_intensity
    text("Finally, compute-bound!")

    text("As long as we have large matrices, we're compute-bound (saturating the accelerator).")
    text("Training Transformers involves big matrix multiplications")
    text("Matrix-vector product is what happens during inference, which is why inference is memory-bound.")

    text("Note: arithmetic/accelerator intensity depends on the precision (bf16 versus fp32)")
```

**讲义英文节选**

> Training Transformers involves big matrix multiplications Matrix-vector product is what happens during inference, which is why inference is memory-bound.

**中文对照**　训练 Transformer 常做大型矩阵乘法。生成时常遇到矩阵乘向量，因此容易受到显存带宽限制。

**中文补充**　训练时很多位置可以一起乘同一块权重。生成新 token 时，单个请求通常要等上一个 token 确定后才能继续。读取大块权重后，可能只为这一个位置做运算。

**例子与应用**　同一份权重一次服务 16 条请求，可以增加复用，提高总吞吐量。但如果需要等待凑批，单个用户的等待时间也可能增加。

**留意**　推理也分阶段。处理整段提示词叫 prefill，通常更像大矩阵乘法。逐步输出叫 decode，小批量时更容易受带宽限制。长上下文还需关注 KV 缓存的读写。

**用英语复述**　Batching lets several requests share a read of the same weights.  
批处理能让多条请求共用一次权重读取。

---

## 32　Roofline 图应该从哪儿读？

**Roofline model**　·　[▶ 55:49–57:05](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=3349s)　·　[原讲义 L561、565](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=340)

**课堂代码**

**01 · 对照图中的横轴、曲线和折点**　L560–567

```python
def roofline_plots():
    text("We can visualize the relationship between arithmetic intensity and performance using roofline plots.")
    image("https://jax-ml.github.io/scaling-book/assets/img/roofline-improved-1400.webp", width=600)
    text("- Each slice on the x-axis is a particular computation (with some arithmetic intensity)")
    text("- Each piecewise linear function corresponds to a particular hardware")
    text("- Kink is the accelerator intensity (transition from memory-bound to compute-bound)")

    link("https://jax-ml.github.io/scaling-book/roofline/")
```

**讲义英文节选**

> We can visualize the relationship between arithmetic intensity and performance using roofline plots. Kink is the accelerator intensity (transition from memory-bound to compute-bound)

**中文对照**　屋顶线图展示算术强度和性能之间的关系。曲线折点对应硬件从带宽受限转向算力受限的分界。

![屋顶线与算术强度](images/figure-08.webp)

**中文补充**　先在横轴找到任务每个字节能做的运算数，再向上看到对应硬件曲线。斜线部分的上限等于带宽乘算术强度，水平部分的上限由峰值算力决定。

**算一遍**　假设任务强度为 10 FLOP/字节，带宽 3.35 TB/s 对应 33.5 TFLOP/s。它小于 989.5 TFLOP/s，取较小值作为理论上限。

**留意**　图中的具体硬件曲线用来学习读图。下面的数值另用本讲 H100 参数计算。若实测点远低于上限，可能还存在并行度不足或调度开销。

**用英语复述**　The lower of the two ceilings sets the performance bound.  
两个性能上限中较低的那个决定最终上限。

---

## 33　把单个矩阵乘法堆成网络

**Network depth**　·　[▶ 57:05–59:10](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=3425s)　·　[原讲义 L572](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=351)

**课堂代码**

**01 · 构造网络、核对参数量并执行前向**　L570–585

```python
def deep_linear_network():
    image("images/deep-network.png", width=700)
    text("Consider a deep network with L layers and D-dimensional inputs, activations, and outputs.")

    # Define the network
    D = 8  # Dimensionality of input, activations, and output
    L = 3  # Number of layers
    model = DeepNetwork(dim=D, num_layers=L).to(cuda_if_available())

    num_parameters = get_num_parameters(model)  # @inspect num_parameters @stepover
    assert num_parameters == (D * D) * L

    # Run the model on a batch of data
    B = 4  # Batch size
    x = torch.randn(B, D, device=cuda_if_available())  # @inspect x
    y = model(x)  # @inspect y
```

**02 · 查看单层的权重和激活**　L588–597

```python
class Block(nn.Module):
    """Simple block that applies a linear transformation followed by a ReLU nonlinearity."""
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim, dim) / np.sqrt(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x @ self.weight  # Linear
        x = F.relu(x)        # Activation
        return x
```

**03 · 将各层依次串联**　L600–610

```python
class DeepNetwork(nn.Module):
    """Map `dim`-vector to a `dim`-vector."""
    def __init__(self, dim: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([Block(dim) for i in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply all the layers sequentially
        for layer in self.layers:
            x = layer(x)  # @stepover
        return x
```

**04 · 统计模型参数**　L876–877

```python
def get_num_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters())
```

**讲义英文节选**

> Consider a deep network with L layers and D-dimensional inputs, activations, and outputs.

**中文对照**　考虑一个有 L 层的深度网络。输入、各层激活和输出都是 D 维。

![课堂使用的多层神经网络](images/figure-09.png)

**中文补充**　课堂网络每层先乘一块 D×D 的权重，再做 ReLU。每层都有自己的权重，ReLU 本身没有可训练参数。输入有 B 行时，每层输出仍是 B×D。

**算一遍**　D=8、L=3 时，不带偏置的网络共有 3×8×8 = **192 个参数**。把批大小从 4 改到 8，参数量不变，激活数据量约翻倍。

**跟练示例**

```python
from torch import nn
net = nn.Sequential(*[
    nn.Sequential(nn.Linear(8, 8, bias=False), nn.ReLU())
    for _ in range(3)
])
assert sum(p.numel() for p in net.parameters()) == 192
```

**留意**　PyTorch 中把多个模块放进 nn.ModuleList，框架才能通过父模型找到它们的参数。只放进普通 Python 列表，可能导致优化器遗漏这些层。

**用英语复述**　Adding layers increases the number of weights in this network.  
这个网络的层数增加时，权重数量也会增加。

---

## 34　调用 backward 后，梯度怎么来的？

**Autograd**　·　[▶ 59:10–60:08](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=3550s)　·　[原讲义 L357、363](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=396)

**课堂代码**

**01 · 建立输入和权重，计算预测与损失**　L350–361

```python
def gradients_basics():
    text("So far, we've constructed tensors (which correspond to either parameters or data) and passed them through operations (forward).")
    text("Now, we're going to compute the gradient (backward).")

    text("As a simple example, let's consider the simple linear model:")
    text("y = 0.5 (x * w - 5)^2")

    text("Forward pass: compute loss")
    x = torch.tensor([1., 2, 3])
    w = torch.tensor([1., 1, 1], requires_grad=True)  # Want gradient
    pred_y = x @ w
    loss = 0.5 * (pred_y - 5).pow(2)
```

**02 · 反向传播并检查梯度**　L363–368

```python
    text("Backward pass: compute gradients")
    loss.backward()
    assert loss.grad is None
    assert pred_y.grad is None
    assert x.grad is None
    assert torch.equal(w.grad, torch.tensor([1, 2, 3]))  # @inspect w.grad
```

**讲义英文节选**

> Forward pass: compute loss · Backward pass: compute gradients

**中文对照**　前向传播计算损失，反向传播计算梯度。

**中文补充**　输入 x=(1,2,3)，权重 w=(1,1,1)。点积得到预测值 6，目标是 5。损失为 0.5×(6−5)²=0.5。预测比目标高 1，损失对预测的导数就是 1。

**例子与应用**　若把目标改成 7，预测仍为 6，误差变成 −1，梯度变成 (−1,−2,−3)。损失大小和刚才一样，更新方向却相反。

**跟练示例**

```python
x = torch.tensor([1., 2., 3.])
w = torch.ones(3, requires_grad=True)
loss = 0.5 * (x @ w - 5)**2
loss.backward()
print(w.grad)  # tensor([1., 2., 3.])
```

**留意**　再乘上预测对各个权重的导数，也就是对应输入值，就得到 w.grad。默认情况下，需要梯度的叶子张量会保留梯度，中间结果一般不会自动保留。

**用英语复述**　The gradient tells us how a small change in a weight affects the loss.  
梯度说明权重发生微小变化时，损失会怎样变化。

---

## 35　反向传播为什么要保留中间结果？

**Saved activations**　·　[▶ 60:08–62:00](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=3608s)　·　[原讲义 L379、395](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=414)

**课堂代码**

**01 · 准备两层网络的输入和权重**　L371–382

```python
def gradients_flops():
    text("Let us count the FLOPs for computing gradients.")

    image("images/deep-network.png", width=700)

    B = 1024  # Number of points
    D = 256   # Dimension

    text("Define a simplified model (2-layer linear network):")
    x = torch.ones(B, D, device=cuda_if_available())
    w1 = torch.randn(D, D, device=cuda_if_available(), requires_grad=True)
    w2 = torch.randn(D, D, device=cuda_if_available(), requires_grad=True)
```

**02 · 完成前向并保留中间梯度**　L384–392

```python
    # Forward pass
    h1 = einsum(x, w1, "batch in, in out -> batch out")  # x @ w1
    h2 = einsum(h1, w2, "batch in, in out -> batch out")  # h1 @ w2
    loss = (h2.mean() - 0)**2  # Regress everything to 0 (arbitrary)

    # Backward pass
    h1.retain_grad()  # For debugging
    h2.retain_grad()  # For debugging
    loss.backward()
```

**讲义英文节选**

> Define a simplified model (2-layer linear network): Let's focus on the second layer h1 --w2--> h2.

**中文对照**　先定义一个简化的两层线性网络，再把注意力放到从 h1 经过 w2 得到 h2 的第二层。

**中文补充**　设第一层 h1=XW1，第二层 h2=h1W2。反向时，已知最终损失对 h2 的影响，还得知道当时输入了什么 h1，才能算 W2 应该往哪个方向调整。

**例子与应用**　若 h1 的形状为 (4,8)，W2 为 (8,3)，则 h2 为 (4,3)。更新 W2 需要得到同样为 (8,3) 的梯度，继续往前传还要得到 (4,8) 的梯度。

**留意**　这就是激活值占显存的原因之一。推理通常无需为反向保留整条计算链，但自回归推理可能另外保存 KV 缓存。

**用英语复述**　The backward pass needs information from the forward pass.  
反向传播需要用到前向传播留下的信息。

---

## 36　用形状推导两个梯度公式

**Matrix gradients**　·　[▶ 62:00–65:00](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=3720s)　·　[原讲义 L402、403、404](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=429)

**课堂代码**

**01 · 建立两层网络，取得自动求导结果**　L371–392

```python
def gradients_flops():
    text("Let us count the FLOPs for computing gradients.")

    image("images/deep-network.png", width=700)

    B = 1024  # Number of points
    D = 256   # Dimension

    text("Define a simplified model (2-layer linear network):")
    x = torch.ones(B, D, device=cuda_if_available())
    w1 = torch.randn(D, D, device=cuda_if_available(), requires_grad=True)
    w2 = torch.randn(D, D, device=cuda_if_available(), requires_grad=True)

    # Forward pass
    h1 = einsum(x, w1, "batch in, in out -> batch out")  # x @ w1
    h2 = einsum(h1, w2, "batch in, in out -> batch out")  # h1 @ w2
    loss = (h2.mean() - 0)**2  # Regress everything to 0 (arbitrary)

    # Backward pass
    h1.retain_grad()  # For debugging
    h2.retain_grad()  # For debugging
    loss.backward()
```

**02 · 推导并校验输入梯度**　L394–407

```python
    text("## Zoom in on one layer")
    text("Let's focus on the second layer h1 --w2--> h2.")

    text("**Forward pass**: Recall the number of forward FLOPs (bf16): ")
    num_forward_flops = 2 * B * D * D   # @inspect num_forward_flops

    text("**Backward pass**: How many FLOPs is running the backward pass?")

    text("We need to compute:")
    text("- h1.grad = d loss / d h1")
    text("- w2.grad = d loss / d w2")

    h1_grad = einsum(h2.grad, w2, "batch out, in out -> batch in")
    assert torch.allclose(h1.grad, h1_grad)
```

**03 · 校验权重梯度并统计反向开销**　L409–412

```python
    w2_grad = einsum(h2.grad, h1, "batch out, batch in -> in out")
    assert torch.allclose(w2.grad, w2_grad)

    num_backward_flops = (2 * B * D * D) + (2 * B * D * D)  # @inspect num_backward_flops
```

**讲义英文节选**

> We need to compute: · h1.grad = d loss / d h1 · w2.grad = d loss / d w2

**中文对照**　要算两样东西，分别是损失对输入激活 h1 的梯度，以及损失对权重 w2 的梯度。

**中文补充**　把当前层写成 Y=XW，令 G 为损失对 Y 的梯度。每个输入特征会影响多个输出，所以用 G 乘 W 的转置汇总。每个权重在多条样本中共用，所以还要沿批次把贡献加起来。

**例子与应用**　输入梯度 dX = G @ W.T，形状 (B,K)×(K,D) → (B,D)。权重梯度 dW = X.T @ G，形状 (D,B)×(B,K) → (D,K)。

**跟练示例**

```python
x = torch.randn(4, 8, requires_grad=True)
w = torch.randn(8, 3, requires_grad=True)
g = torch.randn(4, 3)
(x @ w).backward(g)
assert torch.allclose(x.grad, g @ w.T)
assert torch.allclose(w.grad, x.T @ g)
```

**留意**　X 是 B×D，W 是 D×K，G 是 B×K。梯度一定和被求导的对象同形。先检查形状，再依据链式法则确认数值。

**用英语复述**　A gradient has the same shape as the quantity it belongs to.  
梯度和被求导的张量形状一致。

---

## 37　终于能解释训练公式 6NT

**Training FLOPs**　·　[▶ 65:00–67:05](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=3900s)　·　[原讲义 L420、421、422](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=441)

**课堂代码**

**01 · 从两层网络得到前向与反向结果**　L371–392

```python
def gradients_flops():
    text("Let us count the FLOPs for computing gradients.")

    image("images/deep-network.png", width=700)

    B = 1024  # Number of points
    D = 256   # Dimension

    text("Define a simplified model (2-layer linear network):")
    x = torch.ones(B, D, device=cuda_if_available())
    w1 = torch.randn(D, D, device=cuda_if_available(), requires_grad=True)
    w2 = torch.randn(D, D, device=cuda_if_available(), requires_grad=True)

    # Forward pass
    h1 = einsum(x, w1, "batch in, in out -> batch out")  # x @ w1
    h2 = einsum(h1, w2, "batch in, in out -> batch out")  # h1 @ w2
    loss = (h2.mean() - 0)**2  # Regress everything to 0 (arbitrary)

    # Backward pass
    h1.retain_grad()  # For debugging
    h2.retain_grad()  # For debugging
    loss.backward()
```

**02 · 比较一层的前向和两次反向乘法**　L394–412

```python
    text("## Zoom in on one layer")
    text("Let's focus on the second layer h1 --w2--> h2.")

    text("**Forward pass**: Recall the number of forward FLOPs (bf16): ")
    num_forward_flops = 2 * B * D * D   # @inspect num_forward_flops

    text("**Backward pass**: How many FLOPs is running the backward pass?")

    text("We need to compute:")
    text("- h1.grad = d loss / d h1")
    text("- w2.grad = d loss / d w2")

    h1_grad = einsum(h2.grad, w2, "batch out, in out -> batch in")
    assert torch.allclose(h1.grad, h1_grad)

    w2_grad = einsum(h2.grad, h1, "batch out, batch in -> in out")
    assert torch.allclose(w2.grad, w2_grad)

    num_backward_flops = (2 * B * D * D) + (2 * B * D * D)  # @inspect num_backward_flops
```

**03 · 推广到全部层并得出 6NT**　L414–425

```python
    text("Note that the backward pass is 2x more expensive than the forward pass.")

    text("## Consider all layers")
    text("This was just for w2, need to apply it to all parameters in the network.")

    text("Putting it togther:")
    text("- Forward pass: 2 (# data points) (# parameters) FLOPs")
    text("- Backward pass: 4 (# data points) (# parameters) FLOPs")
    text("- Total: 6 (# data points) (# parameters) FLOPs")

    text("This is for multilayer perceptrons (MLPs)")
    text("...but it turns out to be a good approximation for Transformers for short context lengths as well.")
```

**讲义英文节选**

> Forward pass: 2 (# data points) (# parameters) FLOPs · Backward pass: 4 (# data points) (# parameters) FLOPs · Total: 6 (# data points) (# parameters) FLOPs

**中文对照**　前向约需 2 倍数据量乘参数量。反向约需 4 倍，合计约为 6 倍。

**中文补充**　前向做一次矩阵乘法，反向分别为输入和权重做两次规模相近的矩阵乘法。于是每个参数、每个 token 的主要工作约为 2+2+2=6 次浮点运算。

**算一遍**　10 亿参数的模型训练 20 亿个 token，计算量约为 6×10⁹×2×10⁹ = 1.2×10¹⁹ FLOPs。回看第 3 页，就能从头复算训练天数。

**留意**　估算单步时，T 指该步实际处理的 token 数。估算整次训练时，T 才指整个训练过程的 token 数。长序列注意力、激活重算和优化器更新等可能带来额外工作。

**用英语复述**　Two backward matrix products usually accompany one forward product.  
一次前向矩阵乘法通常对应两次反向矩阵乘法。

---

## 38　优化器为什么也要占显存？

**Optimizer state**　·　[▶ 67:05–69:05](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=4025s)　·　[原讲义 L624、657](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=458)

**课堂代码**

**01 · 构建网络与 AdaGrad 优化器**　L613–628

```python
def optimizer():
    text("Recall our deep network.")
    B = 2  # Batch size
    D = 4  # Dimensionality of input, activations, and output
    L = 3  # Number of layers
    model = DeepNetwork(dim=D, num_layers=L).to(cuda_if_available())  # @stepover

    text("Let's define the AdaGrad optimizer")
    text("- momentum = SGD + exponential averaging of grad")
    text("- AdaGrad = SGD + averaging by grad^2")
    text("- RMSProp = AdaGrad + exponentially averaging of grad^2")
    text("- Adam = RMSProp + momentum")

    text("AdaGrad "), link(adagrad_2011)
    optimizer = AdaGrad(model.parameters(), lr=0.01)  # @stepover
    state = model.state_dict()  # @inspect state
```

**02 · 计算梯度、更新并读取状态**　L630–642

```python
    text("Compute gradients")
    x = torch.randn(B, D, device=cuda_if_available())
    y = torch.tensor([4., 5.], device=cuda_if_available())
    pred_y = model(x).mean()  # @stepover
    loss = F.mse_loss(input=pred_y, target=y)
    loss.backward()

    # Take a step
    optimizer.step()
    optimizer_state = {i: dict(p_state) for i, (p, p_state) in enumerate(optimizer.state.items())}  # @inspect optimizer_state

    # Free up the memory
    optimizer.zero_grad(set_to_none=True)
```

**03 · 查看完整的 AdaGrad 实现**　L676–696

```python
class AdaGrad(torch.optim.Optimizer):
    def __init__(self, params: Iterable[nn.Parameter], lr: float = 0.01):
        super(AdaGrad, self).__init__(params, dict(lr=lr))

    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                # Optimizer state
                state = self.state[p]
                grad = p.grad.data

                # Get squared gradients g2 = sum_{i<t} g_i^2
                g2 = state.get("g2", torch.zeros_like(grad))

                # Update optimizer state
                g2 += torch.square(grad)
                state["g2"] = g2

                # Update parameters
                p.data -= lr * grad / torch.sqrt(g2 + 1e-5)
```

**讲义英文节选**

> Adam = RMSProp + momentum Customary to use fp32 for stability (accumulating averages over powers over many steps)

**中文对照**　Adam 结合了类似 RMSProp 的自适应缩放和动量。为了长期稳定地累积统计量，常用 FP32 保存状态。

**中文补充**　普通 SGD 根据当前梯度更新参数。AdaGrad 为每个参数累积过去的梯度平方和。Adam 则记两份会随时间衰减的统计量，分别追踪梯度的方向和平方的大小。

**算一遍**　一个参数的一份 FP32 历史记录占 4 字节。10 亿个参数保存两份这样的记录就需要约 8 GB，可能比低精度权重本身大得多。

**留意**　Adam 还包含偏差修正等细节。讲义里的短式用于解释思路。AdamW 把权重衰减和梯度更新解耦，通常仍要保留这两份状态。

**用英语复述**　Adam tracks a moving average of gradients and of squared gradients.  
Adam 分别跟踪梯度和梯度平方的移动平均值。

---

## 39　怎样列一张不会重复计费的显存表？

**Memory breakdown**　·　[▶ 69:05–72:04](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=4145s)　·　[原讲义 L658](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=506)

**课堂代码**

**01 · 确认批次大小、层数和模型宽度**　L613–628

```python
def optimizer():
    text("Recall our deep network.")
    B = 2  # Batch size
    D = 4  # Dimensionality of input, activations, and output
    L = 3  # Number of layers
    model = DeepNetwork(dim=D, num_layers=L).to(cuda_if_available())  # @stepover

    text("Let's define the AdaGrad optimizer")
    text("- momentum = SGD + exponential averaging of grad")
    text("- AdaGrad = SGD + averaging by grad^2")
    text("- RMSProp = AdaGrad + exponentially averaging of grad^2")
    text("- Adam = RMSProp + momentum")

    text("AdaGrad "), link(adagrad_2011)
    optimizer = AdaGrad(model.parameters(), lr=0.01)  # @stepover
    state = model.state_dict()  # @inspect state
```

**02 · 逐项计算模型状态和激活的大小**　L644–661

```python
    text("## Memory")

    # Parameters
    parameter_memory = 2 * (D * D * L)  # (2 bytes for bf16) @inspect parameter_memory

    # Activations
    activation_memory = 2 * B * D * L  # (2 bytes for bf16) @inspect activation_memory

    # Gradients
    gradient_memory = 2 * parameter_memory  # (2 bytes for bf16) @inspect gradient_memory

    # Optimizer states
    optimizer_state_memory = 4 * parameter_memory  # (4 bytes for fp32) @inspect optimizer_state_memory
    text("Customary to use fp32 for stability (accumulating averages over powers over many steps)")
    text("4 bytes/parameter for storing second moments, Adam requires 8 bytes/parameter for storing first and second moments")

    # Putting it all together
    total_memory = parameter_memory + activation_memory + gradient_memory + optimizer_state_memory  # @inspect total_memory
```

**03 · 统计单步计算量并延伸到 Transformer**　L663–673

```python
    text("## Compute (for one step)")
    num_parameters = D * D * L
    flops = 6 * B * num_parameters  # @inspect flops

    text("## Transformers")

    text("The accounting for a Transformer is more complicated, but the same idea.")
    text("Assignment 1 will ask you to do that.")

    text("Blog post describing memory usage for Transformer training "), article_link("https://erees.dev/transformer-memory/")
    text("Blog post descibing FLOPs for a Transformer: "), article_link("https://www.adamcasson.com/posts/transformer-flops")
```

**讲义英文节选**

> 4 bytes/parameter for storing second moments, Adam requires 8 bytes/parameter for storing first and second moments

**中文对照**　每个参数保存一份二阶统计量需要 4 字节。Adam 保存一阶和二阶两份统计量，共需 8 字节。

**中文补充**　令 N 是参数个数。按 BF16 权重和梯度计算，两者各为 2N 字节。再加 FP32 状态，AdaGrad 总计约 8N 字节，Adam 约 12N 字节。激活值另算。

**算一遍**　简化网络若每层存一份 BF16 激活，再加约 2BDL 字节。取 B=4、D=8、L=3，N=192，Adam 状态连同权重和梯度占 2,304 字节，激活另占约 192 字节。

**跟练示例**

```python
B, D, L = 4, 8, 3
N = D * D * L
print((2+2+4+4)*N + 2*B*D*L)  # 2496 字节
```

**留意**　讲义代码中 parameter_memory 已经是字节数，后面又乘了系数，与文字的每参数口径有出入。这里统一从参数个数 N 起算。若实际梯度是 FP32，要把梯度一项改为 4N。

**用英语复述**　Use the parameter count as the starting point for every term.  
对每一类与参数有关的存储，都从参数个数重新算起。

---

## 40　串起来看一次完整的参数更新

**Training loop**　·　[▶ 72:04–72:30](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=4324s)　·　[原讲义 L723、727、730、731](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=548)

**课堂代码**

**01 · 构造样本生成器、模型与优化器**　L699–714

```python
def train_loop():
    # True linear function with weights (0, 1, 2, ..., D-1)
    D = 16  # Dimensionality
    true_w = torch.arange(D, dtype=torch.float32, device=cuda_if_available())

    # Data loader that generates (x, y) pairs
    B = 4  # Batch size
    def get_batch() -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.randn(B, D).to(cuda_if_available())
        true_y = x @ true_w
        return (x, true_y)

    # Define the model and optimizer
    L = 2  # Number of layers
    model = DeepNetwork(dim=D, num_layers=L).to(cuda_if_available())
    optimizer = AdaGrad(model.parameters(), lr=0.01)
```

**02 · 完整执行取数、前向、反向和更新**　L716–731

```python
    # Train!
    num_train_steps = 10
    for t in range(num_train_steps):
        # Get data
        x, y = get_batch()

        # Forward (compute loss)
        pred_y = model(x).mean()
        loss = F.mse_loss(pred_y, y)

        # Backward (compute gradients)
        loss.backward()

        # Update parameters
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
```

**讲义英文节选**

> Forward (compute loss) → Backward (compute gradients) → Update parameters

**中文对照**　前向计算损失，反向计算梯度，再由优化器更新参数。

**中文补充**　老师在这里略过了完整循环。补看最小流程，先清除上一次更新留下的梯度，再预测和计算损失，调用 backward 计算梯度，最后由优化器执行 step 更新参数。

**例子与应用**　先用单个样本反复训练，观察损失是否整体下降。若始终不变，检查参数是否交给了优化器，梯度是否为空，以及是否真的执行了 step。

**跟练示例**

```python
model = torch.nn.Linear(3, 1)
opt = torch.optim.SGD(model.parameters(), lr=0.01)
x, y = torch.ones(4, 3), torch.ones(4, 1)
opt.zero_grad(set_to_none=True)
loss = (model(x) - y).square().mean()
loss.backward()
opt.step()
```

**留意**　课堂中 model(x).mean() 会对整个批次取平均，和向量标签相减时会发生广播。跟练示例让预测与标签形状一致。

**用英语复述**　The optimizer applies the update after gradients have been computed.  
梯度算完后，优化器才执行参数更新。

---

## 41　显存一次只放得下 256 条，怎么训练 1,024 条？

**Gradient accumulation**　·　[▶ 72:30–73:35](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=4350s)　·　[原讲义 L742、743、744](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=952)

**课堂代码**

**01 · 估算整批的激活大小**　L734–740

```python
def gradient_accumulation():
    text("Large batch sizes: improve training stability")
    text("However, activation memory scales with batch size, so might run out.")
    B = 1024
    L = 16
    D = 1024
    activation_memory = B * L * D  # @inspect activation_memory
```

**02 · 改成微批次并比较占用**　L741–746

```python
    text("Gradient accumulation:")
    text("- Compute gradient on micro batches")
    text("- Accumulate the gradients (don't zero it out)")
    text("- Every batch_size / micro_batch_size steps, update the parameters and zero out the gradients")
    micro_batch_size = 256
    activation_memory = micro_batch_size * L * D  # @inspect activation_memory
```

**讲义英文节选**

> Compute gradient on micro batches · Accumulate the gradients (don't zero it out) · Every batch_size / micro_batch_size steps, update the parameters and zero out the gradients

**中文对照**　分别计算各个微批次的梯度。中间保留梯度，攒够一整个批次后才更新参数并清空梯度。

**中文补充**　把 1,024 条样本分为 4 组，每组 256 条。每组算完就反向，释放这组计算图的中间值，参数梯度则继续累加。最终只更新一次。

**例子与应用**　若四组平均梯度分别为 2、4、6、8，大批次平均梯度是 5。直接相加得到 20，除以 4 才能恢复正确尺度。

**跟练示例**

```python
# 沿用第 40 页的 model 和 opt
x, y = torch.randn(1024, 3), torch.randn(1024, 1)
opt.zero_grad(set_to_none=True)
for a, b in zip(x.chunk(4), y.chunk(4)):
    loss = (model(a) - b).square().mean()
    (loss / 4).backward()
opt.step()
```

**留意**　当四组等大且每组损失都已取均值，每次反向前把损失除以 4。若每组有效 token 数不同，应按有效数量加权。批归一化等跨样本操作也会影响等价性。

**用英语复述**　Four smaller backward passes can feed a single optimizer step.  
四次小批次反向传播可以合并为一次优化器更新。

---

## 42　激活检查点到底省了什么？

**Activation checkpointing**　·　[▶ 73:35–75:06](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=4415s)　·　[原讲义 L769、770、771](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=974)

**课堂代码**

**01 · 记录普通网络的峰值显存**　L749–763

```python
def activation_checkpointing():
    text("For training, we need to store the activations of all layers")
    text("For inference, we don't compute gradients, so we only need to store the current layer's activations.")

    image("images/deep-network.png", width=500)
    text("The memory usage is")
    B = 64     # Batch size
    L = 16     # Number of layers
    D = 1024   # Dimensionality

    x = torch.randn(B, D, device=cuda_if_available())
    activation_memory = B * D * 2 * L  # @inspect activation_memory

    model = DeepNetwork(dim=D, num_layers=L).to(cuda_if_available())  # @stepover
    memory = get_max_memory_usage(lambda: model(x).backward())  # @inspect memory @stepover
```

**02 · 换成激活检查点并再次测量**　L765–778

```python
    text("Can we reduce this?")

    text("Activation checkpointing = gradient checkpointing = rematerialization")
    text("Key idea:")
    text("- Forward pass: keep only activations at subset of layers")
    text("- Backward pass: recompute the missing activations from the last checkpoint")
    text("Philosophy: tradeoff memory for compute")

    # Store all activations:    x g1 h1 g2 h2 g3 h3 g4 h4
    # Activation checkpointing: x    h1    h2    h3    h4

    # Define the model with checkpointing
    model = DeepNetworkCheckpointed(dim=D, num_layers=L).to(cuda_if_available())  # @stepover
    checkpointed_memory = get_max_memory_usage(lambda: model(x).backward())  # @inspect checkpointed_memory @stepover
```

**03 · 在每层前向中使用检查点**　L792–803

```python
class DeepNetworkCheckpointed(nn.Module):
    """Same as DeepNetwork, but with activation checkpointing."""
    def __init__(self, dim: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([Block(dim) for i in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply all the layers sequentially
        for layer in self.layers:
            # KEY: line: we only store activations 
            x = torch.utils.checkpoint.checkpoint(layer, x)  # @stepover
        return x
```

**04 · 查看峰值测量函数**　L805–813

```python
def get_max_memory_usage(func):
    """Measure how much memmory calling `func` uses."""
    if not torch.cuda.is_available():
        return 0  # Can't measure it without GPUs!

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    func()
    return torch.cuda.max_memory_allocated()
```

**讲义英文节选**

> Forward pass: keep only activations at subset of layers · Backward pass: recompute the missing activations from the last checkpoint · Philosophy: tradeoff memory for compute

**中文对照**　前向只保留部分层的激活，反向时从上一个检查点重算缺少的值。这样能用额外计算换取显存空间。

**中文补充**　想象有 12 道连续的算式。每做完 4 道才记一次结果。回头需要第 7 道的中间数时，就从第 4 道的结果开始往前重算。

**例子与应用**　如果显存主要花在大批量激活上，先试梯度累积。若单个微批次也被网络深度压垮，再考虑重算。两种方法可以组合使用。

**跟练示例**

```python
from torch.utils.checkpoint import checkpoint
block = torch.nn.Sequential(torch.nn.Linear(8, 8),
                            torch.nn.ReLU())
x = torch.randn(4, 8, requires_grad=True)
y = checkpoint(block, x, use_reentrant=False)
y.sum().backward()
```

**留意**　第 777 行已把 model 换成检查点模型。若输出不是标量，运行第 763、778 行时应改为 model(x).sum().backward()。

**用英语复述**　Recompute selected intermediate results when they are needed.  
需要用到某些中间结果时，再重新计算它们。

---

## 43　检查点隔几层存一次？

**Checkpoint spacing**　·　[▶ 75:06–76:16](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=4506s)　·　[原讲义 L786、787](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=980)

**课堂代码**

**01 · 比较三种激活保留方式**　L780–784

```python
    text("Can we reduce this even more, especially for deep networks (large L)?")

    # Store all layers:   | h1 h2 h3 h4 h5 h6 h7 h8 h9 |
    # Store no layers:    |                            |
    # Store some layers:  |    h3       h6          h9 |
```

**02 · 权衡存储间隔和重算成本**　L786–789

```python
    text("How frequently to checkpoint?")
    text("- If store each layer's activations, then activation memory is O(L) and no recomputation.")
    text("- If store no activations, then activation memory is O(1) and compute is O(L^2) (recompute from the start for each layer).")
    text("- If store every sqrt(L) layers, then activation memory is O(sqrt(L)) and O(sqrt(L)) recomputation, balanced.")
```

**讲义英文节选**

> How frequently to checkpoint? If store each layer's activations, then activation memory is O(L) and no recomputation.

**中文对照**　应该以多高的频率保存检查点？若保留每层的激活，内存需求随层数线性增长，反向时无需重算。

**中文补充**　假设 L 层的激活大小都差不多，每 k 层保存一个边界。长期保留约 L/k 份，反向处理一段时临时保留约 k 份。把两部分加起来，得到 L/k+k。

**算一遍**　L=100 时，每 10 层存一次，约需 10 份边界和 10 份段内激活。若每 2 层存一次，则约需 50+2 份。实际分段还要考虑层大小和耗时。

**跟练示例**

```python
from math import ceil
for k in (2, 5, 10, 20, 50):
    print(k, ceil(100/k) + k)  # 边界数 + 段长
```

**留意**　当 k 接近 √L 时，两项大致相等。这里的 √L 描述存储规模和单段长度。若各段各重算一次，所有段合计的额外前向工作仍约随 L 线性增长。

**用英语复述**　Shorter segments require more saved boundaries.  
分段越短，需要保存的边界就越多。

---

## 44　遇到新模型，先问哪四个问题？

**Review**　·　[▶ 76:16–77:25](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=4576s)　·　[原讲义 L63、66、68](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording&step=986)

**课堂代码**

**01 · 沿主函数回顾所有训练环节**　L40–60

```python
    # Memory accounting
    tensors_basics()
    tensors_memory()
    tensors_on_gpus()

    # Compute accounting
    tensor_einops()
    tensor_operations_flops()

    arithmetic_intensity()

    # Full example
    deep_linear_network()
    gradients_basics()
    gradients_flops()
    optimizer()
    train_loop()
    
    # More memory optimizations
    gradient_accumulation()
    activation_checkpointing()
```

**02 · 回顾计算量、瓶颈与显存优化**　L62–68

```python
    text("Summary:")
    text("- Everything is operations on tensors (parameters, gradients, activations, optimizer states, data)")
    text("- einops: better way to think about tensor operations")
    text("- 6 (# data points) (# parameters) FLOPs per training step")
    text("- Arithmetic intensity / roofline analysis: compute-bound or memory-bound?")
    text("- Matrix multiplications are compute-bound, elementwise operations are memory-bound")
    text("- Gradient accumulation, activation checkpointing: reduce memory to use bigger batch sizes")
```

**讲义英文节选**

> Everything is operations on tensors (parameters, gradients, activations, optimizer states, data) · Arithmetic intensity / roofline analysis: compute-bound or memory-bound? · Gradient accumulation, activation checkpointing: reduce memory to use bigger batch sizes

**中文对照**　模型训练围绕张量运算展开。用算术强度和屋顶线判断瓶颈。用梯度累积与激活检查点减少显存占用。

**中文补充**　第一，输入和权重各是什么形状？第二，峰值时哪些张量同时存在？第三，运算量和读写量各是多少？第四，当前困难是放不下、搬不动，还是算得太慢？

**例子与应用**　自测一个 7B 稠密模型训练 100B 个 token。按本讲假设，训练量约 **4.2×10²¹ FLOPs**，Adam 常驻状态连同权重、梯度约 **84 GB**。一张 80 GB 卡在加入激活之前就已放不下。

**留意**　回顾路线可以按问题选择。估算训练预算看第 3、4、37、39 页。读注意力代码看第 14 至 18 页。排查性能看第 23 至 32 页。显存不足看第 39 至 43 页。

**用英语复述**　Check shapes, storage, data movement and computation together.  
把形状、存储、数据搬运和计算放在一起分析。

---

## 资料与延伸阅读

- [Stanford CS336 课程表](https://cs336.stanford.edu/) · [第 2 讲录像](https://www.youtube.com/watch?v=kuYAsz7zspQ) · [录课版讲义及配图](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording) · [课程代码仓库](https://github.com/stanford-cs336/lectures)
- 分段时间参考 [xuhu0115 整理的英文字幕](https://github.com/xuhu0115/CS336_2026_Spring_learning_notes/tree/HEAD/caption)，部分时间取在话题切换处。英文引文取自录课版讲义，保留原有用词，省去部分列表标记和链接。第 16、29、40 页结合代码和注释整理。
- [PyTorch 张量](https://docs.pytorch.org/docs/stable/tensors.html) · [混合精度 AMP](https://docs.pytorch.org/docs/stable/amp.html) · [自动求导](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html) · [激活重算](https://docs.pytorch.org/docs/stable/checkpoint.html)
- [einops 官方教程](https://einops.rocks/1-einops-basics/) · [NVIDIA H100 规格](https://www.nvidia.com/en-us/data-center/h100/) · [Roofline 图与性能分析](https://jax-ml.github.io/scaling-book/roofline/)
- [混合精度训练论文](https://arxiv.org/abs/1710.03740) · [FP8 格式论文](https://arxiv.org/abs/2209.05433) · [减少训练显存的重算方法](https://arxiv.org/abs/1604.06174)
