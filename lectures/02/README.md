# 第 02 讲　PyTorch、einops 与资源核算

[课程目录](../../README.md) · [观看](https://www.youtube.com/watch?v=kuYAsz7zspQ) · [讲义](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording) · [上一讲](../01/README.md) · [下一讲](../03/README.md)

[中英逐字稿](transcript.md) · [课堂代码与双语详解](bilingual.md) · [分页 PDF](bilingual.pdf) · [英文字幕](english.srt) · [离线跟读页](study.html)

逐字稿收录全部 1,425 条英文字幕，按授课顺序分成 183 段，每段附时间和中文翻译。下载 study.html 后用浏览器打开，可按时间点阅读字幕或载入本地同版录像。字幕由 [xuhu0115](https://github.com/xuhu0115/CS336_2026_Spring_learning_notes/tree/HEAD/caption) 整理，可能含识别误差。

先用形状追踪张量。批量序列用 `[B,T,D]` 表示，线性层权重若存成 `[O,D]`，输出就是 `[B,T,O]`。在 einops 中可把缩并维写在式子里，例如 `einsum(x, w, "b t d, o d -> b t o")`。每个输出元素有约 D 次乘法与 D 次加法，所以前向约需 `2×B×T×D×O` FLOPs。若输入和权重都需要梯度，线性层完整训练约是前向的三倍。以参数矩阵乘法为主的稠密模型粗估为 `6×N×D_tokens`，长序列注意力和激活重算会让估计偏离实测。

显存要分开算权重、梯度、优化器状态、激活和临时缓冲。BF16 与 FP16 都占 2 字节，BF16 保留与 FP32 相同的指数位宽，但有效精度较低。混合精度通常按算子选择输入、累加和保存精度。梯度累积用多个微批次凑出一次参数更新，等大小微批次的平均损失通常还要除以累积步数。激活检查点在反向时补算部分前向，换取显存。

**算例。** 1B 参数若使用 BF16 权重和梯度，二者各约 2 GB。若再保存两个 FP32 Adam 状态，它们共 8 GB。若有 FP32 主权重，再加 4 GB。此配置合计约 16 GB，尚未计激活或运行时缓冲。同为 AdamW，状态与参数的实际 dtype 会改变账单。

> 旁白　同一个程序可能在短序列时受权重限制，在长序列时受激活限制。发现显存告急，先测峰值和各项体积。缩微批次与开检查点主要缓解激活压力，分片参数和优化器状态属于第 8 讲的办法。

**自测 2。** 批量 token 数为 128，线性层为 1024 → 4096。一次前向约多少 FLOPs？

原课件定位　`tensors_memory`、`tensor_operations_flops`、`arithmetic_intensity`、`activation_checkpointing`。[官方交互讲义](https://cs336.stanford.edu/lectures/?trace=lecture_02)

<details>
<summary>展开自测答案</summary>

约 `2×128×1024×4096 = 1,073,741,824`，即 1.07 GFLOPs。

</details>
