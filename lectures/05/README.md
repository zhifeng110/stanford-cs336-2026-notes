# 第 05 讲　GPU、TPU 与 FlashAttention

[课程目录](../../README.md) · [观看](https://www.youtube.com/watch?v=izZba4UA7iY) · [讲义](https://github.com/stanford-cs336/lectures/blob/main/lecture_05.pdf) · [上一讲](../04/README.md) · [下一讲](../06/README.md)

把硬件看成计算单元和多级存储。GPU 从片外 HBM 取数据，在更快但更小的片上缓存、共享存储和寄存器里复用，矩阵乘法可由专用矩阵单元加速。TPU 也围绕高效矩阵运算设计，具体编程方式和互连由平台决定。算术强度是完成的 FLOPs 除以搬运的字节数。Roofline 给出性能上界 `min(计算峰值, 带宽×算术强度)`。

分块让一块数据在片上参与多次运算。融合让中间值留在片上，少写回一次大张量。FlashAttention 对 Q/K/V 分块，在线维护每行分数的最大值和归一化累计量，避免把完整 T×T 权重矩阵物化到 HBM。常规全注意力的计算量仍随 T 平方增长，收益主要来自控制中间量搬运。低精度可减小数据流量，但要按数值范围选择缩放和累加精度。

**算例。** 假设加速卡峰值 300 TFLOP/s、带宽 1.5 TB/s，分界强度约 200 FLOP/byte。强度 20 的算子，其上限约 30 TFLOP/s。若实际只有 3 TFLOP/s，要进一步看 kernel 启动、访存模式、占用率和数据规模。

> 旁白　很多性能优化看起来做了额外工作。反向时重算一块注意力分数，就可能比前向把整张分数矩阵写回显存、反向再读一遍更省时间。判断依据是额外计算的代价和省下搬运的代价。

**自测 5。** 在上述硬件上，一个强度只有 5 的算子将计算峰值翻倍后，理论带宽上限有变化吗？

原课件定位　第 10—13 页存储与 TPU，第 22—49 页性能手段，第 52 页附近 FlashAttention 分块。[原版 PDF](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_05.pdf)

<details>
<summary>展开自测答案</summary>

假设带宽不变，带宽上限仍是约 7.5 TFLOP/s。

</details>
