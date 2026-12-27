# 第 06 讲　基准测试、Triton 与算子融合

[课程目录](../../README.md) · [观看](https://www.youtube.com/watch?v=xnDHaNUvHBg) · [讲义](https://cs336.stanford.edu/lectures/?trace=lecture_06) · [上一讲](../05/README.md) · [下一讲](../07/README.md)

GPU 操作通常异步。用 CPU 计时器包住一次 GPU 调用，会主要量到提交工作所花的时间。基准应先预热，把编译和初始化成本单独记录，再用 CUDA event 或显式同步量执行时间。固定输入形状、精度、预热方式和设备状态。用 profiler 看 kernel 数量、访存和等待。大矩阵乘与小矩阵乘的瓶颈可能不同，逐元素方法还可能受 launch 固定开销限制。

Triton 代码常按一段元素、一行或一个矩阵块划分工作。通过 program ID 算索引，通过 mask 处理末尾不足整块的情况。对一行 softmax，稳定算法先求最大值 m，再算 `exp(x−m)` 和并行求和，最后归一化。一个 block 装得下整行时，中间结果可在 kernel 内复用。行变长以后，资源压力和跨块归约需要重新设计。矩阵乘接 ReLU 时，可以在输出块写回前施加 ReLU。

**算例。** N=1000，BLOCK=256。启动 4 个 program，最后一个处理下标 768—1023，用 `idx < 1000` 保护 load/store。对 softmax 等归约，mask 的填充值也必须符合运算含义，最大值归约时通常填负无穷。

> 旁白　作业做法是保留一份 PyTorch 参考，先验证正常输入、非整块尺寸和极端数值，再测性能。CUDA 和 Triton 样例依赖相应后端。换到其他加速器时仍能沿着“定位搬运、写分块、验证数值”的路线做，编译器语法和工具需要适配。

**自测 6。** 用未预热的一次计时比较 `torch.compile` 版和 eager 版 GELU，会混进哪类成本？

原课件定位　`benchmark`、`profiling`、`triton_softmax_kernel`、`matmul_relu_kernel`。[官方交互讲义](https://cs336.stanford.edu/lectures/?trace=lecture_06)

<details>
<summary>展开自测答案</summary>

可能量进图捕获、编译、初始化或自动调优成本，异步计时也可能漏掉设备运行时间。

</details>
