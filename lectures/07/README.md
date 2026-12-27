# 第 07 讲　集合通信与并行基本形式

[课程目录](../../README.md) · [观看](https://www.youtube.com/watch?v=SzpOcwdIL0Y) · [讲义](https://cs336.stanford.edu/lectures/?trace=lecture_07) · [上一讲](../06/README.md) · [下一讲](../08/README.md)

rank 指进程在通信组中的编号。All-reduce 对各 rank 的数据逐元素归约，并把完整结果交给每个 rank。Reduce-scatter 也是归约，每个 rank 只保留结果的一个分片。All-gather 把各 rank 持有的片段汇集到所有 rank。All-to-all 则让每个 rank 都能把不同片段发给不同对端，常见于 MoE 的 token 分发。

数据并行在各副本处理不同输入，聚合梯度后同步更新。若每个 rank 的有效 token 个数不同，应按有效样本总量加权，简单平均各卡的平均损失可能有偏。张量并行把一个层内的矩阵切开，各卡算局部结果再通信。流水线并行按层分阶段，把微批次依次传给下一阶段，填充和排空时会产生等待。通信时间受链路带宽、延迟、消息尺寸和分组共同影响。

**算例。** rank 0 持有 `[1,2,3,4]`，rank 1 持有 `[10,20,30,40]`。求和的 all-reduce 给两边同一个 `[11,22,33,44]`。按前后两半 reduce-scatter 后，两边分别只保留 `[11,22]`、`[33,44]`。再 all-gather 可恢复完整结果。

> 旁白　分布式训练突然卡住时，先逐 rank 核对 collective 的顺序、组、形状和 dtype。某个 rank 提前异常退出或跳过同步，其他 rank 可能仍在等。分析耗时时，要分清整组共同的通信时间和某个 rank 因为自身准备慢而产生的等待。

**自测 7。** 每卡仅需要更新自己负责的梯度分片，哪一种 collective 更贴近需求？

原课件定位　`collective_operations`、`data_parallelism_main`、`tensor_parallelism_main`、`pipeline_parallelism_main`。[官方交互讲义](https://cs336.stanford.edu/lectures/?trace=lecture_07)

<details>
<summary>展开自测答案</summary>

Reduce-scatter，会完成归约并直接留下各 rank 对应的结果分片。

</details>
