# 第 10 讲　推理、KV 缓存与请求调度

[课程目录](../../README.md) · [观看](https://www.youtube.com/watch?v=EfM546A79aM) · [讲义](https://cs336.stanford.edu/lectures/?trace=lecture_10) · [上一讲](../09/README.md) · [下一讲](../11/README.md)

推理分两段。Prefill 一次处理已有的输入 token，可以并行处理多个位置，长输入会拉长首 token 等待时间。Decode 每轮生成一个 token，再拿它进入下一轮。使用 KV cache 后，每一层历史位置的 K/V 可以复用。小批量解码经常需要反复读模型权重，长上下文又会增加读缓存的流量。

缓存体积可近似为 `2 × 层数 × 已缓存 token × KV 头数 × 头维 × 每元素字节数`，每个请求都要算，2 代表 K 和 V。GQA 减少 KV 头，MLA 缓存经过压缩的潜在表示，滑窗层只保留窗口需要的历史。PagedAttention 把缓存分成物理块，减少预留浪费，并为共享前缀提供分块基础。Continuous batching 每个调度轮可以接入新请求和移除已完成请求。推测解码先用草稿模型提议若干 token，再用目标模型验证，配合正确的接受和拒绝规则可保持目标采样分布。

**算例。** 32 层、8192 token、8 个 KV 头、头维 128、BF16 缓存。单请求共 `2×32×8192×8×128×2` 字节，正好 1 GiB。16 条同长度的请求约 16 GiB，暂不计权重、预留空间及共享前缀。

> 旁白　接触 vLLM 或 vLLM-Omni 时，可拿同一个模型做两组基线：固定输出长度、逐步增加输入长度，再固定输入长度、逐步增加并发。对照首 token 时间（TTFT）、输出 token 间隔（ITL）和总吞吐，再定位是 prefill、decode，还是排队拖慢请求。

**自测 10。** 同模型放大批量后，整体吞吐上升，为什么单请求的 token 间隔仍可能变长？

原课件定位　`arithmetic_intensity_of_inference`、`reduce_kv_cache_size`、`speculative_sampling`、`continuous_batching`、`paged_attention`。[官方交互讲义](https://cs336.stanford.edu/lectures/?trace=lecture_10)

<details>
<summary>展开自测答案</summary>

单轮要服务更多序列，读取更多缓存，也可能受调度与计算量影响，导致每轮时间变长。

</details>
