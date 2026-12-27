# 第 14 讲　过滤、去重、混合与合成

[课程目录](../../README.md) · [观看](https://www.youtube.com/watch?v=5sxHosTLPF8) · [讲义](https://cs336.stanford.edu/lectures/?trace=lecture_14) · [上一讲](../13/README.md) · [下一讲](../15/README.md)

网页流水线通常先抽正文，再做语言、个人信息和质量过滤。过滤可结合启发式规则和分类器。精确去重用规范化后的文本哈希找完全相同的内容。近似去重先把文档转成词或字符 n-gram 集合，再估计 Jaccard 相似度 `|A∩B| / |A∪B|`。MinHash 提供简短的概率签名，LSH 分桶找候选对，再做更精细的相似度比较，避免把所有文档两两比一遍。

混合阶段决定不同来源的采样比例。按原始规模采样会让大源占主导，给小而优质的源更高权重又可能重复过多，导致过拟合。小模型可以用来试混合比例，扩大训练规模时仍需验证。合成数据可用于控制任务难度和格式，需要关注模型生成内容的错误、重复、分布偏差与评测污染。

**算例。** A 的词片段集合为 `{ab,bc,cd}`，B 为 `{ab,bc,ce}`，交集 2 个、并集 4 个，Jaccard 为 0.5。阈值 0.8 时它们不会被判重复。实践中，规范化和 n-gram 的定义改变后，同样的阈值含义也会变。

> 旁白　检查去重效果时，把训练与测试跨集合查一遍，只在训练集内部去重仍可能留下泄漏。对多语言库，逐语言记录过滤前后数量与人工误杀率，避免短段落或少数语言因阈值不合适被批量清掉。

**自测 14。** 新闻被多站转载，仅有标题和尾部格式不同。精确哈希为什么可能查不到？下一步用什么？

原课件定位　`filtering`、`exact_deduplication`、`jaccard_minhash`、`locality_sensitive_hashing`、`data_mixing`。[官方交互讲义](https://cs336.stanford.edu/lectures/?trace=lecture_14)

<details>
<summary>展开自测答案</summary>

任一字节差异就会产生不同哈希。可以规范化文本，再用 n-gram、MinHash 和 LSH 找近似转载。

</details>
