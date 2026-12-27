# 第 03 讲　Transformer 架构与超参数

[课程目录](../../README.md) · [观看](https://www.youtube.com/watch?v=lVynu4bo1rY) · [讲义](https://github.com/stanford-cs336/lectures/blob/main/lecture_03.pdf) · [上一讲](../02/README.md) · [下一讲](../04/README.md)

[在线阅读 · 25 页](https://zhifeng110.github.io/#/cs336/03/1) · [双语详解](bilingual.md) · [逐字稿](transcript.md) · [PDF](bilingual.pdf) · [英文字幕](english.srt) · [离线跟读](study.html)

原课以幻灯片授课，英文保留全部字幕，中文逐段意译。每页有课件图和补充讲解，Python 跟练由编者编写。下载 study.html 后可离线阅读或载入本地同版录像。

现代 decoder-only Transformer 通常交替堆叠因果注意力和前馈层，每层都有残差连接。训练用因果遮罩让位置 t 只读取位置不晚于 t 的 K/V。注意力先将 QK 转成分数，再除以头维度的平方根，屏蔽未来位置后沿键位置做 softmax，最后按权重汇总 V。残差允许每层只学习对当前表示的增量。Pre-Norm 把归一化放在子层输入处，有利于梯度沿残差路径传递。

RMSNorm 用 `x / sqrt(mean(x²)+ε)` 缩放后再乘可学习参数。LayerNorm 还会减去均值。SwiGLU 先得到两条投影，将一条做 SiLU 门控后逐元素乘上另一条，再投影回模型维度。RoPE 将每对 Q/K 通道按位置旋转，点积由两位置的相对旋转关系决定。GQA 让多个 Q 头共享一组 K/V 头，常用来降低解码缓存。

**算例。** d 是模型宽度，普通双矩阵 FFN 的中间层若为 4d，矩阵参数约为 `8d²`。带门控的 FFN 有三个矩阵，若想维持相近参数量，中间层可取约 `8d/3`，再按硬件与分片要求取整。这解释了为什么不能直接把普通 FFN 的 4 倍宽度抄到 SwiGLU。

> 旁白　在 PyTorch 写注意力时先用小张量打印 causal mask。若把 softmax 轴设错，形状可能完全正确，训练损失也可能下降，但每个 query 的注意力权重不再沿键归一。测试应包含未来 token 变化不影响更早位置输出的检查。

**自测 3。** 32 个 Q 头、8 个 K/V 头，其余条件相同。缓存量是 32 个 K/V 头方案的多少？

原课件定位　第 4 页现代变体，第 10 页 Pre/Post-Norm，第 22 页门控，第 31—34 页 RoPE，第 58 页 GQA/MQA。[原版 PDF](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_03.pdf)

<details>
<summary>展开自测答案</summary>

四分之一。Q 头保持不变，缓存按 K/V 头计。

</details>
