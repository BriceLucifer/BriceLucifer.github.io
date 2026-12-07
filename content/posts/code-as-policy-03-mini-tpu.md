---
title: "Code as Policy（三）：矩阵乘法怎样改写了芯片：手写一颗 16×16 的 TPU"
date: 2026-12-07T16:00:00+13:00
tags: ["Hardware", "Performance", "Memory"]
series: ["Code as Policy"]
keywords: ["TPU", "Systolic Array", "Weight Stationary", "Verilog", "Verilator", "int8 Quantization", "Roofline", "Arithmetic Intensity", "Transformer", "GPT", "Tensor Core", "SME", "ML Accelerator"]
description: "A TPU v1-style int8 weight-stationary systolic array (16x16) written in Verilog and simulated in Verilator, running a self-trained 4.8M-parameter character GPT bit-exact against a numpy golden model. Why matrix multiplication reshaped chips: data reuse, low precision, and a roofline where batched prefill reaches 95% utilization while token-by-token decode sits at 5% waiting for weights; and why this TPU is 4.5x slower than a Mac CPU."
summary: "参照 Google 第一代 TPU 的论文，用 Verilog 写了一颗 16×16 的 int8 脉动阵列，跑一个自己训练的 480 万参数 GPT：每一次矩阵乘法都在这块\"芯片\"上算，生成的文字和 numpy 黄金模型逐字一致。这篇从它出发讲矩阵乘法为什么改写了芯片：数据复用让脉动阵列成立，模型能容忍 int8 让乘法器缩小一个数量级，而屋顶线告诉你，批量预填充时阵列 95% 在算，逐字生成时 95% 在等权重。最后是残酷的部分：同一个模型，Mac 的 CPU 比它快 4.5 倍。"
math: true
---

{{< series >}}

> **这篇你会搞清楚**
> 1. 为什么一个 Transformer 几乎全是矩阵乘法，矩阵乘法又有哪三个别的计算没有的性质；
> 2. 脉动阵列怎样把"数据复用"直接做成电线；
> 3. 为什么 int8 够用，它对乘法器的面积和能耗意味着什么；
> 4. 屋顶线：同一颗芯片，批量预填充 95% 利用率，逐字生成只有 5%；
> 5. 为什么我的 TPU 比 Mac 的 CPU 慢 4.5 倍，以及这说明了什么；
> 6. 为什么今天几乎每一颗芯片都长出了矩阵单元。

[上一篇](/posts/code-as-policy-02-gpu-2d-to-3d/)结尾说：3D 渲染把图形芯片变成了"大量规则算术 + 大带宽"的机器，而所有规则算术里，最规则的是矩阵乘法。这篇就做一颗只会矩阵乘法的芯片。

做法很直接：拿 Google 第一代 TPU 的论文（Jouppi et al., ISCA 2017）当规格书，用 Verilog 写一个缩小版，在 Verilator 里仿真；再自己训练一个小 GPT，让它的**每一次矩阵乘法**都在这块"芯片"上算。下面是它写出来的东西：

```text
ROMEO:
A sickness of sweet Isabel, I have not done:
Therefore, if ever were my state and myself,
Then let it made me so, cannot strike it.

CAMILLO:
I will be bries to seek a lip of men
```

每一个字符都由 RTL 仿真算出来；用 numpy 黄金模型跑同样的提示词和随机种子，**结果一字不差**。

| | TPU v1（2017 论文） | 我的迷你 TPU | 比例 |
|---|---|---|---|
| 矩阵单元 | 256×256 个 int8 乘加，700 MHz | 16×16，按 150 MHz 估算 | 1/256 |
| 峰值 | 92 TOPS | 77 GOPS | 约 1/1200 |
| 统一缓冲区（激活值） | 24 MiB | 256 KB | 1/96 |
| 累加器 | 4 MiB（32 位） | 32 KB（16 列 × 512 行 × 32 位） | 1/128 |
| 权重存储 | 8 GiB DDR3，约 34 GB/s | 8 MB，每周期 16 字节（150 MHz 下 2.4 GB/s） | 带宽约 1/14 |

代码、说明网页和逐模块对照论文的页面在 [tpu-lab](https://bricelucifer.github.io/tpu-lab/)。

## 一、模型就是矩阵乘法

跑的模型是一个字符级 GPT：6 层，$d_{\text{model}} = 256$，4 个注意力头，上下文 256，FFN 隐层 1024（ReLU），共 480 万参数，在 Tiny Shakespeare 上训练 5000 步（Apple GPU 上约 17 分钟）。

逐字生成时，一个字符要花 41.3 万个时钟周期，分布在：

| 运算 | 形状（每层） | 周期 | 占比 |
|---|---|---|---|
| QKV 投影 | 256 → 768 | 94,704 | 22.9% |
| 注意力 $q \cdot K^\top$ | 随上下文变长 | 18,240 | 4.4% |
| 注意力 $p \cdot V$ | 随上下文变长 | 18,240 | 4.4% |
| 输出投影 | 256 → 256 | 30,960 | 7.5% |
| FFN 第一层 | 256 → 1024 | 126,192 | 30.5% |
| FFN 第二层 | 1024 → 256 | 123,120 | 29.8% |
| 输出层 | 256 → 65 | 1,640 | 0.4% |

全部是矩阵乘法，连注意力里的 $q \cdot K^\top$ 和 $p \cdot V$ 也在 TPU 上（KV 缓存放进权重存储，当作权重用）。留在主机上的只有词嵌入、LayerNorm、softmax、残差相加和采样，它们每个字符的计算量是 $O(d)$，而矩阵乘法是 $O(d^2)$。

矩阵乘法有三个性质，别的计算很少同时具备，**每一个都直接变成了一种硬件结构**：

| 性质 | 意思 | 变成了什么硬件 |
|---|---|---|
| **数据复用** | $C = AB$，$A$ 是 $M \times K$、$B$ 是 $K \times N$：数据量 $O(n^2)$，计算量 $O(n^3)$，每个数被用很多次 | 脉动阵列、巨大的片上缓冲区 |
| **完全规则** | 没有分支，访问模式和数据无关，编译时就知道每个数何时被用到 | 不需要缓存、分支预测、乱序执行；一条指令就能描述一整个矩阵乘法 |
| **容忍低精度** | 训练好的网络对舍入误差不敏感，累加用宽一点的整数就够 | int8 乘法器 + int32 累加器 |

我之前写的 [GEMM 系列](/posts/matmul-loop-order-and-layout/)是在 CPU 上和第一个性质搏斗：CPU 不知道你要复用数据，所以要用[寄存器分块和缓存分块](/posts/gemm-02-blocking/)、[打包和微内核](/posts/gemm-03-packing-microkernel/)，把复用"骗"出来，最后单核做到 121.6 GFLOPS，峰值的 97%。而那篇的结尾是：Apple 自己的 Accelerate 还能再快 3 倍，因为它用的是 M4 里的 SME **矩阵单元**。连 CPU 都长出了矩阵单元，这件事本身就是这篇的主题。

## 二、脉动阵列：把数据复用做成电线

H. T. Kung 1982 年那篇 *Why Systolic Architectures?* 的核心思想只有一句话：**数据从内存读出来一次，然后在相邻的计算单元之间有节奏地流动，每经过一个单元就被用一次。** 像心脏泵血（systole），所以叫"脉动"。

TPU 用的是**权重驻留**（weight stationary）的版本：

```text
        权重块装进阵列后不动（每格一个 w）
              ↓      ↓      ↓      ↓
 a0 ──────→ [w00]→ [w01]→ [w02]→ [w03]→      激活值从左边进入，每个周期右移一格
 a1 ───(1)→ [w10]→ [w11]→ [w12]→ [w13]→      第 i 行晚 i 个周期进入（斜着的波前）
 a2 ───(2)→ [w20]→ [w21]→ [w22]→ [w23]→
 a3 ───(3)→ [w30]→ [w31]→ [w32]→ [w33]→
              ↓      ↓      ↓      ↓         部分和每个周期下移一格
             c0     c1     c2     c3         第 j 列的结果晚 j 个周期从底部出来
```

每个处理单元（PE）每个周期做一件事：$p_{\text{out}} = p_{\text{in}} + a \times w$，然后把 $a$ 传给右边、把 $p$ 传给下面。整个 PE 的 Verilog：

```verilog
module pe (
    input  wire              clk,
    input  wire signed [7:0] a_in,          // 从左边来的激活值
    input  wire              sel_in,        // 这个激活值该用哪组权重
    input  wire signed [31:0] p_in,         // 从上面来的部分和
    input  wire        [7:0] wc_in,         // 下一块权重沿列移入
    input  wire              shift_w, commit, commit_bank,
    output reg  signed [7:0] a_out,
    output reg               sel_out,
    output reg  signed [31:0] p_out,
    output reg         [7:0] wc_out
);
    reg signed [7:0] w0, w1;                         // 两组权重：双缓冲
    wire signed [7:0]  w    = sel_in ? w1 : w0;
    wire signed [15:0] prod = a_in * w;

    always @(posedge clk) begin
        a_out   <= a_in;                             // 激活值往右
        sel_out <= sel_in;                           // 权重组标记跟着走
        p_out   <= p_in + {{16{prod[15]}}, prod};    // 符号扩展后加到部分和上，往下
        if (shift_w) wc_out <= wc_in;
        if (commit) begin
            if (commit_bank) w1 <= wc_out;
            else             w0 <= wc_out;
        end
    end
endmodule
```

数一下这个结构省掉了什么：

- **每个权重从存储里读一次，被 $M$ 行激活值各用一次**；
- **每个激活值从缓冲区读一次，被同一行的 16 个 PE 各用一次**；
- **部分和在阵列里一路往下传，根本不回内存**，到底部才进累加器。

PE 之间只有到邻居的短线，没有共享总线，没有地址译码。这就是为什么同样的面积，脉动阵列能塞下远多于 CPU 的乘法器：**它把"数据该去哪"这件事从运行时搬到了布线上。**

### 和论文不一样的地方

论文里权重是双缓冲的：新的一块在后台移入，算完旧的再切换。我这里每个 PE 有两组权重 `w0/w1`，激活值带着 1 位 `sel` 往右走，每格按这一位选用哪组。好处是**新旧两块权重可以同时在阵列里工作**：上一块的最后几行还在往右走，下一块的第一行已经进来了，中间不用排空。

阵列下面还有两个部件：

- **累加器**：16 列各自独立的 512 × int32 存储。第 $j$ 列的结果晚 $j$ 个周期出来，所以地址和"写入还是累加"的控制信号走一条同样错开的延迟线，每列自己对齐。存储是同步读（为了能用 FPGA 的块存储），读和写差一个周期，所以加了一条旁路：刚写的行马上又要读时，直接拿正在写的值。论文没讲这个冒险，是仿真里撞出来的。
- **激活单元**：把 int32 累加结果重新量化成 int8，直接写回统一缓冲区给下一层用：

$$
\text{out} = \text{clamp}\Big(\text{relu}\big(\big((\text{acc} + \text{bias}) \times M + 2^{s-1}\big) \gg s\big),\ -128,\ 127\Big)
$$

$M$ 是 31 位定点乘数，$s$ 是移位量，每列各有自己的一组。这是 TFLite/gemmlowp 的做法（Jacob et al., CVPR 2018）。

指令集只有四条，由主机送进来：

| 指令 | 作用 |
|---|---|
| `LOAD_W` | 16 个周期把一块 16×16 权重移入阵列，再切换到空闲的那组（不阻塞，和计算重叠） |
| `MATMUL` | 统一缓冲区每周期送一行进阵列，结果写入或累加到累加器 |
| `ACT` | 重新量化成 int8，写回统一缓冲区 |
| `HALT` | 等所有部件排空后停机 |

## 三、int8：模型反过来塑造了芯片

为什么是 int8？因为**模型允许**。训练完用 float32 的模型，权重按输出列定比例、激活按张量做静态校准，量化成 int8 以后：

| | float32 | int8 |
|---|---|---|
| 验证集 loss | 1.523 | 1.530（+0.007） |
| 下一个字符的预测和 float32 一致 | — | 96%（64 段 × 256 个字符） |

对芯片来说这是巨大的折扣。一个 $n$ 位的阵列乘法器大约需要 $n^2$ 个部分积单元；float32 的尾数有 24 位，光尾数乘法就是 int8 的 9 倍面积，还没算指数和规格化。能耗上，Horowitz 在 ISSCC 2014 给过一组 45 nm 工艺下的经典估算：

| 操作 | 能耗 |
|---|---|
| 8 位整数加法 | 0.03 pJ |
| 8 位整数乘法 | 0.2 pJ |
| 32 位浮点乘法 | 3.7 pJ |
| 从 8 KB SRAM 读 64 位 | 10 pJ |
| 从 DRAM 读 64 位 | 1.3–2.6 nJ |

绝对值早就变了，比例关系没变多少。这张表说了两件事：

1. **int8 乘法比 float32 便宜约 18 倍**，所以同样的面积和功耗能放多得多的乘法器；
2. **从 DRAM 读 8 个字节的能量，够做六千到一万多次 int8 乘法。** 算是便宜的，**搬数据是贵的**。脉动阵列、大片上缓冲区、权重驻留，全都是为了少搬数据。

这条路后来一直走下去了：TPU v1 用 int8 做推理；TPU v2 为了训练改用 bfloat16；GPU 的 Tensor Core 从 FP16 一路加到 FP8，最新一代已经支持 4 位浮点。每一次降精度，都是模型先证明了"我能忍"，芯片再把省下来的面积换成更多乘法器。

反过来也成立。Sara Hooker 2020 年的 *The Hardware Lottery* 指出，一个研究方向能不能赢，很大程度上取决于它是否恰好适合当时的硬件。Transformer 几乎全是大矩阵乘法、各个位置可以并行计算，而 RNN 每一步都要等上一步，这正是它在 GPU 和 TPU 上跑赢的一个重要原因。**模型塑造芯片，芯片也在筛选模型。**

## 四、屋顶线：算力和带宽，谁说了算

屋顶线模型（Williams, Waterman, Patterson 2009）把性能上限写成：

$$
\text{可达性能} = \min\big(\text{峰值算力},\ \text{带宽} \times \text{计算强度}\big)
$$

计算强度是"每搬一个字节做几次运算"。对权重驻留的阵列，**一块权重装进来以后被多少行激活值用，计算强度就是多少**，也就是批大小 $M$。

我的阵列每周期能做 256 次乘加，权重通道每周期送 16 字节，拐点在 $256 / 16 = 16$ 次乘加/字节。TPU v1 是 92 TOPS 配 34 GB/s，拐点约 1350。下面是在 RTL 上实测的一个 Transformer 块的 4 个线性层（78.6 万个 int8 权重）：

<svg viewBox="0 0 680 336" role="img" aria-label="16×16 阵列的利用率随批大小变化：M 为 1 到 4 时周期数几乎不变，利用率与 M 成正比；M 为 32 起超过 90%" style="width:100%;height:auto;display:block;margin:1.5rem auto" xmlns="http://www.w3.org/2000/svg"><style>.rf{--s1:#257de0;--s2:#f47230}:root[data-theme="dark"] .rf{--s1:#338ced;--s2:#e76624}@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .rf{--s1:#338ced;--s2:#e76624}}.rf-h{fill:var(--primary);font-family:var(--font-ui);font-size:13px;font-weight:600}.rf-t{fill:var(--secondary);font-family:var(--font-mono);font-size:11px}.rf-l{fill:var(--primary);font-family:var(--font-ui);font-size:12px}.rf-a{fill:var(--secondary);font-family:var(--font-ui);font-size:11.5px}.rf-grid{stroke:var(--math-rule);stroke-width:1}.rf-base{stroke:var(--secondary);stroke-width:1;opacity:.6}.rf-m{fill:none;stroke:var(--s1);stroke-width:2;stroke-linejoin:round;stroke-linecap:round}.rf-r{fill:none;stroke:var(--s2);stroke-width:2;stroke-dasharray:6 4;stroke-linejoin:round}.rf-d{fill:var(--s1);stroke:var(--theme);stroke-width:2}.rf-hit{fill:transparent}.rf-hit:hover+.rf-d,.rf-g:hover .rf-d{r:6}.rf-k{stroke:var(--secondary);stroke-width:1;stroke-dasharray:2 3}</style><g class="rf"><text class="rf-h" x="16" y="22">16×16 阵列的利用率 vs 批大小 M（一个 Transformer 块的 4 个线性层，RTL 实测）</text><line class="rf-m" x1="18" y1="44" x2="40" y2="44"/><circle class="rf-d" cx="29" cy="44" r="4"/><text class="rf-l" x="48" y="48">RTL 实测</text><line class="rf-r" x1="130" y1="44" x2="158" y2="44"/><text class="rf-l" x="166" y="48">屋顶线模型：min(1, M / 16)</text><line class="rf-base" x1="78" y1="272.0" x2="600" y2="272.0"/><text class="rf-t" x="70" y="276.0" text-anchor="end">0%</text><line class="rf-grid" x1="78" y1="222.0" x2="600" y2="222.0"/><text class="rf-t" x="70" y="226.0" text-anchor="end">25%</text><line class="rf-grid" x1="78" y1="172.0" x2="600" y2="172.0"/><text class="rf-t" x="70" y="176.0" text-anchor="end">50%</text><line class="rf-grid" x1="78" y1="122.0" x2="600" y2="122.0"/><text class="rf-t" x="70" y="126.0" text-anchor="end">75%</text><line class="rf-grid" x1="78" y1="72.0" x2="600" y2="72.0"/><text class="rf-t" x="70" y="76.0" text-anchor="end">100%</text><text class="rf-t" x="78.0" y="290" text-anchor="middle">1</text><text class="rf-t" x="152.6" y="290" text-anchor="middle">2</text><text class="rf-t" x="227.1" y="290" text-anchor="middle">4</text><text class="rf-t" x="301.7" y="290" text-anchor="middle">8</text><text class="rf-t" x="376.3" y="290" text-anchor="middle">16</text><text class="rf-t" x="450.9" y="290" text-anchor="middle">32</text><text class="rf-t" x="525.4" y="290" text-anchor="middle">64</text><text class="rf-t" x="600.0" y="290" text-anchor="middle">128</text><text class="rf-a" x="339.0" y="312" text-anchor="middle">批大小 M（= 每字节权重被用几次，对数坐标）</text><line class="rf-k" x1="376.3" y1="66" x2="376.3" y2="272"/><text class="rf-a" x="384.3" y="240.0">拐点 ≈ 16 次乘加/字节</text><text class="rf-a" x="384.3" y="255.0">（TPU v1 约 1350）</text><polyline class="rf-r" points="78.0,259.5 152.6,247.0 227.1,222.0 301.7,172.0 376.3,72.0 450.9,72.0 525.4,72.0 600.0,72.0"/><polyline class="rf-m" points="78.0,262.1 152.6,252.2 227.1,232.6 301.7,200.5 376.3,151.5 450.9,88.9 525.4,80.3 600.0,78.6"/><g class="rf-g"><title>M = 1：62,112 个周期，利用率 4.9%</title><circle class="rf-hit" cx="78.0" cy="262.1" r="12"/><circle class="rf-d" cx="78.0" cy="262.1" r="4"/></g><g class="rf-g"><title>M = 2：62,180 个周期，利用率 9.9%</title><circle class="rf-hit" cx="152.6" cy="252.2" r="12"/><circle class="rf-d" cx="152.6" cy="252.2" r="4"/></g><g class="rf-g"><title>M = 4：62,316 个周期，利用率 19.7%</title><circle class="rf-hit" cx="227.1" cy="232.6" r="12"/><circle class="rf-d" cx="227.1" cy="232.6" r="4"/></g><g class="rf-g"><title>M = 8：68,716 个周期，利用率 35.8%</title><circle class="rf-hit" cx="301.7" cy="200.5" r="12"/><circle class="rf-d" cx="301.7" cy="200.5" r="4"/></g><g class="rf-g"><title>M = 16：81,581 个周期，利用率 60.2%</title><circle class="rf-hit" cx="376.3" cy="151.5" r="12"/><circle class="rf-d" cx="376.3" cy="151.5" r="4"/></g><g class="rf-g"><title>M = 32：107,385 个周期，利用率 91.5%</title><circle class="rf-hit" cx="450.9" cy="88.9" r="12"/><circle class="rf-d" cx="450.9" cy="88.9" r="4"/></g><g class="rf-g"><title>M = 64：205,121 个周期，利用率 95.8%</title><circle class="rf-hit" cx="525.4" cy="80.3" r="12"/><circle class="rf-d" cx="525.4" cy="80.3" r="4"/></g><g class="rf-g"><title>M = 128：406,701 个周期，利用率 96.7%</title><circle class="rf-hit" cx="600.0" cy="78.6" r="12"/><circle class="rf-d" cx="600.0" cy="78.6" r="4"/></g><text class="rf-l" x="610.0" y="82.6">96.7%</text><text class="rf-a" x="92" y="102.0">M = 1、2、4：周期数几乎不变</text><text class="rf-a" x="92" y="117.0">（62,112 → 62,316），阵列在等权重</text><text class="rf-a" x="92" y="132.0">M = 1 时利用率只有 4.9%</text></g></svg>

| 批大小 $M$ | 周期 | 性能（150 MHz） | 阵列利用率 |
|---|---|---|---|
| 1 | 62,112 | 3.8 GOPS | 4.9% |
| 2 | 62,180 | 7.6 GOPS | 9.9% |
| 4 | 62,316 | 15.1 GOPS | 19.7% |
| 8 | 68,716 | 27.5 GOPS | 35.8% |
| 16 | 81,581 | 46.3 GOPS | 60.2% |
| 32 | 107,385 | 70.3 GOPS | 91.5% |
| 64 | 205,121 | 73.6 GOPS | 95.8% |
| 128 | 406,701 | 74.3 GOPS | 96.7% |

$M$ 从 1 到 4，周期数几乎一样。原因很简单：每装一块 16×16 权重要 16 个周期，而 $M$ 行激活值流过去只要 $M$ 个周期；$M < 16$ 时，阵列算完了还得等下一块权重。**多算的那几行是白送的，瓶颈全在搬权重。** 到 32 以上，才轮到算力说了算。

（实测曲线在拐点附近比模型低，是因为每块权重还有约 4 个周期的切换和排空开销：逐字生成时每块平均 20.4 个周期，其中 16 个是装载。）

这张图解释了今天大模型推理的几乎所有现象：

- **预填充**（一次处理整段提示词，$M$ = 128）：利用率 95.3%，约 7,160 字符/秒。受算力限制。
- **逐字生成**（一次只算一个新字符，$M$ = 1）：利用率 **4.9%**，约 363 字符/秒（按 150 MHz 推算，假设主机通信不花时间）。受带宽限制。

所以大模型推理的工程手段，本质上都是在提高计算强度或者减少要搬的字节：把很多用户的请求拼成一批（提高 $M$）、量化到 int4（每个权重少搬一半）、用更快的内存（HBM）。我的改进规划里也是这几样：64 路并发估计能到约 2,600 字符/秒，int4 权重能让逐字生成的周期减半。

### 阵列大小是被带宽决定的

同一套 RTL 编译成三种尺寸实测：

| 阵列 | 乘加/周期 | 预填充利用率 | 生成利用率 | 每个字符的周期 |
|---|---|---|---|---|
| 8×8 | 64 | 97.3% | 8.2% | 98.1 万 |
| **16×16** | **256** | **95.3%** | **4.9%** | **41.3 万** |
| 32×32 | 1024 | 90.7% | 2.6% | 19.2 万 |

这里的生成周期假设权重通道每周期能送 $N$ 字节。换成板载 DDR3 的真实带宽（约 1.6 GB/s），16×16 换到 32×32，逐字生成只从 273 字符/秒提到 293，**快 7%，乘法器却多了 4 倍**。目标 FPGA（Artix-7 100T）只有 240 个 DSP，32×32 需要的 1024 个乘法器也放不下。所以选 16×16。性能模型对三种尺寸的估计和 RTL 实测相差不到 10%。

这正是 TPU v1 论文最重要的结论：六个线上应用里，多层感知机和 LSTM 受内存带宽限制，只有卷积网络受算力限制；论文还提到，把内存换成带宽更高的 GDDR5，比加大阵列更有用。后来 TPU v2 就用上了 HBM。我在一个缩小 1200 倍的复制品上，原样复现了这个结论。

## 五、残酷的部分

同一个模型，在我的 M4 Pro 上用 PyTorch 跑：

| | 逐字生成（批大小 1） |
|---|---|
| M4 Pro CPU（PyTorch，float32） | **1,640 字符/秒** |
| M4 Pro GPU（MPS） | 1,555 字符/秒 |
| 迷你 TPU（RTL 周期按 150 MHz 换算，不算通信） | 363 字符/秒 |

**Mac 的 CPU 比它快 4.5 倍。** 这不奇怪：256 个乘加单元跑在 150 MHz，对面是几百亿个晶体管、几 GHz、还带着 SME 矩阵单元的芯片。专用芯片的优势来自规模和带宽，而不是"专用"这两个字本身。

更严重的问题在芯片外面。现在每生成一个字符，主机和芯片之间要传 **403 KB**，其中 **330 KB 是指令**。原因是指令粒度：我的一条 `MATMUL` 只处理一块 16×16 的权重，一个字符要用 2 万多块权重，就是 4 万多条指令，片上的指令存储（16K 条）装不下，每个字符都要从主机重发一遍。真上板以后：

| 主机连接 | 每秒字符数（按每字符 403 KB 估算） |
|---|---|
| UART 115200 波特 | 0.03 |
| UART 3 Mbaud | 0.74 |
| USB 2.0（约 30 MB/s） | 62 |
| PCIe Gen2 x1（约 400 MB/s） | 266 |

回头再读论文就明白了：TPU v1 的一条 `MatrixMultiply` 处理 $B \times 256$ 的输入乘以整块 256×256 的权重，CISC 风格的大指令不是审美选择，**是为了不被控制流量淹死**。所以改进规划的第一步不是加大阵列，而是加一条硬件自己循环分块的 `GEMM` 指令，把每个字符的指令从约 4 万条降到约 120 条。

"矩阵计算改写芯片"改写的从来不只是乘法器阵列，而是**整个系统**：内存带宽、指令粒度、主机接口，每一环都要按"喂饱矩阵单元"重新设计。

## 六、规矩：黄金模型就是定理

这个项目的流程是：**规格 → 黄金模型 → 性能模型 → 指令集和编译器 → RTL（自底向上，逐模块测试）→ 整网集成 → 性能验证**。顺序本身就是 code as policy：

- **黄金模型**（`golden/golden.py`）先用 numpy 和 Python 的任意精度整数，把每一个整数运算的语义写死，包括舍入规则。**这是定理的陈述。**
- **RTL 是证明。** 硬件必须和黄金模型**逐位一致**，不是"误差很小"。
- **测试是内核**：
  - 随机矩阵乘法：各种形状（1 行、奇数尺寸、跨多个分块）、极值（−128、127），int32 和 int8 两种输出，在 4×4 / 8×8 / 16×16 / 32×32 四种阵列上 **0 处不一致**；
  - GPT 端到端：同一个提示词和随机种子，TPU 和黄金模型各生成 300 个字符，每一次矩阵乘法都比对，最后文字必须完全相同，中途跨过一次上下文窗口重置；
  - **给检查找牙齿**：开发时故意往 RTL 里埋了两个 bug，选错权重组、漏掉乘积的符号扩展，测试都立刻报错。
- RTL 用 `-Wall` 编译没有警告；每次推送 CI 重跑全部测试。

激活单元里有一个小例子能说明"逐位"有多严格。舍入右移的直观写法是"加 $2^{s-1}$ 再右移 $s$ 位"，但中间值可能超过 64 位。RTL 里改成：先右移 $s-1$ 位，加 1，再右移 1 位。

```verilog
function [63:0] rshift_round(input [63:0] p, input [5:0] sh);
    reg signed [63:0] q;
    begin
        q = $signed(p) >>> (sh - 6'd1);
        rshift_round = (q + 64'sd1) >>> 1;
    end
endfunction
```

两种写法数学上完全等价，但只有黄金模型用任意精度整数逐位比对过，我才敢说它们在**所有**输入上一样。

这里也要诚实地说出和 Lean 的差距：**测试不是证明。** Lean 的内核检查所有情况，随机测试只检查了抽到的样本。四种尺寸 0 处不一致、两个埋进去的 bug 都被抓住，这给了我很强的信心，但不是证明。下一步可以用形式化等价检查（比如 SymbiYosys）把 PE 和累加器的正确性真正证明出来，那时这条规矩才和 Lean 一样硬。

## 七、为什么今天的芯片都长出了矩阵单元

| 芯片 | 矩阵单元 | 时间 |
|---|---|---|
| Google TPU v1 | 256×256 int8 脉动阵列 | 2015 年部署，2017 年发表 |
| NVIDIA V100 | Tensor Core | 2017 |
| Apple A11 | Neural Engine | 2017 |
| Intel Xeon（Sapphire Rapids） | AMX | 2023 |
| Apple M4 | SME（GEMM 系列第三篇里 Accelerate 用的就是它） | 2024 |

数据中心、游戏显卡、手机、笔记本，几乎同一时间都长出了矩阵单元。原因就是前面三节：

1. **工作负载变了。** 神经网络的计算量绝大部分是矩阵乘法，这个 GPT 里除了 LayerNorm、softmax 这些 $O(d)$ 的小运算，全是。
2. **矩阵乘法允许极致的专门化。** 数据复用让脉动阵列成立，规则性让控制逻辑几乎为零，低精度让乘法器缩小一个数量级。同样的面积和功耗，矩阵单元能放下的乘加单元远多于通用核心。
3. **剩下的瓶颈是搬数据。** 乘法已经便宜到几乎免费，芯片其余的部分（缓存层次、HBM、片间互联、指令粒度）存在的意义，就是喂饱矩阵单元。

把三篇连起来看，是同一个故事讲了三遍：**主导的工作负载变了，芯片就跟着重画一次。** 2D 时代的工作是查表，芯片是一台按扫描线节奏查表的机器；3D 时代的工作是大量独立的算术和随机访存，芯片变成了成千上万条并行通道；模型时代的工作是矩阵乘法，芯片里长出了脉动阵列和张量核心。而渲染本身也正在被矩阵乘法吞掉：DLSS 用 Tensor Core 生成像素，视频世界模型的每一帧都是矩阵乘法算出来的。

## 结语：为什么用这种方式学

这三个项目前后只用了几天。如果按传统方式，先学 KiCad、先学 Verilog 语法、先把计算机体系结构的教材读完，几天可能还在第一章。

我用的方式是：

1. **从一个真实的东西出发**：一把我每天要用的键盘、一颗真的流过片的 GPU、一篇定义了一个时代的论文；
2. **先写下什么是对的**：工艺规则、引脚定义、黄金模型、"逐像素不变"；
3. **让 AI 写大部分代码，但不让它当裁判**：裁判是独立的检查，用另一个库读回来，用官方定义比对，用黄金模型逐位验证；
4. **检查不了的就写下来**：贴片角度、电池线序、"测试不是证明"，每一个 `sorry` 都要有名字；
5. **每一个失败的检查都是一节课**：二极管为什么反了、模型为什么早了一拍、阵列为什么在等权重。

Lean 给我的最大启发不是"形式化"本身，而是一种分工：**生成可以交给任何人，包括机器；判断必须交给一个小而可信、你自己读得懂的东西。** 在 AI 能写大部分代码的时代，我想学的正是这个"小而可信的东西"该怎么写。它就是这个领域的知识本身。

## 参考

- 代码和说明网页：[tpu-lab](https://bricelucifer.github.io/tpu-lab/)（[GitHub](https://github.com/BriceLucifer/tpu-lab)），其中"对照论文"页逐模块列出了论文的做法、这里的做法和代码行号
- N. P. Jouppi et al., "In-Datacenter Performance Analysis of a Tensor Processing Unit", ISCA 2017. [arXiv:1704.04760](https://arxiv.org/abs/1704.04760)
- H. T. Kung, "Why Systolic Architectures?", IEEE Computer 15(1), 1982
- Y.-H. Chen, J. Emer, V. Sze, "Eyeriss: A Spatial Architecture for Energy-Efficient Dataflow for Convolutional Neural Networks", ISCA 2016（权重驻留等数据流分类的出处）
- B. Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", CVPR 2018. [arXiv:1712.05877](https://arxiv.org/abs/1712.05877)
- S. Williams, A. Waterman, D. Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures", CACM 52(4), 2009
- M. Horowitz, "Computing's Energy Problem (and What We Can Do About It)", ISSCC 2014
- S. Hooker, "The Hardware Lottery", 2020. [arXiv:2009.06489](https://arxiv.org/abs/2009.06489)
- N. P. Jouppi et al., "Ten Lessons From Three Generations Shaped Google's TPUv4i", ISCA 2021
