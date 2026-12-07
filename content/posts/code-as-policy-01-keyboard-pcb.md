---
title: "Code as Policy（一）：从 Lean 出发，用代码重新学做一块 PCB"
date: 2026-12-07T15:00:00+13:00
tags: ["Hardware", "Verification", "Tooling"]
series: ["Code as Policy"]
keywords: ["Lean", "Code as Policy", "PCB", "tscircuit", "Ergogen", "ZMK", "JLCPCB", "Split Keyboard", "nRF52840", "Design Verification", "AI Agents"]
description: "What Lean taught me about learning hardware with an AI agent: write what must be true as executable checks, trust the checker instead of the author, and mark the gaps explicitly. Applied to a wireless split keyboard whose PCB is TypeScript, verified by 20 independent checks that caught bugs the design tool missed."
summary: "Lean 给我的启发是：不必信任写证明的人，只信任检查证明的内核；检查不了的地方就老老实实写 sorry。我把这套规矩搬到了硬件上：一把无线分体键盘，从一份 YAML 生成 PCB、外壳、固件和文档；PCB 是 TypeScript 写的，20 项独立检查抓出了设计工具自己没报的反向二极管、偏移的贴片坐标和 0.073mm 的细线。代码查不到的，写成下单前的人眼清单。"
---

{{< series >}}

> **这篇你会搞清楚**
> 1. Lean 给了我什么启发，"code as policy" 在这里指什么；
> 2. 一把无线分体键盘怎样从一份 YAML 一路生成到嘉立创的生产文件；
> 3. 为什么不能让生成设计的工具自己判对错，20 项独立检查抓到了哪些真问题；
> 4. 代码查不到的事怎么办；
> 5. 这种学法的代价和边界。

这几天我连着做了三个硬件项目：一把**无线分体键盘**（自己设计 PCB）、一个从真实流片芯片出发的 **GPU 实验室**、一颗跑 GPT 的**迷你 TPU**。三个领域我都不是从教材第一章开始学的，大部分代码由 AI 代理（我用的是 Claude Code）写，我负责定目标、做取舍、提要求。

这听起来像"让 AI 替我做"，但实际情况正好相反：AI 写代码越快，**"什么才算对"** 就越成为唯一稀缺的东西。这个系列记录的就是我怎么把"什么算对"写成代码，以及这件事本身怎样变成了学习。

这是第一篇，讲方法和键盘。[第二篇](/posts/code-as-policy-02-gpu-2d-to-3d/)讲 GPU：3D 渲染为什么需要和 2D 时代完全不同的芯片。[第三篇](/posts/code-as-policy-03-mini-tpu/)讲 TPU：矩阵乘法怎样改写了今天的芯片。

## 一、Lean 教给我的事：信任内核，不信任作者

[Lean](https://lean-lang.org/) 是一个定理证明器。在 Lean 里，一个定理就是一个类型，一个证明就是这个类型的一个值；写完以后由 Lean 的**内核**检查。内核很小，只做一件事：确认这个证明的每一步都合法。

Lean 里有大量的自动化：`simp` 会自己找重写规则，`omega` 会自己解整数不等式，社区写的 tactic 千奇百怪。这些自动化本身可能有 bug，但这不要紧，因为它们产出的证明最后都要回到内核那里过一遍。**自动化可以很大、很聪明、甚至不可靠；被信任的只有那个小内核。** 这在定理证明领域有个名字，叫 de Bruijn 准则。

这个结构带来一个很重要的推论：**证明是谁写的不重要。** 我写的、陌生人写的、语言模型写的，只要内核通过，地位完全一样。2024 年 DeepMind 的 AlphaProof 用 Lean 写出了 IMO 题目的证明，没有人需要去"相信"那个模型，因为证明可以被检查。

但有两件事是自动化永远替你做不了的：

- **定理的陈述。** 内核只保证"你证明了你写下的命题"。如果命题写错了，你会得到一个完美的、关于错误命题的证明。
- **`sorry`。** Lean 允许你在证明里留一个 `sorry`，表示"这里我还没证"。文件照样能编译，但会明确警告 `declaration uses 'sorry'`。漏洞不可怕，**不知道漏洞在哪**才可怕。

我做硬件的时候，发现和 AI 合作的结构跟这个一模一样：

| Lean | 硬件项目里对应的东西 |
|---|---|
| 定理的陈述 | 规格：引脚定义、工艺参数、黄金模型、我自己的使用习惯 |
| 证明 | 设计：电路代码、Verilog、固件 |
| tactic（自动化） | AI 代理、设计工具（tscircuit 的自动布线、Ergogen） |
| 内核 | **独立的检查脚本**：几何连通性、逐位比对、逐像素比对 |
| `sorry` | 代码验证不了的事，**写成清单交给人眼** |

这就是我说的 **code as policy**：**规矩（什么算对、什么能下单、什么算完成）写成可以执行的代码**，而不是放在我的脑子里，也不是放在 AI 的一句"我检查过了"里。

> 名字上说明一下：*Code as Policies*（Liang et al., 2022）是机器人领域一篇论文的标题，讲的是让语言模型写控制机器人的代码，policy 指"控制策略"。我借了这个词，但这里的 policy 更接近"规章"：**验收标准本身就是代码。**

为什么这件事现在重要？因为 AI 让"写代码"变便宜了。以前学 PCB，最大的门槛是学会操作 KiCad；现在操作可以交给 AI，**学习的重心就从"怎么画"移到了"画出来的东西必须满足什么"**。后者恰好就是这个领域真正的知识。

## 二、做的是什么：nexus42

先说要做的东西。我想要一把人体工学分体键盘，要求是：无线、不用焊接、我自己的布局、固件按我 Mac 上的实际习惯调。最后定下来的规格：

| 项目 | 选择 |
|---|---|
| 布局 | 每边 3×6 + 3 个拇指键，共 42 键；列错位；整体内旋 10°；拇指扇形 |
| 轴 | MX 热插拔，青轴 |
| 主控 | Seeed XIAO nRF52840（蓝牙 + USB-C + 锂电池充电，都在模块上） |
| PCB | 2 层板，**所有元件放在背面**，嘉立创单面贴片，到手只需插轴 |
| 固件 | ZMK，6 层，按我的 Mac + Vim + Rime 输入法调 |
| 外壳 | 3D 打印，带 6° / 10° 侧翻底座 |

![nexus42 左半 PCB 的布线图](/images/code-as-policy/kb-pcb-left.webp)

*左半 PCB（tscircuit 渲染）：21 个热插拔座和 21 个二极管（品红色的圆是钻孔），右上角是 XIAO，下面的斜线区是天线禁布区。蓝色和红色是两层铜线。整块板没有一根线是我用鼠标画的。*

## 三、一份 YAML 是唯一的源头

整个项目只有一个地方是"人定的"：每个键在哪里。其余所有东西都从它推导出来：

```text
ergogen/config.yaml          每个键的位置、旋转（唯一的源头）
  → pcb/gen_layout.py        板子外形，XIAO / 开关 / 电池座 / 立柱孔的位置
  → pcb/index.circuit.tsx    电路（TypeScript），tscircuit 布线 → circuit.json
  → pcb/verify.py            [检查] 20 项独立检查
  → pcb/make_fab.py          嘉立创生产文件（Gerber / BOM / 坐标）+ [检查] 读回验算
  → case/nexus_case.py       外壳 STL（元件高度取自官方 3D 模型）+ [检查] 间隙
  → firmware/gen_zmk.py      ZMK 固件配置 + [检查] 端到端对照 PCB
  → docs/gen_assets.py       键位图、3D 模型 + [检查] 和设计一致
  → docs/check_site.py       文档站 + [检查] 中英页面、链接
```

README 里写着一条规矩：**任何一步出现 FAIL，都先别下单。**

布局本身用 [Ergogen](https://ergogen.xyz/) 写，它是一个专门描述键盘布局的 YAML 格式：

```yaml
# 删去了引脚网络等字段
points:
  zones:
    matrix:
      anchor:
        rotate: -10          # 整个半边向内转 10°，手腕更自然
        shift: [100, -100]
      columns:
        outer:  {}
        pinky:  {}
        ring:   { key.stagger: 6 }     # 无名指列比小指列高 6mm
        middle: { key.stagger: 3 }     # 中指列再高 3mm
        index:  { key.stagger: -4 }
        inner:  { key.stagger: -2.5 }
    thumb:
      columns:
        tuck:  {}
        home:  { key.spread: u, key.splay: -12 }   # 拇指区每个键依次多转 12°
        reach: { key.spread: u, key.splay: -12 }
```

这样做的好处是**改动的代价变得很低**：把中指列的错位从 3mm 改成 4mm，重跑一遍流水线，PCB 外形、走线、外壳的轴孔、固件的键位图、文档站里能拖动的 3D 模型全部跟着变，所有检查全部重跑。在图形界面里做同样的事，要手动改五六个文件，还没法保证它们之间一致。

![nexus42 外壳的爆炸图](/images/code-as-policy/kb-case-exploded.webp)

*外壳同样是代码生成的（`case/nexus_case.py`）：定位板和上壳打成一体，元件下方的凹槽深度取自官方 3D 模型（XIAO 厚 4.46mm、电池座高 5.5mm），留空 ≥ 0.3mm 也是一项检查。*

## 四、电路是 TypeScript

画 PCB 的常规工具是 KiCad。我没选它，原因有三个：图形界面不方便 AI 操作；它的工程文件不适合 diff 和自动检查；装起来很大（我当时估计 5–8 GB，没有查证）。我问 AI 的问题是："电路不能用一种编程语言写吗？"

答案是 [tscircuit](https://tscircuit.com/)：用 React/TSX 描述电路，浏览器里能实时看原理图、PCB 和 3D，还能导出嘉立创要的生产文件。另一个候选 atopile 在布板那一步仍然要用 KiCad，所以被排除了。

一个按键的电路长这样（略有删减）：

```tsx
const Key = ({ k, i }) => {
  const n = i + 1
  const sock = at(k, layout.socketOffset)   // 热插拔座相对轴中心的位置，随键一起旋转
  const diode = at(k, layout.diodeOffset)
  return (
    <>
      <HotswapSocket name={`SK${n}`} layer="bottom" pcbX={sock.x} pcbY={sock.y} pcbRotation={k.r} />
      {/* 1N4148W：1 脚是负极，用嘉立创自己的封装，避免极性贴反 */}
      <Diode1N4148W name={`D${n}`} layer="bottom" pcbX={diode.x} pcbY={diode.y} pcbRotation={k.r} />
      <trace from={`.SK${n} > .pin1`} to={`net.COL${k.col}`} />
      <trace from={`.SK${n} > .pin2`} to={`.D${n} > .anode`} />
      <trace from={`.D${n} > .cathode`} to={`net.ROW${k.row}`} />
    </>
  )
}

// 整块板就是对布局数据做一次 map
{L.keys.map((k, i) => <Key key={k.name} k={k} i={i} />)}
```

**电路是布局的函数。** 21 个键不是画了 21 次，而是同一个组件被 map 了 21 次；位置和角度来自 Ergogen 算出来的坐标。

几个关键的设计决定，每个都有代价：

| 决定 | 得到 | 付出 |
|---|---|---|
| XIAO 成品模块，而不是 nRF52840 裸模组 + 4 层板 | 射频、充电、USB-C 都不用自己画，2 层板就够 | 引脚刚好够用：6 列 × 4 行矩阵正好用掉 10 个 GPIO，没有余量加灯或旋钮 |
| 所有元件放在背面 | 只付一次单面贴片费和一张钢网；正面只露轴孔 | 嘉立创没公开背面元件的角度约定（见第六节） |
| 无线，而不是 Corne 那样的 TRRS 有线连接 | 去掉了一个隐患：读 Corne v4.1 的 PCB 文件发现，TRRS 的数据线直接接到主控引脚，带电插拔可能烧掉主控 | 要充电；右半永远靠蓝牙连到左半 |

其实一开始走过"用现成的 Corne PCB、只做外壳"这条路，外壳都做好了。是读了 Corne 的 PCB 源文件（纯文本，不用装 KiCad 也能解析）之后，才决定自己画一块无线的。

## 五、内核：20 项独立检查

tscircuit 很年轻：自动布线是测试版，自带的设计规则检查（DRC）也不完整。按 Lean 的思路，**生成设计的工具不能同时当裁判**。所以 `verify.py` 不调用 tscircuit 的任何检查，而是从导出的 `circuit.json` 里把每一块铜皮重新变成几何多边形（shapely），自己算连通性。

核心是一个并查集：同一层上相交的铜皮合并，过孔把两层合并，最后看每个连通块里有几个网络：

```python
# 1. 短路：一个铜皮连通块只能属于一个网络
shorts = [sorted(n) for n in groups.values()
          if len([x for x in n if not x.startswith("(unconnected")]) > 1]
check("无短路（铜皮连通块与网络一一对应）", not shorts)

# 2. 断路：每个网络的所有焊盘都在同一个铜皮连通块里
for r, ports in intended.items():
    roots = set().union(*(group_of_port.get(p, {None}) for p in ports))
    if len(roots) != 1:
        opens.append(port_net[next(iter(ports))])
check("无断路（每个网络都已完整布通）", not opens)
```

二极管极性也是独立检查的：1 脚必须是负极，负极必须接行线，正极必须接到同一个键的热插拔座：

```python
for i, k in enumerate(keys, 1):
    if sport[cath]["pin_number"] != 1:
        bad_d.append((f"D{i}", "cathode is not pin1"))
    if port_net.get(cath) != f"ROW{k['row']}":
        bad_d.append((f"D{i}", "cathode net", port_net.get(cath)))
check("二极管极性：1 脚负极→行线，正极→本键（COL2ROW）", not bad_d)
```

20 项检查分成五类：

| 类别 | 检查什么 |
|---|---|
| 电气 | 无短路、无断路、矩阵位置不重复、二极管极性、电源路径（电池+ → 开关 → XIAO 的 BAT+） |
| 工艺 | 线宽 ≥ 0.2mm、过孔 0.3 / 0.6mm、铜皮间距 ≥ 0.2mm、离板边 ≥ 0.3mm、离非金属化孔 ≥ 0.2mm、天线禁布区里没有走线、所有元件都在背面 |
| 机械 | MX 轴的 5 个孔和标准孔位一致（21 键 × 5 孔）；USB 口伸出板边 0.1–1.0mm（实际 0.57mm）；开关拨杆伸出 ≥ 0.5mm（实际 0.83mm） |
| 外部事实 | XIAO 的 22 个焊盘和 **Seeed 官方 KiCad 封装**逐个比对（偏差 ≤ 0.018mm）；D0–D10 引脚和 **Zephyr 官方板级定义**一致；电池正负极用 Seeed 官方封装、原理图符号、规格书**三个来源**互相印证 |
| 生产文件 | `make_fab.py` 把立创的封装按坐标文件放回去，和设计偏差 0.0001mm；Gerber 用另一个库（gerbonara）**读回来**，外形、孔数、过孔数、钢网开口都和设计一致 |

最后一类值得多说一句：**生成文件的代码和读文件的代码不能是同一份。** 如果 Gerber 是 A 写的，就用 B 读回来比对；如果两边用同一个库，它们会犯同一个错，然后互相"验证通过"。

这一轮检查抓到并修掉的问题：

- tscircuit 默认二极管封装的**极性是反的**（反了整把键盘不能用）；
- 贴片坐标**偏了 1.8–3.2mm**；
- 有一段走线被自动布线器**收窄到 0.073mm**（嘉立创常规工艺下限约 0.127mm）；
- 过孔太小，而且离钻孔太近；
- 电源开关的焊盘伸出了板外；
- 钢网文件用了较新的 Gerber 指令，改写成了普通多边形，保证工厂一定能读。

**其中好几条，tscircuit 自己的检查没有报。** 这就是 Lean 那条准则的价值：自动化再方便，也不能替代一个独立的、你能读懂的内核。

### 检查本身也要被检查

一个从来不会失败的检查只是装饰。所以写完检查以后，要**故意埋一个错**，确认它真的会报：固件那边，我们故意写错一个 hold-tap 的属性名，确认"属性对照 ZMK 官方定义"那项检查会 FAIL；[第三篇](/posts/code-as-policy-03-mini-tpu/)的 TPU 里，往 RTL 里埋过两个 bug，测试都抓出来了。这在软件测试里叫变异测试（mutation testing），在这里它回答的问题是：**这条规矩有没有牙齿。**

## 六、`sorry`：代码查不到的，写成清单

有一件事查遍了也找不到答案：**嘉立创没有公开背面元件的旋转角度应该怎么写。** tscircuit 在这一点上也有一个还没修的问题（`circuit-json-to-pnp-csv` #41）。

处理办法是把这个 `sorry` 显式化：

1. 按 KiCad 生态里三个常用嘉立创导出工具的做法，把背面元件的角度取镜像，生成 `cpl.csv`；
2. 另外备一份不镜像的 `cpl_alt_unmirrored.csv`；
3. 在下单清单里写明判断方法：上传后先看贴片预览（不用付款）。板子整体转了 10°，镜像会把角度的符号弄反，所以用错文件时，主键区的元件会相对焊盘**歪大约 20°**，一眼就能看出来。

整个项目的 `sorry` 清单是这样的：

| 代码验证不了的事 | 交给谁 |
|---|---|
| 背面元件的角度约定 | 下单时看嘉立创的贴片预览 |
| 二极管色带和丝印竖线在同一侧 | 同上，**最重要的一项** |
| 锂电池 JST-PH 插头的线序（没有统一标准，插反会烧 XIAO） | 电池到货后对照丝印 + / − |
| 蓝牙信号距离（XIAO 倒装在背面） | 组装后实测 |
| 打印机的孔径误差 | 先打一条 13.9 / 14.0 / 14.1mm 的轴孔测试条 |

这张表和 20 项检查同样重要。**Lean 里的 `sorry` 会让编译器警告你；硬件里的 `sorry` 只能靠你自己写下来。**

## 七、规格也包括人：固件

固件由 `gen_zmk.py` 生成：6 层 × 42 键，外加一组检查：

- 所有键码都在 ZMK v0.3 的定义里；
- **PCB → 固件端到端**：按 PCB 上的实际连线反推，42 个位置都对应正确的物理按键；
- 设备树用 Zephyr 官方的 dtlib 解析通过；
- 双功能键的属性对照 ZMK v0.3 官方定义；
- 95 个可打印 ASCII 字符都能打出来。

但这部分最有意思的不是检查，而是**规格从哪里来**。

我的 Mac 键盘重复设得很激进：按住 150ms 开始重复，之后每 15ms 一次，比系统设置里能拉到的最快一档还快。拇指键一键两用（轻按出字、按住切层）在这种设置下很容易误触。于是每个拇指键按用途单独定规则：

```python
# 略去了部分字段
HOLD_TAPS = {
    # 空格|导航层：前面刚按过字母 → 直接出空格；Neovim 的 Leader 是空格，连按也不会误切层
    "lt_spc": dict(flavor="tap-preferred", term=200, idle=150, quick=175),
    # 回车|符号层：写 foo( 要在刚打完字时立刻进层 → 不能加 idle，用 balanced
    "lt_ent": dict(flavor="balanced", term=200, idle=None, quick=175),
    # Tab|Ctrl：Tab 常紧跟在回车后（缩进）→ idle 直接出 Tab
    "mt_tab": dict(flavor="balanced", term=200, idle=125, quick=175),
}
```

这里发生过一次"命题写错了"。AI 起初建议把 Caps Lock 改成 Ctrl，理由是很多 Mac 程序员都这么改。可读了我的 Rime（鼠须管 + 雾凇拼音）配置才发现：**Caps Lock 是我切换中英文的键**，单独点一下左 Shift 也会切。那个建议会把我的输入法切换键弄没。

用 Lean 的话说，这是一个**关于错误命题的完美证明**：键位设计本身没毛病，只是它满足的不是我的需求。从那以后的规矩是：**每个改动先对照真实的配置文件**，而不是对照"大多数人会怎么做"。一些因此被删掉或改掉的东西：

- home row mods（本行字母兼做修饰键）和 Hyper 键：误触最多，我也用不上，删掉；
- Esc 保持普通键：Vim 里零延迟；
- 退格只放在右上角，和 MacBook 一样，按住连删；拇指中间那个键改成纯数字层键。这一条是我自己提的，比原方案简单。

## 八、为什么这样学

传统的学法是**先学工具，再学领域**：先学会 KiCad 的界面和快捷键，画原理图、布线、跑 DRC，下单，等板子回来发现问题，再学为什么。

这次的顺序反过来了：

| | 先学工具 | Code as policy |
|---|---|---|
| 第一步 | 学软件怎么操作 | 写下"必须成立的事" |
| 出错时 | 板子回来才发现 | 检查 FAIL，下单前发现 |
| 学到的东西存在哪 | 脑子里、笔记里 | 可执行的检查里，每次改动自动重跑 |
| AI 的角色 | 帮忙查操作步骤 | 写设计、写检查；但不当裁判 |

**每一条失败的检查都是一节课。** 为什么过孔离钻孔太近不行？为什么 COL2ROW 矩阵里二极管负极要朝行线？为什么生产文件要用另一个库读回来？为什么背面元件的角度会被镜像？这些问题我原本根本不知道该问。现在它们都以 `check(...)` 的形式留在仓库里，**这份检查清单本身就是我的 PCB 笔记，而且能执行。**

还有一个原因很现实：一块废板要花真金白银。我对 AI 只有一条硬要求：**不确定的东西，用代码验算一遍；验算不了的，明确告诉我。** 这句话后来变成了整个项目的结构。

代价也要说清楚：

- **写检查要时间。** `verify.py` 有 381 行，比电路本身（173 行）还长。
- **检查只覆盖你想到的东西。** 和 Lean 一样，内核只保证你写下的命题；命题之外的世界，它一无所知。
- **有些事只有实物能回答。** 手感、蓝牙距离、打印误差，代码帮不上忙。
- **工具年轻。** tscircuit 的问题要自己绕，某些导出行为要靠人眼确认。

## 九、现状

诚实地说：**这把键盘还没有做出来。** PCB 设计和全部检查已经完成，生产文件已经生成；报价工具估算 PCB 加贴片每半边约 67 美元（5 片板、贴 2 片），两半约 135 美元，国内下单通常更便宜。还没做的是：固件在 GitHub Actions 上真正编译一次、上传嘉立创看贴片预览、下单、打印外壳、组装。等实物到手，`sorry` 清单上的每一项都会有答案，到时候再写一篇。

代码在 [BriceLucifer/keyboard](https://github.com/BriceLucifer/keyboard)。

## 下一篇

键盘是"用现成的芯片做板子"。接下来两篇往下走一层，去做芯片本身，规矩也换了形式：

- **黄金模型就是定理的陈述**：一个 numpy 写的、逐位精确的参考实现；
- **RTL 就是证明**：Verilog 写的硬件；
- **逐位比对、逐像素比对就是内核**：硬件的每一个输出都必须和参考完全一样。

[第二篇](/posts/code-as-policy-02-gpu-2d-to-3d/)从一颗真实流片的极简 GPU 出发，回答一个问题：**为什么 3D 渲染需要一种和 2D 时代完全不同的芯片？**
