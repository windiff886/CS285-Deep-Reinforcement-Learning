# Chapter 4 学习笔记：Value Iteration and Policy Iteration（值迭代与策略迭代）

> 本章目标：在**已知模型** $p(s',r\mid s,a)$ 的前提下，计算最优状态价值 $v_*$ 与最优策略 $\pi_*$。  
> 两条主线：
> - **Value Iteration（VI）**：直接迭代 Bellman 最优算子 $T_*$  
> - **Policy Iteration（PI）**：交替做策略评估（求 $v_\pi$）与策略改进（贪心更新 $\pi$）  
> 以及它们之间的折中：**Truncated Policy Iteration（TPI）**。

---

## 4.1 Value iteration（值迭代）

### 4.1.0 基本形式（算子形式）
Bellman 最优算子：
$$
(T_* v)(s)\triangleq \max_{a\in\mathcal{A}(s)}\sum_{s',r}p(s',r\mid s,a)\,[r+\gamma v(s')].
$$

值迭代的核心更新：
$$
v_{k+1}=T_*v_k.
$$

当 $k\to\infty$ 时，在标准有限 MDP、$\gamma<1$ 等条件下，$v_k\to v_*$。

---

### 4.1.1 Elementwise form and implementation（逐元素形式与实现）

#### (1) 逐状态更新（elementwise backup）
对每个状态 $s$：
$$
v_{k+1}(s)=\max_{a}\sum_{s',r}p(s',r\mid s,a)\,[r+\gamma v_k(s')].
$$

#### (2) 提取贪心策略（随时可做）
从当前 $v_k$ 提取策略：
$$
\pi_k(s)\in \arg\max_{a}\sum_{s',r}p(s',r\mid s,a)\,[r+\gamma v_k(s')].
$$

#### (3) 停止准则（实现最常用）
最大变化量：
$$
\Delta_k=\max_{s}|v_{k+1}(s)-v_k(s)|.
$$
当 $\Delta_k<\theta$ 停止，输出 $\pi_k$（或用最终 $v_k$ 再贪心一次）。

> 实现细节：同步更新（用旧 $v_k$ 计算全体 $v_{k+1}$）与原地更新（in-place）均可；原地更新通常更快。

#### (4) 伪代码（与实现对齐）
- 输入：模型 $p(s',r\mid s,a)$，折扣 $\gamma$，阈值 $\theta$
- 初始化：$v(s)\leftarrow 0$（或任意）
- repeat:
  - $\Delta\leftarrow 0$
  - for each $s\in\mathcal{S}$:
    - $v_{\text{old}}\leftarrow v(s)$
    - $v(s)\leftarrow \max_a \sum_{s',r}p(s',r\mid s,a)\,[r+\gamma v(s')]$
    - $\Delta\leftarrow \max(\Delta,\ |v(s)-v_{\text{old}}|)$
- until $\Delta<\theta$
- 输出策略：$\pi(s)\in\arg\max_a \sum_{s',r}p(s',r\mid s,a)\,[r+\gamma v(s')]$

---

### 4.1.2 Illustrative examples（例子要点）

从例子中你应掌握的“观察点”：
1. $v_k$ 的更新是**向 $v_*$ 的单调逼近/收缩逼近**（取决于初始化与问题结构）
2. 每次更新都在做“最优一步备份”：只看一步 + 折扣后的未来估计
3. 当 $v_k$ 足够接近 $v_*$ 时，贪心策略通常已稳定（policy stabilizes before value fully converges 的现象很常见）

---

## 4.2 Policy iteration（策略迭代）

### 4.2.0 两步循环：评估 + 改进
策略迭代每轮做：
1. **Policy Evaluation**：求 $v_{\pi}$  
2. **Policy Improvement**：对 $v_{\pi}$ 贪心更新策略 $\pi$

---

### 4.2.1 Algorithm analysis（算法分析）

#### (1) 策略改进定理（核心保证）
若 $\pi'$ 对 $v_\pi$ 贪心，则：
$$
v_{\pi'}(s)\ge v_\pi(s),\quad \forall s.
$$

含义：每次改进不会变差，通常会变好（除非已最优）。

#### (2) 有限状态下的终止性（常见结论）
在有限 MDP 中，可能的确定性策略数量有限；而每次非平凡改进都会严格提升某些状态的价值，因此策略迭代会在有限步内达到最优策略（或达到一个最优策略集合中的某一个）。

#### (3) 计算代价对比（直觉）
- PI：外层迭代次数少，但每次评估可能贵
- VI：单次便宜，但可能需要更多轮
这也是后续 4.3 引入 truncated PI 的动机。

---

### 4.2.2 Elementwise form and implementation（逐元素形式与实现）

#### (A) Policy Evaluation（逐元素）
固定策略 $\pi$ 后的 Bellman 期望方程：
$$
v_\pi(s)=\sum_a \pi(a\mid s)\sum_{s',r}p(s',r\mid s,a)\,[r+\gamma v_\pi(s')].
$$

实际实现常用迭代评估（直到近似收敛）：
$$
v_{m+1}(s)=\sum_a \pi(a\mid s)\sum_{s',r}p(s',r\mid s,a)\,[r+\gamma v_m(s')].
$$

停止准则同样可用：
$$
\Delta=\max_s|v_{m+1}(s)-v_m(s)|<\theta_{\text{eval}}.
$$

#### (B) Policy Improvement（逐元素）
基于当前 $v_\pi$ 的贪心改进：
$$
\pi'(s)\in\arg\max_a \sum_{s',r}p(s',r\mid s,a)\,[r+\gamma v_\pi(s')].
$$

#### (C) PI 伪代码
- 初始化：任意策略 $\pi$
- repeat:
  1. **评估**：用迭代法求近似 $v_\pi$
  2. **改进**：对每个 $s$，令
     $$
     \pi_{\text{new}}(s)\in\arg\max_a \sum_{s',r}p(s',r\mid s,a)\,[r+\gamma v_\pi(s')]
     $$
  3. 若 $\pi_{\text{new}}=\pi$ 则停止；否则 $\pi\leftarrow \pi_{\text{new}}$
- 输出：$\pi$

---

### 4.2.3 Illustrative examples（例子要点）

从例子中你应掌握：
1. 策略通常在少数轮改进后就稳定
2. 评估阶段越精确，外层策略改进轮数往往越少，但单轮更贵
3. PI 常呈现“跳跃式提升”：一次改进可能显著改变策略与价值

---

## 4.3 Truncated policy iteration（截断策略迭代 / 截断评估）

> 动机：PI 的评估可能太贵；VI 的收敛可能太慢。TPI 在两者间折中：每轮只做**有限步评估**（不求解到收敛），然后立刻改进。

### 4.3.1 Comparing value iteration and policy iteration（VI vs PI 对比）

可以用“一轮开销”和“收敛轮数”来理解：
- VI：每轮一次最优备份 $T_*$（便宜）→ 轮数多
- PI：每轮要把 $v_\pi$ 评估到近似收敛（贵）→ 轮数少
- TPI：每轮只做 $m$ 次评估备份（中等）→ 轮数中等

极端情况：
- $m=1$：TPI 非常接近 VI（一次评估步 + 贪心）
- $m\to\infty$：TPI 退化为标准 PI（评估到收敛）

---

### 4.3.2 Truncated policy iteration algorithm（TPI 算法）

设定截断步数 $m$（或设定评估精度阈值较宽），每一轮：

1. **部分评估（仅做 $m$ 次）**  
   从当前 $v$ 出发，重复 $m$ 次：
   $$
   v \leftarrow T_\pi v,
   \quad\text{即}\quad
   v(s)\leftarrow \sum_a\pi(a\mid s)\sum_{s',r}p(s',r\mid s,a)\,[r+\gamma v(s')].
   $$

2. **策略改进（贪心）**
   $$
   \pi(s)\leftarrow \arg\max_a \sum_{s',r}p(s',r\mid s,a)\,[r+\gamma v(s')].
   $$

3. 重复直到策略稳定或达到预算

> 记忆：TPI 的“评估”不追求解方程，只做有限次 Bellman 期望备份。

---

## 4.4 Summary（本章小结）

- **Value Iteration**：迭代 $v\leftarrow T_*v$，实现简单、单轮便宜，可随时提取贪心策略  
- **Policy Iteration**：评估 $v_\pi$（近似解 Bellman 期望方程）+ 贪心改进，通常轮数少但评估昂贵  
- **Truncated Policy Iteration**：每轮只做有限次评估，折中 VI 与 PI 的计算特性  
- 三者共同点：都基于 Bellman backup（期望或最优），在有限 MDP 与 $\gamma<1$ 下具备良好收敛性质

---

## 4.5 Q&A（常见问答）

**Q1：VI 和 PI 的根本差别是什么？**  
A：VI 直接逼近 $v_*$ 的不动点；PI 通过“求 $v_{\pi}$”并贪心改进来逼近最优策略。

**Q2：为什么 PI 会在有限步内结束？**  
A：有限 MDP 下策略数有限；每次改进若策略改变通常会提升价值，因此不能无限改进而不重复。

**Q3：TPI 为什么是两者的统一？**  
A：评估步数 $m$ 控制“接近 VI 还是 PI”：$m=1$ 近似 VI，$m\to\infty$ 等价 PI。

**Q4：实现中同步更新与原地更新差别大吗？**  
A：原地更新通常更快收敛，但分析更复杂；同步更新更易推导与复现。

**Q5：如何选 $\theta$ 或截断步数 $m$？**  
A：看计算预算与精度需求；常见做法是先用较松的评估阈值/较小 $m$，策略稳定后再加严。
