# Chapter 5 学习笔记：Monte Carlo Methods（蒙特卡洛方法）

> 本章结构严格按目录：先用 **Mean estimation** 做动机，再给出最简的 **MC Basic**（把 policy iteration 变成 model-free），随后是 **MC Exploring Starts**（ES）改进采样与更新效率，最后用 **MC-ε-Greedy** 在没有 exploring starts 的情况下学习，并讨论 ε-greedy 的探索-利用权衡。

---

## 5.1 Motivating example: Mean estimation（动机：均值估计）

### 5.1.1 问题
给定独立同分布样本 $X_1,X_2,\dots$，估计均值
$$
\mu=\mathbb{E}[X].
$$

### 5.1.2 增量形式（本章思想的“最小原型”）
样本均值 $\hat\mu_n=\frac{1}{n}\sum_{i=1}^n X_i$ 可写成递推：
$$
\hat\mu_{n+1}=\hat\mu_n+\frac{1}{n+1}\bigl(X_{n+1}-\hat\mu_n\bigr).
$$

解释：
- 每次用一个新样本 $X_{n+1}$ 更新估计
- 更新幅度由步长 $\alpha_{n+1}=1/(n+1)$ 控制
- “样本平均逼近期望”就是最基础的 Monte Carlo 思想

---

## 5.2 MC Basic: The simplest MC-based algorithm（最简 MC 算法）

### 5.2.1 Converting policy iteration to be model-free（把策略迭代变成无模型）

回顾 Chapter 4 的策略迭代（Policy Iteration）需要模型 $p(s',r\mid s,a)$ 进行 Bellman 备份。

MC 的关键替换：
- 不做期望计算（不用模型）
- 直接从 episode 样本中得到回报 $G_t$
- 用样本均值近似 $v_\pi$ 或 $q_\pi$

本章默认 episodic setting，折扣回报：
$$
G_t=\sum_{k=0}^{T-t-1}\gamma^k r_{t+k+1}.
$$

### 5.2.2 The MC Basic algorithm（MC Basic 算法）

> 核心思路：  
> **(i)** 用当前策略采样很多条 episode  
> **(ii)** 用这些样本回报做“均值估计”，得到 $Q(s,a)$  
> **(iii)** 对 $Q$ 做贪心改进策略

#### 维护量
- $Q(s,a)$：动作价值估计
- $N(s,a)$：访问计数（或“用于更新的样本数”）

#### 回报样本的定义
对每条 episode：
$$
(S_0,A_0,R_1,S_1,A_1,R_2,\dots,S_{T})
$$
计算每个时刻的回报 $G_t$，并把它作为 $(S_t,A_t)$ 的一个样本。

#### 更新规则（样本均值 / 增量均值）
若某次得到样本回报 $G$ 对应 $(s,a)$，则：
- 计数更新：$N(s,a)\leftarrow N(s,a)+1$
- 均值更新：
$$
Q(s,a)\leftarrow Q(s,a)+\frac{1}{N(s,a)}\bigl(G-Q(s,a)\bigr).
$$

#### 策略改进（贪心）
$$
\pi(s)\in \arg\max_a Q(s,a).
$$

> 备注：书里若区分 first-visit / every-visit，则只影响“episode 内同一对 $(s,a)$ 是否重复更新”的细节，主框架不变。

---

### 5.2.3 Illustrative examples（例子要点）

你应从例子中读出的结论通常是：
1. MC Basic 能在无模型情况下逐步逼近“贪心改进”后的更优策略  
2. 但若某些 $(s,a)$ 很少被访问，$Q(s,a)$ 学得慢、方差大  
3. 若初始覆盖不足，可能“早早锁死”在次优动作（探索不足问题）

---

## 5.3 MC Exploring Starts（MC-ES：探索性起始）

### 5.3.1 Utilizing samples more efficiently（更高效地利用样本）

动机：MC Basic 的样本利用率可能不高（尤其在 early stage），主要瓶颈在于：
- 许多 episode 的开头重复经历相同片段
- 一些关键的 $(s,a)$ 很难被访问到

Exploring Starts（ES）的核心假设：
- 每个 episode 的起始 $(S_0,A_0)$ 能以正概率覆盖所有可能的状态-动作对

在 ES 假设下，可以更均匀地覆盖 $(s,a)$，从而提升样本效率。

### 5.3.2 Updating policies more efficiently（更高效地更新策略）

在 MC Basic 中，策略可能是“整轮采样后再统一更新”。

更高效的做法（常见思路）：
- 采到一条 episode 后就立即更新相关 $(s,a)$ 的 $Q$
- 并对涉及到的状态做局部贪心改进（或周期性改进）
- 这样策略改进的频率更高，迭代更快

### 5.3.3 Algorithm description（MC-ES 算法描述）

> 典型 MC-ES 控制的骨架（按“评估 + 改进”写）

- 初始化：对所有 $(s,a)$ 设 $Q(s,a)$（可为 0），并初始化策略 $\pi$（可随机）
- repeat（对每个 episode）：
  1. 用 **exploring start** 机制选定起始 $(S_0,A_0)$
  2. 随后按当前策略 $\pi$ 生成完整 episode
  3. 对 episode 中出现的每个 $(s,a)$，计算其回报样本 $G$ 并更新 $Q(s,a)$（均值/增量）
  4. 对每个出现的状态 $s$，做贪心改进：
     $$
     \pi(s)\in\arg\max_a Q(s,a).
     $$
- until 收敛（策略稳定或性能达标）

---

## 5.4 MC-ε-Greedy: Learning without exploring starts（无 ES 的 ε-greedy MC）

ES 假设往往不现实：你无法人为“指定任意起始 $(s,a)$”。

解决思路：让策略本身持续探索——采用 **ε-greedy**。

### 5.4.1 ε-greedy policies（ε-greedy 策略）

给定动作价值估计 $Q$，定义 ε-greedy 策略：
- 以概率 $1-\epsilon$ 选贪心动作 $a^*(s)\in\arg\max_a Q(s,a)$
- 以概率 $\epsilon$ 在动作集合中随机选（常用均匀分布）

一种常见写法（动作数为 $|\mathcal{A}(s)|$）：
$$
\pi(a\mid s)=
\begin{cases}
1-\epsilon+\frac{\epsilon}{|\mathcal{A}(s)|}, & a=a^*(s),\\[6pt]
\frac{\epsilon}{|\mathcal{A}(s)|}, & a\ne a^*(s).
\end{cases}
$$

直觉：保证每个动作都有非零概率被选到，从而 $Q(s,a)$ 有机会被学习。

---

### 5.4.2 Algorithm description（MC-ε-Greedy 算法描述）

> 骨架：用当前 ε-greedy 策略采样 → MC 更新 $Q$ → 用 $Q$ 重新定义 ε-greedy 策略

- 初始化：$Q(s,a)$ 任意；选择 $\epsilon\in(0,1)$；初始化 ε-greedy 策略 $\pi$
- repeat（对每个 episode）：
  1. 按当前 ε-greedy 策略 $\pi$ 采样一条 episode
  2. 计算回报 $G_t$
  3. 用 $G_t$ 更新 episode 中出现的 $Q(S_t,A_t)$（样本均值或增量均值）
  4. 对涉及到的状态 $s$，用更新后的 $Q$ 重定义 ε-greedy 策略 $\pi(\cdot\mid s)$
- until 收敛或达到预算

---

### 5.4.3 Illustrative examples（例子要点）

你应从例子中读出的结论通常是：
1. 相比 ES，ε-greedy 用“策略随机性”替代“起始覆盖”
2. $\epsilon$ 太小：探索不足，可能陷入次优  
3. $\epsilon$ 太大：探索过多，策略性能被随机性拖累  
4. 实践中常用 $\epsilon$ 递减（例如从 0.2 降到 0.01），以实现“先探索后利用”

---

## 5.5 Exploration and exploitation of ε-greedy policies（ε-greedy 的探索-利用分析）

### 5.5.1 权衡关系
- 探索（exploration）：保证充分访问，减少估计偏差/盲区
- 利用（exploitation）：用当前最优动作获得更高即时收益

ε-greedy 的关键参数就是 $\epsilon$：
- 小 $\epsilon$：更利用、更快提升短期回报，但可能学不到更优动作
- 大 $\epsilon$：更探索，长期更可靠，但短期性能差

### 5.5.2 常见策略：ε 随时间衰减
一个常见设定：
$$
\epsilon_t \downarrow 0,
$$
保证早期充分探索，后期趋向贪心以逼近最优策略。

---

## 5.6 Summary（本章小结）

- MC 用 episode 回报 $G_t$ 的样本均值来估计价值函数，实现 model-free 的策略评估
- MC Basic：最简单的“采样—估计—贪心改进”框架
- MC-Exploring Starts：通过起始覆盖保证所有 $(s,a)$ 被访问，提高样本与更新效率
- MC-ε-Greedy：不依赖 ES，通过策略随机性持续探索
- ε-greedy 的核心是探索-利用权衡，实践中常配合 $\epsilon$ 衰减

---

## 5.7 Q&A（常见问答）

**Q1：MC 和 DP 的核心差别是什么？**  
A：DP 需要模型做期望备份；MC 不需要模型，用回报样本做均值估计。

**Q2：为什么 MC 往往要求 episodic？**  
A：MC 需要“完整回合”的回报 $G_t$；continuing 任务若没有终止，$G_t$ 计算与方差控制会更困难（通常需要折扣或人为截断）。

**Q3：Exploring Starts 现实吗？**  
A：通常不现实，因为你很难指定任意 $(S_0,A_0)$；因此引入 ε-greedy 等“持续探索”机制。

**Q4：ε 应该取多大？**  
A：没有统一最优值；常见做法是早期较大、后期衰减（例如 $0.2\to 0.01$），用验证性能来调参。

**Q5：MC 更新为什么像“均值估计”？**  
A：因为 $Q(s,a)$ 本质是 $\mathbb{E}[G\mid s,a]$，用样本均值逼近期望就是 MC 的核心统计思想。
