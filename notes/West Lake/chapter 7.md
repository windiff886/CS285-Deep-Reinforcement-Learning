# Chapter 7 学习笔记：Temporal-Difference Methods（时序差分方法）

> 本章主线：在**无模型（model-free）**情形下学习价值函数。  
> 与 Monte Carlo（MC）不同，TD 不需要等 episode 结束，利用
> $$\text{bootstrap：用当前估计去估计未来}$$
> 从而实现**在线（online）**、**低方差**的学习。  
> 本章依目录依次覆盖：TD(0) 学状态价值、Sarsa 学动作价值、n-step Sarsa、Q-learning 学最优动作价值，以及统一视角。

---

## 7.1 TD learning of state values（TD 学习状态价值）

### 7.1.0 目标与场景
给定策略 $\pi$，目标是估计 $v_\pi(s)$。  
我们不使用模型 $p(s',r\mid s,a)$，只依赖采样到的转移：
$$
(S_t,A_t,R_{t+1},S_{t+1}).
$$

---

### 7.1.1 Algorithm description（算法描述：TD(0)）

#### (1) TD 目标与 TD 误差
TD(0) 用一步 bootstrap 目标：
$$
\text{TD target}_t \;=\; R_{t+1}+\gamma V(S_{t+1}).
$$

定义 TD 误差（temporal-difference error）：
$$
\delta_t \;=\; R_{t+1}+\gamma V(S_{t+1})-V(S_t).
$$

#### (2) 更新规则（表格型）
$$
V(S_t)\leftarrow V(S_t)+\alpha_t\,\delta_t.
$$

其中 $\alpha_t$ 为步长（学习率），通常满足随机逼近条件以保证收敛。

#### (3) 伪代码（按策略采样并在线更新）
- 初始化：对所有 $s$，$V(s)\leftarrow 0$（或任意）
- repeat（对每个 episode 或持续交互）：
  - 初始化 $S_0$
  - for $t=0,1,2,\dots$：
    - 按策略 $\pi$ 选择 $A_t\sim \pi(\cdot\mid S_t)$
    - 执行动作，观测 $R_{t+1},S_{t+1}$
    - $\delta_t\leftarrow R_{t+1}+\gamma V(S_{t+1})-V(S_t)$
    - $V(S_t)\leftarrow V(S_t)+\alpha\,\delta_t$
    - 若 $S_{t+1}$ 终止则 break，否则 $S_t\leftarrow S_{t+1}$

---

### 7.1.2 Property analysis（性质分析）

#### (1) TD vs MC：bootstrap 的利弊
- MC：用真实回报 $G_t$，**无偏**但方差大，需要 episode 结束  
- TD：用 $R_{t+1}+\gamma V(S_{t+1})$，有 bootstrap，可能引入偏差，但通常**方差更小**、更适合在线学习

#### (2) 备份视角（backup）
TD(0) 相当于对当前状态做一次“期望备份的随机样本版本”：
$$
V(s)\leftarrow V(s)+\alpha\Bigl(\underbrace{R+\gamma V(s')}_{\text{样本备份}}-V(s)\Bigr).
$$

#### (3) 在线与持续任务（continuing tasks）
TD 能在 continuing 场景持续更新，不必等待终止；这是其关键优势之一。

---

### 7.1.3 Convergence analysis（收敛性分析：高层结论）

> 本节的核心是把 TD(0) 视为 **Stochastic Approximation（SA）** 求解 Bellman 方程的不动点。

固定策略 $\pi$ 的 Bellman 期望方程：
$$
v_\pi = T_\pi v_\pi.
$$

TD(0) 可看作对 $v=T_\pi v$ 的随机逼近：
$$
V(S_t)\leftarrow V(S_t)+\alpha_t\Bigl(\widehat{T_\pi V}(S_t)-V(S_t)\Bigr),
$$
其中
$$
\widehat{T_\pi V}(S_t)=R_{t+1}+\gamma V(S_{t+1})
$$
是对 $(T_\pi V)(S_t)$ 的单样本估计。

典型收敛条件（表格型、有限状态、充分探索等）：
- 步长：$\sum_t \alpha_t=\infty,\;\sum_t \alpha_t^2<\infty$
- 在策略 $\pi$ 下，Markov 链满足适当遍历性（每个状态被反复访问）
- 奖励二阶矩有界等

则 $V\to v_\pi$（常以 a.s. 或 w.p.1 的形式陈述）。

---

## 7.2 TD learning of action values: Sarsa（TD 学习动作价值：Sarsa）

### 7.2.0 目标
学习给定（或逐步改进的）策略下的动作价值
$$
q_\pi(s,a)=\mathbb{E}_\pi[G_t\mid S_t=s,A_t=a].
$$

---

### 7.2.1 Algorithm description（算法描述：Sarsa）

Sarsa 的名字来自序列 $(S_t,A_t,R_{t+1},S_{t+1},A_{t+1})$。

#### (1) TD 目标与 TD 误差
Sarsa 的一步目标：
$$
\text{target}_t = R_{t+1}+\gamma Q(S_{t+1},A_{t+1}).
$$

TD 误差：
$$
\delta_t=R_{t+1}+\gamma Q(S_{t+1},A_{t+1})-Q(S_t,A_t).
$$

#### (2) 更新规则
$$
Q(S_t,A_t)\leftarrow Q(S_t,A_t)+\alpha\,\delta_t.
$$

#### (3) 伪代码
- 初始化：$Q(s,a)$ 任意；选择行为策略（常用 $\epsilon$-greedy）
- 对每个 episode：
  - 初始化 $S_0$
  - 选 $A_0\sim \pi(\cdot\mid S_0)$
  - for $t=0,1,2,\dots$：
    - 执行 $A_t$，观测 $R_{t+1},S_{t+1}$
    - 从 $\pi(\cdot\mid S_{t+1})$ 选 $A_{t+1}$
    - $\delta_t\leftarrow R_{t+1}+\gamma Q(S_{t+1},A_{t+1})-Q(S_t,A_t)$
    - $Q(S_t,A_t)\leftarrow Q(S_t,A_t)+\alpha\,\delta_t$
    - 若 $S_{t+1}$ 终止则 break
    - $S_t\leftarrow S_{t+1},\;A_t\leftarrow A_{t+1}$

---

### 7.2.2 Optimal policy learning via Sarsa（用 Sarsa 学最优策略）

Sarsa 是 **on-policy**：用同一个策略 $\pi$ 来产生数据并被评估。  
要用 Sarsa 逼近最优策略，常用 **GLIE**（Greedy in the Limit with Infinite Exploration）思想：
- 行为策略为 $\epsilon_t$-greedy，且 $\epsilon_t\downarrow 0$
- 同时保证每个 $(s,a)$ 被无限次访问

在该类条件下，$Q$ 会趋向 $q_*$，策略逐渐变贪心，收敛到最优（或某个最优）策略。

---

## 7.3 TD learning of action values: n-step Sarsa（n 步 Sarsa）

### 7.3.1 从 1-step 到 n-step：折中 MC 与 TD
- 1-step Sarsa：偏 TD，方差低但 bias 较大（bootstrap 强）
- MC：用完整回报，bias 小但方差大
- n-step：介于两者之间

### 7.3.2 n-step 回报（Sarsa 的 n-step target）
定义 n-step return（以 $Q$ bootstrap 收尾）：
$$
G_t^{(n)}
=
\sum_{k=0}^{n-1}\gamma^k R_{t+k+1}
+
\gamma^n Q(S_{t+n},A_{t+n}).
$$

更新：
$$
Q(S_t,A_t)\leftarrow Q(S_t,A_t)+\alpha\Bigl(G_t^{(n)}-Q(S_t,A_t)\Bigr).
$$

> 直觉：看更长的真实奖励序列，减少偏差；但 n 越大方差越大、延迟越大。

---

## 7.4 TD learning of optimal action values: Q-learning（TD 学最优动作价值：Q-learning）

### 7.4.1 Algorithm description（算法描述）

Q-learning 直接逼近 $q_*(s,a)$，其目标使用“最优备份”的 bootstrap：

#### (1) 目标与误差
$$
\text{target}_t = R_{t+1}+\gamma \max_{a'} Q(S_{t+1},a').
$$

TD 误差：
$$
\delta_t = R_{t+1}+\gamma \max_{a'}Q(S_{t+1},a')-Q(S_t,A_t).
$$

#### (2) 更新
$$
Q(S_t,A_t)\leftarrow Q(S_t,A_t)+\alpha\,\delta_t.
$$

---

### 7.4.2 Off-policy vs on-policy（离策略与同策略）

- **Sarsa（on-policy）**：目标用 $Q(S_{t+1},A_{t+1})$，其中 $A_{t+1}$ 来自行为策略  
- **Q-learning（off-policy）**：目标用 $\max_{a'}Q(S_{t+1},a')$，对应“目标策略是贪心”，但行为策略可以是探索性的

因此 Q-learning 可在用探索策略采样的同时，学习贪心最优策略对应的 $Q$。

---

### 7.4.3 Implementation（实现要点）

#### (1) 行为策略：通常用 $\epsilon$-greedy
用 $\epsilon$-greedy 产生探索数据：
$$
A_t \sim b(\cdot\mid S_t),\quad b=\epsilon\text{-greedy}(Q).
$$

#### (2) 终止状态处理
若 $S_{t+1}$ 为终止状态，常取 $Q(S_{t+1},\cdot)=0$，则 target 简化为 $R_{t+1}$。

#### (3) 学习率与访问
实践中可用常数 $\alpha$（更快但不严格收敛）或递减 $\alpha_t(s,a)$（更贴近理论收敛条件）。

---

### 7.4.4 Illustrative examples（例子要点）

你应从例子中掌握：
1. Q-learning 往往更“激进”，因为它更新时假设下一步会采取最优动作（$\max$）
2. 在存在探索噪声时，Sarsa 学到的策略可能更“保守”（尤其在有风险/惩罚的环境中）
3. 两者在同一环境中可能收敛到不同的行为风格，尤其当探索持续存在时

---

## 7.5 A unified viewpoint（统一视角）

### 7.5.1 统一形式：目标 = 样本备份
本章所有方法都可写成：
$$
\text{estimate} \leftarrow \text{estimate} + \alpha(\text{target}-\text{estimate}).
$$

差别仅在 **target（目标）** 怎么定义：

- TD(0)（状态价值）：
  $$
  \text{target}=R_{t+1}+\gamma V(S_{t+1})
  $$
- Sarsa（动作价值，on-policy）：
  $$
  \text{target}=R_{t+1}+\gamma Q(S_{t+1},A_{t+1})
  $$
- Q-learning（动作价值，off-policy）：
  $$
  \text{target}=R_{t+1}+\gamma \max_{a'}Q(S_{t+1},a')
  $$
- n-step Sarsa：
  $$
  \text{target}=G_t^{(n)}
  $$

### 7.5.2 Bellman 视角
- TD(0) / Sarsa：学习 $T_\pi$ 的不动点（给定/逐渐改进的策略）
- Q-learning：学习 $T_*$ 的不动点（最优性算子）

---

## 7.6 Summary（本章小结）

- TD 方法用 bootstrap，在不等待 episode 结束的情况下在线更新
- TD(0) 学 $v_\pi$：$\delta_t=R_{t+1}+\gamma V(S_{t+1})-V(S_t)$
- Sarsa 学 $q_\pi$（on-policy）：$\delta_t=R_{t+1}+\gamma Q(S_{t+1},A_{t+1})-Q(S_t,A_t)$
- n-step Sarsa 在偏差与方差之间折中：用 $n$ 步回报 $G_t^{(n)}$
- Q-learning 学 $q_*$（off-policy）：$\delta_t=R_{t+1}+\gamma\max_{a'}Q(S_{t+1},a')-Q(S_t,A_t)$
- 统一形式：所有方法都是“估计值向目标值的指数/递推逼近”

---

## 7.7 Q&A（常见问答）

**Q1：TD 为什么比 MC 更“在线”？**  
A：TD 的目标只需要一步转移 $(R_{t+1},S_{t+1})$，不需要等到 episode 结束计算 $G_t$。

**Q2：Sarsa 与 Q-learning 的核心差异是什么？**  
A：Sarsa 用实际执行的 $A_{t+1}$ 做 bootstrap（on-policy）；Q-learning 用 $\max_{a'}$ 假设未来最优（off-policy）。

**Q3：n-step Sarsa 的 n 越大越好吗？**  
A：不一定。n 大减小偏差但增大方差并引入延迟；通常需要结合环境与数据量调参。

**Q4：为什么 Q-learning 可以 off-policy？**  
A：更新目标是贪心策略对应的 Bellman 最优备份，但采样行为可以是任意探索策略，只要能覆盖足够的状态-动作对。

**Q5：收敛依赖哪些关键条件？**  
A：通常需要充分探索（每个状态/动作对被反复访问）、合适步长（满足 SA 条件）、以及环境满足标准有限/遍历性假设等。
