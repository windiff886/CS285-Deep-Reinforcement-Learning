# Chapter 10 学习笔记：Actor-Critic Methods（行动者-评论家方法）

> 本章主线：把 Chapter 9 的策略梯度（高方差、需要完整回合）与 Chapter 7/8 的 TD 价值学习（低方差、可在线）结合起来。  
> - **Actor（行动者）**：参数化策略 $\pi_\theta$（或确定性策略 $\mu_\theta$），负责改进策略  
> - **Critic（评论家）**：学习价值/优势（$V_w, Q_w, A_w$），负责提供低方差的学习信号  
> 目录结构：最简单 QAC → A2C → 离策略 actor-critic（重要性采样 + off-policy PG 定理）→ 确定性 actor-critic（DPG 定理）。

---

## 10.1 The simplest actor-critic algorithm (QAC)（最简单 Actor-Critic：QAC）

### 10.1.1 基本构件
- 策略（actor）：$\pi_\theta(a\mid s)$
- 动作价值（critic）：$Q_w(s,a)\approx q_{\pi_\theta}(s,a)$

### 10.1.2 学习信号：用 $Q_w$ 替代真实回报
Chapter 9 的策略梯度（折扣情形常见形式）：
$$
\nabla_\theta J(\theta)\propto
\mathbb{E}\bigl[\nabla_\theta\log\pi_\theta(A\mid S)\;q_{\pi_\theta}(S,A)\bigr].
$$

QAC 的思路：用 critic 的估计 $Q_w$ 代替真实 $q_{\pi_\theta}$：
$$
\theta \leftarrow \theta + \alpha_\theta\;\nabla_\theta\log\pi_\theta(A_t\mid S_t)\;Q_w(S_t,A_t).
$$

### 10.1.3 Critic 如何更新（TD 方式）
用 Sarsa 风格的一步 TD 目标（on-policy）：
$$
\delta_t
=
R_{t+1}+\gamma Q_w(S_{t+1},A_{t+1})-Q_w(S_t,A_t).
$$

若 $Q_w$ 可微（如线性/神经网络），半梯度更新：
$$
w \leftarrow w + \alpha_w\;\delta_t\;\nabla_w Q_w(S_t,A_t).
$$

> 直觉：critic 用 TD 学 $Q$；actor 用 $Q$ 作为“好坏信号”更新策略。

### 10.1.4 QAC 的主要问题（引出 A2C）
直接用 $Q_w$ 作为权重会有较大方差，且与 baseline 技巧相比不够稳健；因此常改用 advantage 形式。

---

## 10.2 Advantage actor-critic (A2C)（优势 Actor-Critic）

> A2C 的关键：用 **优势函数** 作为权重，从而显著降低方差并保留无偏性。

### 10.2.1 Baseline invariance（基线不变性）

策略梯度有一个关键性质：对任意只依赖状态的函数 $b(s)$，
$$
\mathbb{E}\Bigl[\nabla_\theta\log\pi_\theta(A\mid S)\;b(S)\Bigr]=0.
$$

因此可以在权重中减去 baseline 而不改变期望梯度：
$$
\nabla_\theta J(\theta)\propto
\mathbb{E}\Bigl[\nabla_\theta\log\pi_\theta(A\mid S)\;\bigl(q_{\pi_\theta}(S,A)-b(S)\bigr)\Bigr].
$$

选取最常用 baseline：
$$
b(S)=v_{\pi_\theta}(S),
$$
得到优势函数：
$$
A_{\pi_\theta}(S,A)=q_{\pi_\theta}(S,A)-v_{\pi_\theta}(S).
$$

> 直觉：优势刻画“该动作比该状态的平均水平好多少”，能显著降方差。

---

### 10.2.2 Algorithm description（A2C 算法描述）

A2C 常用 critic 学 **状态价值** $V_w(s)$，并用 TD 误差近似优势。

#### (1) Critic：TD(0) 更新 $V_w$
TD 误差：
$$
\delta_t = R_{t+1}+\gamma V_w(S_{t+1})-V_w(S_t).
$$

更新：
$$
w \leftarrow w + \alpha_w\;\delta_t\;\nabla_w V_w(S_t).
$$

#### (2) Actor：用优势（或用 $\delta_t$ 作为优势估计）更新策略
用 $\hat A_t=\delta_t$ 作为优势估计（最常见的一步 advantage）：
$$
\theta \leftarrow \theta + \alpha_\theta\;\nabla_\theta\log\pi_\theta(A_t\mid S_t)\;\hat A_t
\quad\text{with}\quad \hat A_t=\delta_t.
$$

#### (3) 加上熵正则（实现中常用）
为鼓励探索，可加入熵项：
$$
\theta \leftarrow \theta + \alpha_\theta\Bigl(
\nabla_\theta\log\pi_\theta(A_t\mid S_t)\;\hat A_t
+ \beta \nabla_\theta \mathcal{H}(\pi_\theta(\cdot\mid S_t))
\Bigr),
$$
其中 $\mathcal{H}$ 是策略熵，$\beta>0$ 控制强度。

#### (4) A2C 伪代码（高层）
- 初始化 $\theta,w$
- for each step:
  1. $A_t\sim\pi_\theta(\cdot\mid S_t)$，执行得 $R_{t+1},S_{t+1}$
  2. $\delta_t\leftarrow R_{t+1}+\gamma V_w(S_{t+1})-V_w(S_t)$
  3. $w\leftarrow w+\alpha_w \delta_t\nabla_w V_w(S_t)$
  4. $\theta\leftarrow\theta+\alpha_\theta \delta_t\nabla_\theta\log\pi_\theta(A_t\mid S_t)$（可加熵正则）

---

## 10.3 Off-policy actor-critic（离策略 Actor-Critic）

> 动机：on-policy 方法样本效率低（数据只能来自当前策略）。  
> off-policy 允许用行为策略 $b$ 采样，同时学习/改进目标策略 $\pi_\theta$，从而提高样本复用与探索灵活性。

### 10.3.1 Importance sampling（重要性采样）

当数据由行为策略 $b(a\mid s)$ 生成，但我们想估计目标策略 $\pi_\theta(a\mid s)$ 下的期望时，引入重要性权重：
$$
\rho_t = \frac{\pi_\theta(A_t\mid S_t)}{b(A_t\mid S_t)}.
$$

对期望的基本替换：
$$
\mathbb{E}_{A\sim\pi_\theta}[f(S,A)]
=
\mathbb{E}_{A\sim b}\bigl[\rho f(S,A)\bigr].
$$

> 实践中常对 $\rho$ 做截断/归一化以控制方差（教材可能在例子或算法中强调）。

---

### 10.3.2 The off-policy policy gradient theorem（离策略策略梯度定理）

离策略版本的结论通常表现为：在合适的状态分布（由行为策略诱导）下，目标策略梯度可写成带重要性权重的形式，例如（概念表达）：
$$
\nabla_\theta J(\theta)
=
\mathbb{E}_{S\sim d_b,\;A\sim b}\Bigl[
\rho(S,A)\;\nabla_\theta\log\pi_\theta(A\mid S)\;q_{\pi_\theta}(S,A)
\Bigr],
$$
其中 $d_b$ 是行为策略诱导的（稳态或折扣）状态分布，$\rho=\pi_\theta/b$。

> 记忆点：off-policy 需要修正“动作分布差异”；常用工具就是重要性采样。

---

### 10.3.3 Algorithm description（离策略 Actor-Critic 算法）

典型骨架（与目录一致的最小实现逻辑）：

#### (1) 行为策略采样
用 $b(\cdot\mid s)$ 生成转移 $(S_t,A_t,R_{t+1},S_{t+1})$。

#### (2) Critic 更新（可用 TD，可能也带权重）
以状态价值 critic 为例：
$$
\delta_t=R_{t+1}+\gamma V_w(S_{t+1})-V_w(S_t),
\qquad
w \leftarrow w+\alpha_w \delta_t\nabla_w V_w(S_t).
$$

（教材若采用加权 TD，可能出现 $\rho_t$ 乘在 TD 误差或梯度上；写作时按你书的版本替换即可。）

#### (3) Actor 更新（带重要性权重）
$$
\theta \leftarrow \theta + \alpha_\theta\;\rho_t\;\nabla_\theta\log\pi_\theta(A_t\mid S_t)\;\hat A_t.
$$

其中 $\hat A_t$ 可取
- $\delta_t$（一步 advantage）
- 或由 critic 给出的 $Q_w - V_w$ 估计

---

## 10.4 Deterministic actor-critic（确定性 Actor-Critic）

> 动机：连续动作空间下，随机策略需要对动作分布积分；确定性策略直接输出动作 $a=\mu_\theta(s)$，可得到更高效的梯度形式（尤其在高维连续控制中）。

### 10.4.1 The deterministic policy gradient theorem（确定性策略梯度定理）

令确定性策略 $a=\mu_\theta(s)$，目标是最大化某性能度量 $J(\theta)$。  
确定性策略梯度定理给出（概念形式）：
$$
\nabla_\theta J(\theta)
=
\mathbb{E}_{S\sim d^{\mu_\theta}}
\Bigl[
\nabla_\theta \mu_\theta(S)\;\nabla_a Q^{\mu_\theta}(S,a)\big|_{a=\mu_\theta(S)}
\Bigr].
$$

解释：
- $\nabla_a Q(S,a)$ 告诉你“动作朝哪个方向能提升价值”
- $\nabla_\theta \mu_\theta(S)$ 把“动作方向”链式传回到参数 $\theta$

> 这是连续控制中 DDPG/TD3/SAC 等方法的理论基石（具体算法细节通常在后续或扩展章节出现）。

---

### 10.4.2 Algorithm description（确定性 Actor-Critic 算法）

典型骨架（最小版）：

#### (1) Critic：学习 $Q_w(s,a)$
使用 Q-learning 风格目标（或 TD 目标），例如：
$$
y_t = R_{t+1}+\gamma Q_w(S_{t+1},\mu_\theta(S_{t+1})),
$$
误差：
$$
\delta_t = y_t - Q_w(S_t,A_t).
$$
更新：
$$
w \leftarrow w + \alpha_w\;\delta_t\;\nabla_w Q_w(S_t,A_t).
$$

#### (2) Actor：用 DPG 梯度更新
$$
\theta \leftarrow \theta + \alpha_\theta\;
\nabla_\theta \mu_\theta(S_t)\;
\nabla_a Q_w(S_t,a)\big|_{a=\mu_\theta(S_t)}.
$$

#### (3) 探索（实现必须考虑）
确定性策略本身不随机，采样时通常加入探索噪声：
$$
A_t = \mu_\theta(S_t) + \epsilon_t,
$$
其中 $\epsilon_t$ 是噪声过程（如高斯噪声等）。

---

## 10.5 Summary（本章小结）

- Actor-Critic 将策略梯度（actor）与 TD 价值学习（critic）结合：在线、低方差、可扩展
- QAC：critic 学 $Q$，actor 用 $Q$ 作为权重更新 $\pi_\theta$
- A2C：利用 baseline 不变性，用优势（常用 TD 误差 $\delta$）降方差并稳定训练
- Off-policy actor-critic：用重要性采样修正行为策略与目标策略分布差异，提高样本效率
- Deterministic actor-critic：连续动作下用确定性策略梯度
  $$
  \nabla_\theta J = \mathbb{E}\bigl[\nabla_\theta \mu_\theta(S)\nabla_a Q(S,a)|_{a=\mu(S)}\bigr]
  $$

---

## 10.6 Q&A（常见问答）

**Q1：Actor-Critic 相比 REINFORCE 最大优势是什么？**  
A：REINFORCE 用 MC 回报方差大且需等回合结束；Actor-Critic 用 TD/优势信号可在线更新，方差显著更低。

**Q2：为什么 baseline 不会改变期望梯度？**  
A：因为对固定状态 $S$，
$$
\sum_a \pi_\theta(a\mid S)\nabla_\theta\log\pi_\theta(a\mid S)=\nabla_\theta\sum_a\pi_\theta(a\mid S)=0.
$$

**Q3：off-policy 为什么需要重要性采样？**  
A：因为数据来自 $b$ 而非 $\pi_\theta$，必须用 $\rho=\pi_\theta/b$ 修正动作分布差异，否则梯度估计会偏。

**Q4：确定性策略为什么适合连续动作？**  
A：避免对动作分布积分/采样带来的额外方差，梯度可直接通过 $\nabla_a Q$ 链式传播。

**Q5：Actor-Critic 的常见不稳定来源有哪些？**  
A：critic 估计偏差会传递到 actor；off-policy + function approximation + bootstrapping 组合更敏感，常需额外稳定化技巧（例如目标网络、截断权重等，具体依教材后续章节展开）。
