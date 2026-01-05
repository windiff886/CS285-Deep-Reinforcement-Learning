# Chapter 2 学习笔记：State Values and Bellman Equation（状态价值与贝尔曼方程）

> 本章主线：先解释为什么要用 **return（回报）** 衡量策略好坏，并给出回报的计算方式；在此基础上定义 **状态价值** $v_\pi(s)$；推导 **Bellman 方程**；用例子说明其含义；再给出矩阵形式与两类求解方法（闭式 / 迭代）；最后从状态价值过渡到 **动作价值** $q_\pi(s,a)$，并写出对应的 Bellman 方程。

---

## 2.1 Motivating example 1: Why are returns important?（动机 1：为什么回报重要？）

### 2.1.1 仅看即时奖励不够
在序列决策中，一个动作的好坏不能只看当下奖励 $r_{t+1}$，因为动作会影响未来状态，从而影响未来一系列奖励。

### 2.1.2 用 return 衡量“长期好坏”
因此用从时刻 $t$ 开始的累计收益来评价“从当前起按策略行动会有多好”，这就是 **return** 的作用：把未来的奖励序列压缩成一个标量指标。

---

## 2.2 Motivating example 2: How to calculate returns?（动机 2：如何计算回报？）

### 2.2.1 折扣回报（discounted return）
本书采用折扣回报（episodic/continuing 均常用）：
$$
G_t \;=\; \sum_{k=0}^{\infty}\gamma^k\, r_{t+k+1},\qquad \gamma\in[0,1).
$$

解释：
- $\gamma$ 越小越短视（更看重近未来）
- $\gamma$ 越大越远视（更看重长远）

### 2.2.2 回报的递推形式（关键恒等式）
由定义直接得到：
$$
G_t \;=\; r_{t+1}+\gamma G_{t+1}.
$$

这条递推是推导 Bellman 方程的“桥”。

---

## 2.3 State values（状态价值）

### 2.3.1 定义：给定策略下的状态价值
给定策略 $\pi$，状态价值定义为：
$$
v_\pi(s)\;\triangleq\;\mathbb{E}_\pi\!\left[G_t\mid s_t=s\right].
$$

含义：从状态 $s$ 出发，之后始终按策略 $\pi$ 行动，期望折扣回报是多少。

### 2.3.2 终止状态（常用约定）
若 $s$ 为终止状态（episode 在此结束），常见约定：
$$
v_\pi(s)=0.
$$
（具体是否取 0 取决于奖励在“进入终止状态”时是否已经结算，写作时以教材约定为准。）

---

## 2.4 Bellman equation（贝尔曼方程）

设模型为 $p(s',r\mid s,a)$，策略为 $\pi(a\mid s)$。

### 2.4.1 推导（从定义到自洽递推）
从定义：
$$
v_\pi(s)=\mathbb{E}_\pi[G_t\mid s_t=s].
$$
代入 $G_t=r_{t+1}+\gamma G_{t+1}$：
$$
v_\pi(s)=\mathbb{E}_\pi[r_{t+1}+\gamma G_{t+1}\mid s_t=s].
$$
对下一状态与奖励展开全期望，并用
$$
\mathbb{E}_\pi[G_{t+1}\mid s_{t+1}=s']=v_\pi(s'),
$$
得到 Bellman 方程（状态价值形式）：
$$
v_\pi(s)
=
\sum_a \pi(a\mid s)\sum_{s',r}p(s',r\mid s,a)\,\Bigl[r+\gamma v_\pi(s')\Bigr].
$$

### 2.4.2 固定策略后的简化写法
定义策略诱导的联合分布：
$$
p_\pi(s',r\mid s)\;=\;\sum_a \pi(a\mid s)\,p(s',r\mid s,a).
$$
则 Bellman 方程也可写为：
$$
v_\pi(s)=\sum_{s',r}p_\pi(s',r\mid s)\,[r+\gamma v_\pi(s')].
$$

---

## 2.5 Examples for illustrating the Bellman equation（例子：理解 Bellman 方程）

> 本节通常通过小型 MDP/链式状态/网格世界等例子说明：  
> Bellman 方程是在做“一步展开”：**当前价值 = 一步奖励 + 折扣后的下一状态价值** 的期望。

### 2.5.1 极简链式例子（用于自检）
设 $s_1\to s_2\to s_T$，且
- 从 $s_1$ 到 $s_2$ 奖励 $1$
- 从 $s_2$ 到终止 $s_T$ 奖励 $2$
- $v(s_T)=0$

则
$$
v(s_2)=2+\gamma\cdot 0=2,\qquad
v(s_1)=1+\gamma v(s_2)=1+2\gamma.
$$

你应能用 Bellman 方程一行算出上述结果，并与“回报定义”核对一致。

---

## 2.6 Matrix-vector form of the Bellman equation（矩阵-向量形式）

假设有限状态集 $\mathcal{S}=\{1,\dots,|\mathcal{S}|\}$。

### 2.6.1 定义 $P_\pi$ 与 $r_\pi$
- 转移矩阵：
$$
P_\pi(s,s')=\sum_a \pi(a\mid s)\sum_r p(s',r\mid s,a).
$$
- 一步期望奖励向量：
$$
r_\pi(s)=\sum_a \pi(a\mid s)\sum_{s',r}p(s',r\mid s,a)\,r.
$$

### 2.6.2 向量方程
把 $v_\pi(s)$ 组成向量 $v_\pi$，则 Bellman 方程写为：
$$
v_\pi = r_\pi + \gamma P_\pi v_\pi.
$$

移项：
$$
(I-\gamma P_\pi)v_\pi=r_\pi.
$$

---

## 2.7 Solving state values from the Bellman equation（由 Bellman 方程求状态价值）

### 2.7.1 Closed-form solution（闭式解）
若 $(I-\gamma P_\pi)$ 可逆，则
$$
v_\pi=(I-\gamma P_\pi)^{-1}r_\pi.
$$

意义：策略评估（policy evaluation）等价于解线性方程组。  
局限：直接求逆通常代价高且数值不稳定，大规模问题不实用。

---

### 2.7.2 Iterative solution（迭代解）

定义 Bellman 期望算子：
$$
(T_\pi v)(s)\triangleq \sum_a \pi(a\mid s)\sum_{s',r}p(s',r\mid s,a)\,[r+\gamma v(s')].
$$

迭代策略评估（同步更新）：
$$
v_{k+1}=T_\pi v_k.
$$

逐元素形式：
$$
v_{k+1}(s)=\sum_a \pi(a\mid s)\sum_{s',r}p(s',r\mid s,a)\,[r+\gamma v_k(s')].
$$

常用停止准则：
$$
\Delta_k=\max_s |v_{k+1}(s)-v_k(s)|,\quad \Delta_k<\theta.
$$

---

### 2.7.3 Illustrative examples（例子要点）
你应从例子中掌握：
1. 迭代解就是反复应用 Bellman 备份（backup）
2. 初值不同可能影响收敛路径，但在标准条件下会收敛到同一个 $v_\pi$
3. 原地更新（in-place）通常比同步更新收敛更快（实现差异）

---

## 2.8 From state value to action value（从状态价值到动作价值）

### 2.8.1 定义：动作价值 $q_\pi(s,a)$
动作价值定义为：
$$
q_\pi(s,a)\triangleq \mathbb{E}_\pi\!\left[G_t\mid s_t=s,\ a_t=a\right].
$$

含义：在状态 $s$ 先执行动作 $a$，之后按 $\pi$ 行动，期望回报是多少。

### 2.8.2 $v_\pi$ 与 $q_\pi$ 的关系
由全期望：
$$
v_\pi(s)=\sum_a \pi(a\mid s)\,q_\pi(s,a).
$$

---

### 2.8.1 Illustrative examples（例子要点）
你应能在小 MDP 上计算并验证：
- 先算 $q_\pi(s,a)$（因为它直接对应“一步转移”）
- 再用 $v_\pi(s)=\sum_a\pi(a\mid s)q_\pi(s,a)$ 得到 $v_\pi$

---

### 2.8.2 The Bellman equation in terms of action values（动作价值的 Bellman 方程）

对 $q_\pi(s,a)$ 做一步展开：
$$
q_\pi(s,a)
=
\sum_{s',r}p(s',r\mid s,a)\Bigl[r+\gamma v_\pi(s')\Bigr].
$$

再把 $v_\pi(s')$ 写成对 $q_\pi$ 的期望：
$$
v_\pi(s')=\sum_{a'}\pi(a'\mid s')q_\pi(s',a'),
$$
代入得到纯 $q_\pi$ 形式的 Bellman 方程：
$$
q_\pi(s,a)
=
\sum_{s',r}p(s',r\mid s,a)\left[r+\gamma \sum_{a'}\pi(a'\mid s')q_\pi(s',a')\right].
$$

---

## 2.9 Summary（本章小结）

- 回报：
  $$
  G_t=\sum_{k\ge 0}\gamma^k r_{t+k+1},\quad G_t=r_{t+1}+\gamma G_{t+1}
  $$
- 状态价值：
  $$
  v_\pi(s)=\mathbb{E}_\pi[G_t\mid s_t=s]
  $$
- Bellman 方程（状态价值）：
  $$
  v_\pi(s)=\sum_a\pi(a\mid s)\sum_{s',r}p(s',r\mid s,a)\,[r+\gamma v_\pi(s')]
  $$
- 矩阵形式：$v_\pi=r_\pi+\gamma P_\pi v_\pi$
- 求解：闭式解 $(I-\gamma P_\pi)^{-1}r_\pi$；或迭代 $v_{k+1}=T_\pi v_k$
- 动作价值：$q_\pi(s,a)=\mathbb{E}_\pi[G_t\mid s_t=s,a_t=a]$
- 关系：$v_\pi(s)=\sum_a\pi(a\mid s)q_\pi(s,a)$
- Bellman 方程（动作价值）：
  $$
  q_\pi(s,a)=\sum_{s',r}p(s',r\mid s,a)\left[r+\gamma\sum_{a'}\pi(a'\mid s')q_\pi(s',a')\right]
  $$

---

## 2.10 Q&A（常见问答）

**Q1：为什么要引入折扣因子 $\gamma$？**  
A：表达时间偏好并确保 continuing 任务的回报有限；同时带来收敛性（例如迭代求解时的压缩性质）。

**Q2：Bellman 方程本质是什么？**  
A：对回报做“一步展开”的自洽关系：价值等于一步奖励加折扣后的下一状态价值的期望。

**Q3：闭式解与迭代解有什么区别？**  
A：闭式解是解线性系统/矩阵求逆，精确但代价高；迭代解便于大规模实现，可逐步逼近。

**Q4：为什么还要定义 $q_\pi(s,a)$？**  
A：动作价值把“选择动作的后果”显式化，是策略改进与最优控制（后续章节 BOE、VI/PI、MC/TD）的基础。
