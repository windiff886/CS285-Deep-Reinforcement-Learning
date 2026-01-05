# Chapter 9 学习笔记：Policy Gradient Methods（策略梯度方法）

> 本章主线：从“学习价值函数再取贪心”转向“直接对策略做参数化并优化”。  
> 用参数化策略 $\pi_\theta(a\mid s)$ 表示可学习的决策规则，选定一个性能度量 $J(\theta)$（discounted 或 undiscounted），推导其梯度 $\nabla_\theta J(\theta)$，并给出最经典的 Monte Carlo 策略梯度算法 **REINFORCE**。

---

## 9.1 Policy representation: From table to function（策略表示：从表格到函数）

### 9.1.1 Tabular policy 的限制
当状态/动作空间很大或连续时，无法为每个状态存一行动作概率（表格策略）。

### 9.1.2 参数化策略
用参数 $\theta$ 表示策略：
- 随机策略（最常见）：
$$
\pi_\theta(a\mid s)\in[0,1],\qquad \sum_a \pi_\theta(a\mid s)=1.
$$

- 确定性策略（连续控制常见，但本章通常先从随机策略推导）：
$$
a=\mu_\theta(s).
$$

### 9.1.3 常见形式
- Softmax 策略（离散动作）：
$$
\pi_\theta(a\mid s)=\frac{\exp(h_\theta(s,a))}{\sum_{a'}\exp(h_\theta(s,a'))}.
$$
- 高斯策略（连续动作）：
$$
a\sim \mathcal{N}\bigl(\mu_\theta(s),\Sigma_\theta(s)\bigr).
$$

> 关键点：策略梯度通常要求 $\pi_\theta(a\mid s)$ 对 $\theta$ 可微（至少几乎处处可微）。

---

## 9.2 Metrics for defining optimal policies（定义“最优策略”的性能度量）

> 本节核心：先选定“我们到底要优化什么”，即 $J(\theta)$。不同定义会影响推导形式，但最终都导向“策略梯度定理”类结果。

### 9.2.1 Discounted case（折扣情形的度量，常见）
从初始分布 $S_0\sim \rho_0$ 出发，优化期望折扣回报：
$$
J_\gamma(\theta)=\mathbb{E}_{\pi_\theta}\left[\sum_{t=0}^{\infty}\gamma^t R_{t+1}\right].
$$

也可写成对初始状态的价值期望：
$$
J_\gamma(\theta)=\mathbb{E}_{S_0\sim \rho_0}\bigl[v_{\pi_\theta}(S_0)\bigr].
$$

### 9.2.2 Undiscounted / average-reward case（无折扣/平均回报度量）
在 continuing 任务中常考虑平均回报：
$$
J_{\text{avg}}(\theta)=\lim_{T\to\infty}\frac{1}{T}\mathbb{E}_{\pi_\theta}\left[\sum_{t=0}^{T-1}R_{t+1}\right].
$$

> 直觉：折扣度量强调“从现在开始的折扣累计”；平均回报度量强调“长期稳态每步平均收益”。

### 9.2.3 为什么要用随机策略
随机策略提供可微概率结构，便于优化；并能自然表达探索。

---

## 9.3 Gradients of the metrics（性能度量的梯度）

> 本节核心：给出 $\nabla_\theta J(\theta)$ 的可估计形式。  
> 关键技巧：**log-derivative trick / likelihood ratio trick**：
> $$
> \nabla_\theta \pi_\theta(a\mid s)
> =
> \pi_\theta(a\mid s)\nabla_\theta \log \pi_\theta(a\mid s).
> $$

---

### 9.3.1 Derivation of the gradients in the discounted case（折扣情形的梯度推导）

#### (1) 折扣访问分布（discounted state visitation）
常用定义（概念层面）：
$$
d_\theta^\gamma(s)=(1-\gamma)\sum_{t=0}^{\infty}\gamma^t\Pr_{\pi_\theta}(S_t=s).
$$

它表示“按折扣权重计的状态访问概率”。

#### (2) 策略梯度定理（discounted version，核心结论）
在常见假设下，可写成：
$$
\nabla_\theta J_\gamma(\theta)
=
\frac{1}{1-\gamma}\;
\mathbb{E}_{S\sim d_\theta^\gamma,\;A\sim\pi_\theta(\cdot\mid S)}
\Bigl[
\nabla_\theta \log \pi_\theta(A\mid S)\; q_{\pi_\theta}(S,A)
\Bigr].
$$

等价地（不显式写 $d^\gamma$ 的版本）：
$$
\nabla_\theta J_\gamma(\theta)
=
\mathbb{E}_{\pi_\theta}
\Bigl[
\sum_{t=0}^{\infty}\gamma^t
\nabla_\theta \log \pi_\theta(A_t\mid S_t)\; G_t
\Bigr],
$$
其中 $G_t$ 是从 $t$ 时刻开始的折扣回报。

> 记忆点：梯度是“得分函数 $\nabla\log\pi$”乘以“好坏信号（回报/价值）”的期望。

#### (3) Baseline 不改变期望（方差降低技巧）
对任意仅依赖状态的 baseline $b(s)$：
$$
\mathbb{E}\bigl[\nabla_\theta \log\pi_\theta(A\mid S)\,b(S)\bigr]=0,
$$
因此可替换 $q$ 为优势函数形式：
$$
\nabla_\theta J_\gamma(\theta)
\propto
\mathbb{E}\bigl[\nabla_\theta\log\pi_\theta(A\mid S)\,(q_{\pi_\theta}(S,A)-b(S))\bigr].
$$

常取 $b(S)=v_{\pi_\theta}(S)$，得到优势：
$$
A_{\pi_\theta}(S,A)=q_{\pi_\theta}(S,A)-v_{\pi_\theta}(S).
$$

---

### 9.3.2 Derivation of the gradients in the undiscounted case（无折扣/平均回报情形）

> 核心变化：从“折扣访问分布”换成“稳态分布”，从“折扣回报”换成“差分回报（differential return）/ 相对价值”。

#### (1) 稳态分布
若策略诱导的 Markov 链在常见条件下存在稳态分布 $d_\theta(s)$（stationary distribution），则可定义平均回报 $J_{\text{avg}}(\theta)$。

#### (2) 平均回报版策略梯度（高层形式）
常见形式为：
$$
\nabla_\theta J_{\text{avg}}(\theta)
=
\mathbb{E}_{S\sim d_\theta,\;A\sim\pi_\theta(\cdot\mid S)}
\Bigl[
\nabla_\theta\log\pi_\theta(A\mid S)\; q_{\pi_\theta}^{\text{diff}}(S,A)
\Bigr],
$$
其中 $q^{\text{diff}}$ 是“差分动作价值”（相对平均回报的价值），用于消除无折扣累计可能发散的问题。

#### (3) Baseline 同样成立
类似地可用 baseline 降方差，常用与差分价值相关的 baseline。

> 记忆点：无折扣情形强调稳态（stationarity）与差分价值（relative/differential value）。

---

## 9.4 Monte Carlo policy gradient (REINFORCE)（MC 策略梯度：REINFORCE）

> 本节给出最经典的、直接可实现的策略梯度算法：  
> 用 Monte Carlo 回报作为 $q_\pi$ 的无偏样本来估计梯度。

### 9.4.1 基本 REINFORCE（无 baseline）
对一条 episode：
$$
(S_0,A_0,R_1,\dots,S_{T})
$$
计算每个 $t$ 的回报：
$$
G_t=\sum_{k=0}^{T-t-1}\gamma^k R_{t+k+1}.
$$

梯度估计：
$$
\widehat{\nabla_\theta J}=
\sum_{t=0}^{T-1}\gamma^t
\nabla_\theta \log\pi_\theta(A_t\mid S_t)\; G_t.
$$

参数更新（梯度上升）：
$$
\theta \leftarrow \theta + \alpha \,\widehat{\nabla_\theta J}.
$$

### 9.4.2 REINFORCE with baseline（带 baseline 的 REINFORCE）
用 baseline $b(S_t)$：
$$
\theta \leftarrow \theta + \alpha
\sum_{t=0}^{T-1}\gamma^t
\nabla_\theta\log\pi_\theta(A_t\mid S_t)\;(G_t-b(S_t)).
$$

常见选择：
- 常数 baseline（如回报均值）
- 状态依赖 baseline：$b(S_t)=V_w(S_t)$（引出 actor-critic 的思想：critic 学 $V$，actor 用优势更新）

### 9.4.3 伪代码（按目录风格）
- 初始化策略参数 $\theta$
- repeat（对每个 episode）：
  1. 用 $\pi_\theta$ 生成一条 episode
  2. 对 $t=T-1,\dots,0$ 计算回报 $G_t$
  3. 令
     $$
     \theta \leftarrow \theta + \alpha \sum_{t=0}^{T-1}\gamma^t
     \nabla_\theta\log\pi_\theta(A_t\mid S_t)\,(G_t-b(S_t))
     $$
- until 收敛或达到预算

### 9.4.4 特点
- 优点：梯度估计（用 $G_t$）在 MC 意义下无偏；实现简单
- 缺点：方差大；需要 episode 结束；学习效率较低
- 动机：引出后续更高效的 actor-critic（用 TD 估计优势，降低方差并可在线）

---

## 9.5 Summary（本章小结）

- 策略从表格到函数：$\pi_\theta(a\mid s)$
- 需要定义性能度量 $J(\theta)$（折扣或平均回报）
- 核心技巧：$\nabla_\theta \log\pi_\theta(a\mid s)$（likelihood ratio）
- 策略梯度形式：
  $$
  \nabla_\theta J(\theta)=
  \mathbb{E}\bigl[\nabla_\theta\log\pi_\theta(A\mid S)\times(\text{价值/优势})\bigr]
  $$
- REINFORCE：用 MC 回报 $G_t$ 估计梯度；baseline 可显著降方差

---

## 9.6 Q&A（常见问答）

**Q1：策略梯度为什么要用随机策略？**  
A：因为随机策略提供可微概率结构，能用 $\nabla_\theta\log\pi_\theta$ 构造无偏梯度估计；确定性策略需要不同推导（通常单独讨论）。

**Q2：baseline 为什么不改变期望梯度？**  
A：因为对固定状态 $S$，有
$$
\sum_a \pi_\theta(a\mid S)\nabla_\theta\log\pi_\theta(a\mid S)=\nabla_\theta\sum_a \pi_\theta(a\mid S)=0,
$$
因此乘以任意 $b(S)$ 的期望为 0。

**Q3：REINFORCE 的主要问题是什么？**  
A：方差高且必须等 episode 完成；因此样本效率较低。

**Q4：discounted 与 average-reward 的梯度推导差异在哪里？**  
A：discounted 使用折扣访问分布 $d_\theta^\gamma$；average-reward 使用稳态分布 $d_\theta$ 与差分价值来避免无界累计。

**Q5：策略梯度与价值迭代/ Q-learning 的根本差别？**  
A：价值方法通过学习 $V/Q$ 并贪心选动作；策略梯度直接在参数空间优化策略，适合连续动作与随机策略，并能自然处理策略约束。
