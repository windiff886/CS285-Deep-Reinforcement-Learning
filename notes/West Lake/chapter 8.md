# Chapter 8 学习笔记：Value Function Methods（价值函数方法）

> 本章主线：从“表格法（tabular）”过渡到“函数逼近（function approximation）”。  
> 当状态/动作空间很大甚至连续时，无法为每个 $(s)$ 或 $(s,a)$ 单独存一个数，此时用参数化函数 $V_\theta(s)$、$Q_\theta(s,a)$ 来表示价值，并用 TD 类误差驱动优化。  
> 目录结构：先讲表示（representation），再讲基于函数逼近的 TD 学 $V$、再讲基于函数逼近的 TD 学 $Q$，最后给出 Deep Q-learning（DQN）。

---

## 8.1 Value representation: From table to function（价值表示：从表格到函数）

### 8.1.1 Tabular 的限制
在 Chapter 7 中，$V(s)$ 或 $Q(s,a)$ 以表格存储：
- 状态数 $|\mathcal{S}|$ 大：内存与采样需求爆炸
- 连续状态/动作：根本无法枚举
- 泛化能力弱：一个状态学到的知识无法迁移到“相似状态”

### 8.1.2 函数逼近表示
用参数 $\theta$ 表示价值函数：

- 状态价值：
$$
V_\theta(s)\approx v_\pi(s)
$$

- 动作价值：
$$
Q_\theta(s,a)\approx q_\pi(s,a)
$$

参数化形式可为：
- 线性函数逼近：$V_\theta(s)=\phi(s)^\top \theta$
- 非线性（神经网络等）：$V_\theta(s)=f(s;\theta)$

### 8.1.3 泛化与偏差-方差权衡
函数逼近带来泛化，同时引入：
- 逼近误差（approximation error）
- 优化误差（optimization error）
- 自举（bootstrapping）+ 非线性 + off-policy 的不稳定性风险（后续章节与 DQN 重点）

---

## 8.2 TD learning of state values based on function approximation（基于函数逼近的 TD 学习 $V$）

> 目标：给定策略 $\pi$，学习 $V_\theta(s)\approx v_\pi(s)$。  
> 数据来自轨迹 $(S_t,R_{t+1},S_{t+1})$，TD 误差仍是：
> $$
> \delta_t=R_{t+1}+\gamma V_\theta(S_{t+1})-V_\theta(S_t).
> $$

---

### 8.2.1 Objective function（目标函数）

常见目标是“让 Bellman 残差变小”，但不同定义对应不同性质。

#### (1) 均方 TD 误差 / 均方 Bellman 残差类目标（抽象写法）
用单步 TD target：
$$
y_t = R_{t+1}+\gamma V_\theta(S_{t+1}).
$$

一个直观的平方损失：
$$
\ell_t(\theta)=\frac{1}{2}\bigl(y_t - V_\theta(S_t)\bigr)^2
=\frac{1}{2}\delta_t^2.
$$

注意：由于 $y_t$ 本身也含 $\theta$（bootstrap），严格优化时会涉及“全梯度”与“半梯度”的区别（见下一节）。

#### (2) 预测视角（supervised-like）
把 TD 学习看成：用样本目标 $y_t$ 回归 $V_\theta(S_t)$。

---

### 8.2.2 Optimization algorithms（优化算法）

#### (1) 半梯度 TD（semi-gradient TD，最常用）
把目标 $y_t$ 视为常数（不对其内部的 $\theta$ 求导），得到更新：
$$
\theta \leftarrow \theta + \alpha\,\delta_t \,\nabla_\theta V_\theta(S_t).
$$

> 这是函数逼近版 TD 的标准形式：仍然是“误差 × 特征/梯度”的结构。

#### (2) 线性函数逼近的特例
若 $V_\theta(s)=\phi(s)^\top\theta$，则
$$
\nabla_\theta V_\theta(S_t)=\phi(S_t),
$$
更新变为
$$
\theta \leftarrow \theta + \alpha\,\delta_t\,\phi(S_t).
$$

#### (3) 经验回放 / 小批量（实现层面）
当使用数据集或 replay buffer 时，可用 mini-batch：
$$
\theta \leftarrow \theta + \alpha \frac{1}{m}\sum_{i=1}^m \delta_i \nabla_\theta V_\theta(S_i).
$$

---

### 8.2.3 Selection of function approximators（函数逼近器选择）

常见选择与对比：

#### (1) 线性逼近（Linear）
- 形式简单、计算稳定
- 易于理论分析
- 表达能力有限，依赖特征设计 $\phi(s)$

#### (2) 核方法/基函数（如 RBF）
- 通过局部基函数增强表达
- 仍可能面临规模问题

#### (3) 神经网络（Nonlinear / Deep）
- 表达力强、自动特征提取
- 训练与稳定性更难，需要技巧（见 DQN）

---

### 8.2.4 Illustrative examples（例子要点）

你应从例子中掌握：
1. 函数逼近能把“少量访问的状态”价值泛化到相邻/相似状态
2. 特征设计（或网络结构）决定泛化形态：平滑、局部、分段等
3. 学习率过大可能导致发散（尤其在 bootstrapping 下）

---

### 8.2.5 Theoretical analysis（理论分析要点）

> 这一节通常强调：函数逼近 + bootstrapping 的 TD 更新不再是简单的“样本均值”，其收敛需要额外条件。

#### (1) 线性函数逼近 + on-policy 的经典稳定性
在合适条件下（遍历性、步长满足 SA 条件等），线性半梯度 TD(0) 可收敛到“投影 Bellman 方程”的解：
$$
V_\theta \approx \Pi T_\pi V_\theta,
$$
其中 $\Pi$ 表示在特征子空间上的投影。

#### (2) 风险提示：deadly triad
当三者同时出现时更容易不稳定/发散：
1. function approximation（函数逼近）
2. bootstrapping（自举）
3. off-policy（离策略）
这也是后续在 $Q$ 学习与 DQN 中必须引入稳定化技巧的重要原因。

---

## 8.3 TD learning of action values based on function approximation（基于函数逼近的 TD 学习 $Q$）

### 8.3.1 Sarsa with function approximation（函数逼近版 Sarsa）

目标：$Q_\theta(s,a)\approx q_\pi(s,a)$（on-policy）。

TD 误差：
$$
\delta_t
=
R_{t+1}+\gamma Q_\theta(S_{t+1},A_{t+1})-Q_\theta(S_t,A_t).
$$

半梯度更新：
$$
\theta \leftarrow \theta + \alpha\,\delta_t\,\nabla_\theta Q_\theta(S_t,A_t).
$$

> 仍是 on-policy，通常比函数逼近版 Q-learning 更稳定。

---

### 8.3.2 Q-learning with function approximation（函数逼近版 Q-learning）

目标：逼近最优动作价值 $q_*$。

TD 目标：
$$
y_t=R_{t+1}+\gamma \max_{a'} Q_\theta(S_{t+1},a').
$$

误差：
$$
\delta_t=y_t - Q_\theta(S_t,A_t).
$$

半梯度更新：
$$
\theta \leftarrow \theta + \alpha\,\delta_t\,\nabla_\theta Q_\theta(S_t,A_t).
$$

> 关键风险：这是 **off-policy + bootstrapping + function approximation** 的组合，若直接用同一网络构造 $y_t$ 与预测值，训练可能不稳定（DQN 专门解决这一点）。

---

## 8.4 Deep Q-learning（深度 Q 学习，DQN）

> DQN 的核心不是“把 Q-learning 换成神经网络”这么简单，而是加入两项关键稳定化机制：
> 1) **Experience Replay（经验回放）**  
> 2) **Target Network（目标网络）**

---

### 8.4.1 Algorithm description（算法描述）

#### (1) 目标网络与在线网络
- 在线网络参数：$\theta$
- 目标网络参数：$\theta^{-}$（周期性从 $\theta$ 复制）

用目标网络构造 TD target：
$$
y_t = R_{t+1}+\gamma \max_{a'} Q_{\theta^-}(S_{t+1},a').
$$

损失函数（均方 TD 误差）：
$$
L(\theta)=\mathbb{E}\left[\frac{1}{2}\bigl(y_t-Q_\theta(S_t,A_t)\bigr)^2\right].
$$

对 mini-batch 做梯度下降：
$$
\theta \leftarrow \theta - \alpha \nabla_\theta L(\theta).
$$

#### (2) 经验回放（replay buffer）
将每一步转移 $(S_t,A_t,R_{t+1},S_{t+1})$ 存入 buffer；
训练时随机采样 mini-batch，优点：
- 打破样本相关性（降低序列相关导致的不稳定）
- 提高样本利用率

#### (3) 行为策略：$\epsilon$-greedy
采样数据仍需探索：
$$
A_t \sim \epsilon\text{-greedy}(Q_\theta(S_t,\cdot)).
$$

#### (4) 伪代码（高层）
- 初始化 $Q_\theta$，复制得到 $Q_{\theta^-}$
- 初始化 replay buffer $\mathcal{D}$
- for each step:
  1. 用 $\epsilon$-greedy 选 $A_t$，执行得到 $(R_{t+1},S_{t+1})$
  2. 存入 $\mathcal{D}$
  3. 从 $\mathcal{D}$ 采样 mini-batch
  4. 对每个样本计算 $y=R+\gamma\max_{a'}Q_{\theta^-}(S',a')$
  5. 最小化 $\frac{1}{2}(y-Q_\theta(S,A))^2$ 更新 $\theta$
  6. 每隔 $C$ 步：$\theta^-\leftarrow \theta$

---

### 8.4.2 Illustrative examples（例子要点）

你应从例子中掌握：
1. 相比“直接用神经网络做 Q-learning”，DQN 训练更稳定、更可复现
2. 经验回放提高数据效率，尤其在昂贵交互环境中意义大
3. 目标网络降低“目标随参数同步移动”的震荡，缓解发散

---

## 8.5 Summary（本章小结）

- 价值表示从表格到函数：$V_\theta(s)$、$Q_\theta(s,a)$
- 函数逼近版 TD(0)：核心更新
  $$
  \theta \leftarrow \theta + \alpha\,\delta_t\,\nabla_\theta V_\theta(S_t),
  \quad
  \delta_t=R_{t+1}+\gamma V_\theta(S_{t+1})-V_\theta(S_t)
  $$
- 函数逼近版 Sarsa（on-policy）与 Q-learning（off-policy）
- 理论上需注意 function approximation + bootstrapping + off-policy 的不稳定性（deadly triad）
- DQN 用 replay buffer + target network 稳定深度 Q 学习：
  $$
  y=R+\gamma\max_{a'}Q_{\theta^-}(S',a'),\quad
  \min_\theta \frac{1}{2}(y-Q_\theta(S,A))^2
  $$

---

## 8.6 Q&A（常见问答）

**Q1：为什么 tabular 方法不能直接用于大规模问题？**  
A：状态/动作数过大或连续，无法存表也无法保证足够访问次数；函数逼近提供泛化能力。

**Q2：什么是半梯度（semi-gradient）？**  
A：在 TD 的平方误差目标中，把 bootstrap 目标 $y_t$ 视为常数，仅对 $V_\theta(S_t)$ 或 $Q_\theta(S_t,A_t)$ 求导，从而得到稳定且实现简单的更新形式。

**Q3：为什么函数逼近版 Q-learning 更容易不稳定？**  
A：它同时包含 off-policy、bootstrapping、function approximation（deadly triad），目标与预测相互耦合，易引发震荡或发散。

**Q4：DQN 为什么需要目标网络？**  
A：用延迟参数 $\theta^-$ 构造目标 $y$，减缓“追逐移动目标”的现象，提高训练稳定性。

**Q5：经验回放带来什么好处？**  
A：降低样本相关性、提高样本复用、使梯度估计更接近 i.i.d. 假设下的稳定优化过程。
