# Chapter 6 学习笔记：Stochastic Approximation（随机逼近）

> 章节主线：当我们想求解一个“期望等式 / 不动点 / 最优化问题”，但每一步只能拿到**带噪声的样本信息**时，如何用递推形式在噪声下逼近真解。  
> 本章结构与目录一致：先用**均值估计**动机引入，再讲 **Robbins–Monro**，用 **Dvoretzky 收敛定理**提供统一证明工具，最后落到 **SGD**。

---

## 6.1 Motivating example: Mean estimation（均值估计动机）

### 6.1.1 问题设定
给定独立同分布样本 $X_1,X_2,\dots$，目标估计
$$
\mu=\mathbb{E}[X].
$$

最经典估计是样本均值：
$$
\hat\mu_n=\frac{1}{n}\sum_{i=1}^n X_i.
$$

### 6.1.2 “在线更新”形式：样本均值是随机逼近
样本均值可写成递推（**增量更新**）：
$$
\hat\mu_{n+1}=\hat\mu_n+\frac{1}{n+1}\bigl(X_{n+1}-\hat\mu_n\bigr).
$$

这已经是随机逼近的标准形态：
$$
\theta_{n+1}=\theta_n+\alpha_{n+1}\bigl(\text{sample}_{n+1}-\theta_n\bigr),
$$
其中
- $\theta_n$：当前估计
- $\alpha_{n+1}$：步长（step size）
- $\text{sample}_{n+1}$：带噪声的“目标信号”（这里是 $X_{n+1}$）

> 直觉：每来一个新样本，就把估计向新样本拉近一点，拉近的幅度由 $\alpha_{n+1}$ 控制。

### 6.1.3 步长的两种典型选择
- **递减步长**（如 $\alpha_{n}=1/n$）：保证一致收敛到 $\mu$（噪声会被平均掉）
- **常数步长**（如 $\alpha_n\equiv \alpha$）：得到指数滑动平均（EMA），可跟踪非平稳 $\mu_n$，但不会严格收敛到常数点

---

## 6.2 Robbins–Monro algorithm（RM 随机逼近算法）

### 6.2.1 目标：带噪声的求根（root finding）
我们希望求解未知函数 $h(\theta)$ 的根：
$$
h(\theta^*)=0,
$$
但无法直接计算 $h(\theta)$，只能观察一个随机变量 $Y(\theta,\xi)$，满足
$$
\mathbb{E}[Y(\theta,\xi)]=h(\theta),
$$
其中 $\xi$ 表示随机性来源（样本、噪声等）。

### 6.2.2 Robbins–Monro 更新
RM 的核心迭代是：
$$
\theta_{n+1}=\theta_n-\alpha_{n+1}\,Y(\theta_n,\xi_{n+1}).
$$

若 $Y(\theta_n,\xi_{n+1})$ 是 $h(\theta_n)$ 的无偏估计，则这是“带噪声的梯度下降式求根”。

---

### 6.2.1 Convergence properties（收敛性质）

> 下述为你应掌握的“收敛条件模板”：步长条件 + 方向性条件 + 噪声可控 + 迭代稳定（有界）。

#### (A) 典型步长条件（Robbins–Monro 步长）
$$
\alpha_n>0,\qquad \sum_{n=1}^{\infty}\alpha_n=\infty,\qquad \sum_{n=1}^{\infty}\alpha_n^2<\infty.
$$

常见例子：$\alpha_n=\frac{c}{n+c_0}$（$c>0$）。

#### (B) “朝向根”的方向性（单调/稳定性条件）
一维情形常用条件是：存在唯一根 $\theta^*$，并且对所有 $\theta\ne\theta^*$，
$$
(\theta-\theta^*)\,h(\theta)>0.
$$
含义：若 $\theta>\theta^*$，则 $h(\theta)>0$，更新 $\theta\leftarrow\theta-\alpha h(\theta)$ 会把 $\theta$ 拉回；反之亦然。

#### (C) 噪声条件（无偏 + 方差有界）
令噪声项
$$
M_{n+1}=Y(\theta_n,\xi_{n+1})-h(\theta_n),
$$
通常假设
$$
\mathbb{E}[M_{n+1}\mid \mathcal{F}_n]=0,\qquad \mathbb{E}[M_{n+1}^2\mid \mathcal{F}_n]\le C(1+\|\theta_n\|^2),
$$
其中 $\mathcal{F}_n$ 是到时刻 $n$ 的历史信息。

#### (D) 结论（典型）
在上述条件并配合“迭代序列有界”等技术条件下，可得到
$$
\theta_n\to \theta^* \quad \text{a.s.}
$$
（几乎必然收敛）。

> 记忆点：$\sum \alpha_n=\infty$ 保证“走得到根”；$\sum \alpha_n^2<\infty$ 保证噪声不会累积爆炸。

---

### 6.2.2 Application to mean estimation（应用：均值估计）

把均值估计改写成求根问题：
- 定义 $h(\theta)=\theta-\mu$，则根 $\theta^*=\mu$。

构造无偏观测：
$$
Y(\theta,X)=\theta-X,
\qquad \mathbb{E}[\theta-X]=\theta-\mu=h(\theta).
$$

代入 RM 更新：
$$
\theta_{n+1}=\theta_n-\alpha_{n+1}(\theta_n-X_{n+1})
=\theta_n+\alpha_{n+1}(X_{n+1}-\theta_n).
$$

- 若取 $\alpha_{n+1}=\frac{1}{n+1}$，得到 $\theta_n=\hat\mu_n$（样本均值）
- 若取常数 $\alpha$，得到指数滑动平均（EMA）

---

## 6.3 Dvoretzky’s convergence theorem（Dvoretzky 收敛定理）

> 本节通常提供一个“通用收敛工具”，用于证明形如  
> $x_{n+1}=x_n+\alpha_{n+1}(\text{drift}(x_n)+\text{noise})$  
> 的递推在合适条件下收敛。

### 6.3.1 Proof of Dvoretzky’s theorem（证明要点）

以下给出一个常见的“Dvoretzky 型”陈述与证明思路（用于学习与复现证明结构）：

**定理（Dvoretzky 型 SA 收敛模板，简化版）**  
设序列满足
$$
x_{n+1}=x_n+\alpha_{n+1}\bigl(-g(x_n)+M_{n+1}\bigr),
$$
其中
- $\alpha_n$ 满足 $\sum\alpha_n=\infty$、$\sum\alpha_n^2<\infty$
- $g(\cdot)$ 连续且满足“方向性/稳定性”：$x\,g(x)>0$（除 $x=0$ 外）
- $(M_{n+1})$ 是鞅差噪声：$\mathbb{E}[M_{n+1}\mid \mathcal{F}_n]=0$，且二阶矩可控
- 以及适当的有界性/稳定性条件（例如 $x_n$ 有界或通过投影保证有界）

则
$$
x_n\to 0\quad \text{a.s.}
$$

**证明结构（你应掌握的套路）**
1. 取 Lyapunov 函数 $V(x)=x^2$，展开：
   $$
   x_{n+1}^2
   =x_n^2+2\alpha_{n+1}x_n(-g(x_n)+M_{n+1})+\alpha_{n+1}^2(-g(x_n)+M_{n+1})^2.
   $$
2. 对 $\mathcal{F}_n$ 取条件期望，噪声交叉项消失（鞅差）：
   $$
   \mathbb{E}[x_{n+1}^2\mid \mathcal{F}_n]
   \le x_n^2-2\alpha_{n+1}x_n g(x_n)+C\alpha_{n+1}^2(1+x_n^2).
   $$
3. 用 $x_n g(x_n)>0$ 得到“负漂移”（把 $x_n$ 往 0 拉），再利用 $\sum\alpha_n^2<\infty$ 控制噪声累计。
4. 套用“几乎超鞅收敛引理/Robbins–Siegmund 类结果”，得到 $x_n^2$ 收敛且 $\sum \alpha_{n+1}x_n g(x_n)<\infty$。
5. 结合 $\sum\alpha_n=\infty$ 推出 $x_n\to 0$。

> 这段证明逻辑在后续 RM、SGD、TD 等收敛分析中反复出现：  
> **平方展开 → 条件期望 → 负漂移 + 可控噪声 → 超鞅工具 → 收敛。**

---

### 6.3.2 Application to mean estimation（应用：均值估计）

令误差 $e_n=\theta_n-\mu$，均值估计更新为
$$
\theta_{n+1}=\theta_n+\alpha_{n+1}(X_{n+1}-\theta_n).
$$

误差递推：
$$
e_{n+1}=(1-\alpha_{n+1})e_n+\alpha_{n+1}(X_{n+1}-\mu).
$$

其中噪声项 $X_{n+1}-\mu$ 满足条件期望为 0。  
在步长满足 RM 条件且方差有限时，可用 Dvoretzky 型定理推出
$$
e_n\to 0 \quad \text{a.s.},\qquad \theta_n\to\mu.
$$

---

### 6.3.3 Application to the Robbins-Monro theorem（应用：RM 定理）

对 RM：
$$
\theta_{n+1}=\theta_n-\alpha_{n+1}Y(\theta_n,\xi_{n+1})
=\theta_n-\alpha_{n+1}(h(\theta_n)+M_{n+1}).
$$

令 $x_n=\theta_n-\theta^*$，在 $h$ 满足单调/稳定性条件下，$x_n$ 的漂移项会把 $x_n$ 拉向 0。  
因此 RM 的收敛证明可“归约”为 Dvoretzky 型收敛模板：  
- 负漂移：来自 $h(\theta)$ 的方向性  
- 噪声可控：来自 $M_{n+1}$ 的无偏与二阶矩上界  
- 步长条件：$\sum\alpha_n=\infty,\sum\alpha_n^2<\infty$

---

### 6.3.4 An extension of Dvoretzky’s theorem（扩展）

常见扩展方向（你写笔记时可按书中版本对齐）：
1. **向量版**：$x_n\in\mathbb{R}^d$，用 $V(x)=\|x\|^2$ 做 Lyapunov
2. **投影 SA**：加入投影 $\Pi_{\mathcal{C}}$ 保证有界性
   $$
   x_{n+1}=\Pi_{\mathcal{C}}\bigl(x_n+\alpha_{n+1}(-g(x_n)+M_{n+1})\bigr)
   $$
3. **更一般的噪声/漂移**：允许额外的“可求和误差项” $r_{n+1}$，只需 $\sum \alpha_{n+1} r_{n+1}$ 收敛即可

---

## 6.4 Stochastic gradient descent（随机梯度下降，SGD）

### 6.4.0 从 SA 到 SGD：把“求根”换成“最优化”
令目标函数
$$
F(w)=\mathbb{E}[f(w,\xi)].
$$

最优点满足一阶条件（求根）：
$$
\nabla F(w^*)=0.
$$

若只能看到随机梯度 $g(w,\xi)$，且
$$
\mathbb{E}[g(w,\xi)]=\nabla F(w),
$$
则 SGD 是 SA 的特例：

$$
w_{t+1}=w_t-\eta_{t+1}\,g(w_t,\xi_{t+1}).
$$

---

### 6.4.1 Application to mean estimation（应用：均值估计）

把均值估计写成最小化二次损失：
$$
F(\theta)=\frac{1}{2}\mathbb{E}\bigl[(\theta-X)^2\bigr].
$$

梯度：
$$
\nabla F(\theta)=\mathbb{E}[\theta-X]=\theta-\mu.
$$

随机梯度用单样本：
$$
g(\theta,X)=\theta-X.
$$

SGD 更新：
$$
\theta_{n+1}=\theta_n-\alpha_{n+1}(\theta_n-X_{n+1})
=\theta_n+\alpha_{n+1}(X_{n+1}-\theta_n),
$$
与 6.2.2 完全一致。

---

### 6.4.2 Convergence pattern of SGD（SGD 收敛形态/现象）

你应形成的“现象级”理解：
- **常数步长**：快速下降到最优附近，然后在噪声下持续抖动（稳态误差与方差 $\propto \eta$）
- **递减步长**：抖动逐渐变小，可收敛到最优点，但早期下降可能更慢
- 常见两阶段经验：先用较大学习率快速进入“盆地”，再衰减学习率做精调

---

### 6.4.3 A deterministic formulation of SGD（SGD 的确定性表述）

把 SGD 看成“在有限数据集上做随机抽样”：

- 给定样本 $\{z_1,\dots,z_N\}$，经验风险
  $$
  \hat F(w)=\frac{1}{N}\sum_{i=1}^N f(w,z_i).
  $$
- 选随机索引 $i_t$，用单样本梯度更新
  $$
  w_{t+1}=w_t-\eta_{t+1}\nabla f(w_t,z_{i_t}).
  $$

从而把“随机性”理解为：每一步只用一个（或一小批）样本近似全梯度。

---

### 6.4.4 BGD, SGD, and mini-batch GD（批量/随机/小批量）

- **BGD（Batch GD）**：每步用全梯度
  $$
  w_{t+1}=w_t-\eta\nabla \hat F(w_t).
  $$
- **SGD**：每步用单样本梯度，方差最大但最便宜
- **Mini-batch GD**：每步用 $m$ 个样本平均梯度
  $$
  g_t=\frac{1}{m}\sum_{j=1}^m \nabla f(w_t,z_{i_{t,j}}),\qquad
  w_{t+1}=w_t-\eta g_t.
  $$

关键关系：在独立采样近似下，梯度估计方差大致随 $m$ 增大按 $1/m$ 缩小。

---

### 6.4.5 Convergence of SGD（SGD 收敛结论要点）

> 这里给出“你应会背的结论层次”，具体常数依赖于书中假设（凸/强凸/光滑/有界方差等）。

#### (A) 凸且 $L$-光滑、梯度噪声方差有界
常见结果：用合适步长（如 $\eta_t\propto 1/\sqrt{t}$）可得期望最优性差距
$$
\mathbb{E}[F(\bar w_T)-F(w^*)]=O(1/\sqrt{T}).
$$

#### (B) 强凸（$\lambda$-strongly convex）
用 $\eta_t\propto 1/t$ 常可得
$$
\mathbb{E}[F(w_T)-F(w^*)]=O(1/T).
$$

#### (C) 非凸（non-convex）
常见表述：期望梯度范数下降
$$
\frac{1}{T}\sum_{t=1}^T \mathbb{E}\bigl[\|\nabla F(w_t)\|^2\bigr]=O(1/\sqrt{T})
$$
（或相近形式），表示趋向一阶驻点。

---

## 6.5 Summary（本章小结）

- 均值估计的增量公式是最直观的随机逼近例子
- Robbins–Monro：带噪声求根的经典算法，核心是递推 + 合适步长
- Dvoretzky 收敛定理提供统一分析工具：平方展开、负漂移、可控噪声、超鞅收敛
- SGD 是 SA 在最优化中的直接实例：用随机梯度逼近真梯度
- 步长决定“收敛 vs 跟踪”“速度 vs 稳态方差”的基本权衡

---

## 6.6 Q&A（常见问答）

**Q1：为什么需要 $\sum\alpha_n^2<\infty$？**  
A：为了让噪声项的累计影响可控。直观地，噪声的方差随 $\alpha_n^2$ 缩放，若 $\sum\alpha_n^2$ 发散，噪声可能长期主导更新。

**Q2：为什么又必须 $\sum\alpha_n=\infty$？**  
A：否则步长衰减太快，算法“走不动”，可能在远离根的位置冻结。

**Q3：常数步长为什么不收敛到点？**  
A：因为噪声不会被完全平均掉，会在平衡点附近形成一个稳态分布；但优点是能跟踪慢变化目标。

**Q4：RM 与 SGD 有什么本质联系？**  
A：RM 是“求 $h(\theta)=0$ 的随机迭代”；SGD 是“求 $\nabla F(w)=0$ 的随机迭代”。两者统一在 SA 框架下。

**Q5：Dvoretzky 定理证明为什么总喜欢用平方 $x^2$？**  
A：平方是自然的 Lyapunov 函数，展开后能清楚分离出“负漂移项”和“噪声二阶项”，便于用超鞅工具收敛。

---
