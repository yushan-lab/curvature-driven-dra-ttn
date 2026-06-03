# Title：Curvature-Driven Dynamic Rank Adaptation for Tensor-Train Solvers of High-Dimensional Nonlinear HJB Equations
---
# Problem A + Problem B + 全部 baseline + 全流程 + 预期结果与目标的实验设计
---
# 0 论文总目标与实验总目标

&gt; **面向高维 fully nonlinear（二阶）HJB 的低秩数值求解框架**：
&gt; 用 TTN 表示高维值函数；用解析/结构化二阶导（TTN-SHoP）稳定计算 PDE residual；用几何/曲率传感器驱动的动态秩自适应（DRA）把容量分配到“更难的方向/区域”，并通过 soft-landing（函数保持嵌入 + optimizer state migration + warmup）确保增秩时训练稳定。
&gt; 在**准确性–参数量/时间–稳定性**三维权衡上，优于强 MLP（含频谱先验增强的 GFM-lite）与静态 TTN（rank sweep），并通过消融证明机制必要性。

---

## 实验总目标（要通过实验“证明”的三句话）

1. **Accuracy–Cost（怎么说 sota 的限定范围）**：在有真解 benchmark 上（Problem A），DRA-TTN 在 *solution error* vs *#params / time* 的 Pareto 前沿上（或贴近静态 TTN 的 oracle envelope）。
2. **Stability（工程贡献变成算法贡献）**：DRA 增秩训练不 spike、不崩；no-softlanding 会明显 spike/退化。
3. **Paradigm contrast（谱先验 vs 结构自适应）**：GFM-lite 能显著强于普通 MLP，但仍在参数效率/稳定性上落后于 DRA-TTN，从而凸显结构自适应路线的优势。

---

# 1 两个问题：Problem A（有真解）+ Problem B（FF5 + MC 外部验证）

## 1.1 Problem A：Manufactured fully nonlinear HJB（主文 d=10；附录可选 d=20）

### A.1 实验题目

**Experiment A — Manufactured fully nonlinear HJB benchmark with known solution**

### A.2 目的

* 给出**严格真解误差**（$L^2/L^\infty$）；
* 让动态秩必然有用：真解在不同维度簇上复杂度不均匀、局部高曲率、存在跨簇耦合；
* 让我们能画出最关键的图：**error vs params/time（Pareto）**，并可做 $d=10\to 20$ 的 scaling。

### A.3 PDE 形式（对齐现有 risk-sensitive HJB residual 结构）

我们用现有代码最容易直接支持的 risk-sensitive HJB 算子的形式，常系数版本：

$$
\mathcal{H}[u](t,x) := u_t + \mu(x)\cdot\nabla u + \tfrac{1}{2}\operatorname{tr}(D\nabla^2 u) - r\,u - \ell(t,x) - \frac{1}{2\gamma}\nabla u^\top D \nabla u = 0,\quad u(T,x)=g(x).
$$

我们选择简单稳定的系数：

* 维度：$d=10$（主文），可选 $d=20$（附录 scaling）
* 时间：$t\in[0,T]$，取 $T=1$
* 折现：$r=0$
* 风险参数：$\gamma=2$
* 漂移：线性均值回归 + 轻度耦合
  $$
  \mu(x)=Ax,\quad A=-\kappa I + C,
  $$

  取 $\kappa=0.3$，耦合矩阵 $C$ 只有两处非零（需要制造跨簇难点）：* $C_{4,5}=0.08,\; C_{5,4}=-0.05$
  * $C_{7,8}=0.06,\; C_{8,7}=-0.04$
* 扩散协方差：常数 SPD（暂时先用最稳的对角，不加大工作量）
  $$
  D=\sigma^2 I,\quad \sigma=0.35.
  $$
* 采样/评估区域：$\Omega=(-L,L]^{10}$，取 $L=3$
  （这是 *computational region*，不施加空间边界条件）

### A.4 真解 $u^*(t,x)$

我们用簇结构 + log-sum-exp 来制造局部曲率与不均匀交互，确保动态秩有发挥空间。

**维度分簇：**

* 簇 A：$\{x_1,x_2,x_3,x_4\}$
* 簇 B：$\{x_5,x_6,x_7\}$
* 簇 C：$\{x_8,x_9,x_{10}\}$

定义时间反向变量 $\tau=T-t$。令

$$
u^*(t,x)=g(x)+\tau\psi(x).
$$

* 终端：$\tau=0\Rightarrow u^*(T,x)=g(x)$ 自动满足。
* 取一个简单但稳定的终端：
  $$
  g(x)=\frac12|x|^2.
  $$

**核心结构：**

$$
\psi(x)= a_A s_A(x_{1:4}) + a_B s_B(x_{5:7}) + a_C s_C(x_{8:10}) + a_{AB}s_{AB}(x_4,x_5).
$$

其中每个 $s(\cdot)$ 是 log-sum-exp：

$$
s(\xi)=\log\Big(\sum_{k=1}^{K}\exp\big(\beta(w_k^\top \xi + b_k)\big)\Big).
$$

把参数固定为：

* $\beta = 3.0$（曲率足够明显但不至于太尖，在 3.0∼5.0 范围内）
* $K_A=4,\;K_B=3,\;K_C=3,\;K_{AB}=2$
* 系数：$a_A=0.8,\;a_B=0.6,\;a_C=0.5,\;a_{AB}=0.25$

并且固定权重向量（必须保证完全可复现）：

* 对簇 A（4维 $\xi_A=(x_1,x_2,x_3,x_4)$）：
  $$
  w_{A,1}=(1,0,0,1),\; w_{A,2}=(0,1,0,-1),\; w_{A,3}=(0,0,1,1),\; w_{A,4}=(1,-1,0,0),
  $$

  偏置 $b_{A}=(0.2,-0.1,0.0,0.15)$。
* 对簇 B（3维 $\xi_B=(x_5,x_6,x_7)$）：
  $$
  w_{B,1}=(1,0,1),\; w_{B,2}=(0,1,-1),\; w_{B,3}=(1,-1,0),
  $$

  $b_B=(0.1,0.0,-0.05)$。
* 对簇 C（3维 $\xi_C=(x_8,x_9,x_{10})$）：
  $$
  w_{C,1}=(1,1,0),\; w_{C,2}=(0,1,1),\; w_{C,3}=(1,0,-1),
  $$

  $b_C=(0.0,0.08,-0.12)$。
* 跨簇桥接项（2维 $\xi_{AB}=(x_4,x_5)$）：
  $$
  w_{AB,1}=(1,1),\; w_{AB,2}=(1,-1),
  $$

  $b_{AB}=(0.0,0.1)$。

&gt; 这个构造的效果：
&gt; 簇内 Hessian 强（A 比 B/C 更强），就会导致某些 bond 更需要 rank；
&gt; 只有少数跨簇耦合（$x_4$–$x_5$），让最优 rank 分配出现明显结构，DRA 应该会优先把容量长在连接 A 与 B 的 bond 上。

### A.5 反推 running cost $\ell(t,x)$（这是制造真解的关键推导要在论文里写出）

在之后论文里应该写的推导：

**定义 $\ell(t,x)$ 使得 $u^*$ 精确满足 HJB：**

$$
\ell(t,x)
=
u_t^* + \mu(x)\cdot\nabla u^* + \tfrac12\mathrm{tr}(D\nabla^2 u^*) - r\,u^*
-\frac{1}{2\gamma}\nabla u^{*\top}D\nabla u^*.
$$

于是 $\mathcal{H}[u^*]\equiv 0$ 成立。

同时要给出 $u^*$ 的导数计算方式（暂时打算写进附录）：

* $u_t^*=-\psi(x)$
* $\nabla u^*=\nabla g + \tau \nabla\psi$，$\nabla g=x$
* $\nabla^2 u^*=I + \tau\nabla^2\psi$
* log-sum-exp 的梯度/Hessian 用 softmax 权重 $p_k$ 写成闭式（标准公式）

### A.6 评价指标

* **Solution error（硬指标）**：
  * $L^2$ 误差（在 $(0,T]\times\Omega$ 采样估计）
  * 采样近似 $L^\infty$ 误差
* **Residual 统计**（辅助）：mean / p95 / p99
* **成本**：#params、wall-clock、time-to-target（到达固定的 $L^2$ 阈值）

---

## 1.2 Problem B：FF5 calibrated HJB + Monte Carlo 外部验证

### B.1 实验题目

**Experiment B — FF5 data-calibrated coefficient-field HJB benchmark with Monte Carlo validation**

### B.2 目的

* 展示方法在**真实、各向异性、异方差系数场**下仍稳定、仍有效；
* 不靠只看 residual，而用**Monte Carlo 外部验证**给出独立数值证据；
* 保留当前的几何诊断（Hessian energy / spectrum / rank allocation）作为解释而不是主卖点。

### B.3 模型（thesis现有的模型，写为数值形式）

* 漂移（OU 仿射）：
  $$
  \mu(x)=\mu_0 + Mx
  $$

** 扩散协方差（异方差缩放）：

$$
D(x) = (1+\eta\|x\|^2)\Sigma
$$

其中 $\Sigma$ 为残差协方差（可以做 shrink），$\eta>0$。

* running cost：
  $$
  \ell(x)=\tfrac12 c(|x|^2+\varepsilon)^{p/2}
  $$
* terminal：
  $$
  g(x)=\alpha|x|^2
  $$
* 参数：保持 thesis 口径（$T=252$ 天、$r=0$、$\gamma=2$ 等）
* 采样区域（写成 computational region）：
  $$
  \Omega=\{x\in\mathbb{R}^5:|x_i|\le k\sigma_i\},\quad k=6,\ \sigma_i^2=\Sigma_{ii}.
  $$

### B.4 Monte Carlo 外部验证

FF5 设置里 $r=0$，risk-sensitive HJB 存在标准对数变换（Cole–Hopf）：

$$
v(t,x)=\exp\Big(-\frac{u(t,x)}{\gamma}\Big).
$$

可以得到线性 PDE（用这一点做验证）：

$$
v_t + \mu\cdot\nabla v + \tfrac12\mathrm{tr}(D\nabla^2 v) + \frac{\ell(x)}{\gamma}v=0,\quad v(T,x)=\exp\Big(-\frac{g(x)}{\gamma}\Big).
$$

因此 Feynman–Kac：

$$
v(t,x)=\mathbb{E}\Big[\exp\Big(-\int_t^T\frac{\ell(X_s)}{\gamma}\,ds\Big)\exp\Big(-\frac{g(X_T)}{\gamma}\Big)\Big|X_t=x\Big].
$$

最终

$$
u(t,x)=-\gamma\log v(t,x).
$$

**Monte Carlo 估计**：对每个测试点 $(t_0,x_0)$：

1. 用 Euler–Maruyama 模拟 $N$ 条路径 $(X_{k+1}=X_k+\mu(X_k)\Delta t + B(X_k)\sqrt{\Delta t}\,\xi_k)$，其中 $B(x)B(x)^\top=D(x)$。
2. 计算权重
   $$
   W=\exp\Big(-\sum_{k}\frac{\ell(X_k)}{\gamma}\Delta t-\frac{g(X_T)}{\gamma}\Big),\quad \hat v=\frac{1}{N}\sum_i W_i,\quad \hat u_{\rm MC}=-\gamma\log\hat v.
   $$
3. 与网络 $u_\theta(t_0,x_0)$ 比较：$|u_\theta-\hat u_{\rm MC}|$，并给出 MC 标准误差（至少附录给出）。

**工作量控制**：只取 20–50 个测试点（中心点、边缘点、随机点），不需要全域 MC。

---

# 2 全部 baseline：统一矩阵（Problem A 与 B 都跑同一套）

## 2.1 Baseline 矩阵（最终定稿）

强、完整、同轴的对比，且实现成本可控：

### 类别 1：Dense INR/PINN（同范式）

1. **SIREN（Base）**：小网络（现有）
2. **SIREN-Large（Strong）**：更深更宽（添加）

### 类别 2：谱先验增强强基线（作为 paradigm contrast）

3. **GFM-lite（Spectral modulation baseline）**（加入合适的对比点）
   如果GFM-lite-C做不太好的话，就选最省事的一种实现（以下根据实现落地的从易到难程度排序）：
   * **GFM-lite-A：Fourier features + MLP**（最简单最稳的）
   * **GFM-lite-B：SIREN + Fourier features**（也很强）
   * **GFM-lite-C：权重 Fourier reparameterization（W=SΦ）**（更接近论文，但实现更复杂）

&gt; 在文中可以写成：
&gt; “We include a spectral-prior enhanced MLP baseline (GFM-lite), representing the spectral modulation paradigm, contrasted with our structural adaptivity (dynamic TT ranks).”

### 类别 3：低秩表示

4. **Static TTN rank sweep**：r=8 / 16 / 32 / 64（至少 4 点）
5. **DRA-TTN（主方法）**

### 类别 4：代表性的结构自适应启发式，消融（比较其他自适应）

6. **schedule-growth**：固定频率增秩（不看曲率）
7. **random-bond growth**：增秩 bond 随机/非最优选择
8. **no-softlanding**：增秩但不做函数保持/优化器状态迁移/暖启动
9. **不同 growth sensor**：（曲率/梯度/混合or随机）→效果对比

### 类别 5：采样自适应

10. **SIREN-Large + RAR**
   （可再加一条 最优static TTN(r=32)+RAR）

### 类别 6：敏感性分析

11. **DRA-TTN sensitivity analysis**
    * 不同 growth interval，α_hi (曲率 percentile，决定增秩频率)→保守/当前/激进
    * 不同 max rank
    * 不同 initial rank
    * 不同 迟滞

### 2.2 统一公平训练协议（在论文里面写好）

* 同一 collocation 策略、同一 batch、同一优化器（Adam）、同一训练步数（coarse/fine），同一终端加压规则；
* TTN 系列的 rank 变化只改变结构，不改变训练预算；
* 每个模型都报 #params 与 wall-clock；
* seeds：best NN / best static TTN / DRA 做 3 seeds，其余 1 seed（控制工作量要不然太多）。

---

# 3 全部实验条目

## Experiment 1：Problem A — Accuracy–Cost Pareto（核心主实验）

**目的**：用真解误差证明，并展示 DRA 的参数效率。

**运行**：Problem A (d=10)，跑 baseline 矩阵中 1–11（+10 可选）。

**输出图**：

* **Fig A1**：$L^2$ error vs \#params（Pareto）
* **Fig A2**：$L^2$ error vs wall-clock（或 time-to-target）
* **Table A**：best NN / best static TTN / DRA 的 mean±std + \#params + time-to-target

**预期结果（在论文里写的结论）**：

* GFM-lite 明显强于普通 SIREN（证明谱先验能缓解 spectral bias）；
* static TTN 随 rank 上升形成 oracle envelope；
* **DRA 点贴近 envelope**：无需手调 rank 也能达到接近最优固定 rank 的效率；
* 在同等误差下，DRA 参数显著更少（尤其相对强 MLP/GFM-lite）。

---

## Experiment 2：Problem A — Stability & Mechanism（soft-landing 必须成立）

**目的**：把工程稳定技巧变成可审的算法贡献。

**运行**：Problem A (d=10)，重点跑：DRA、no-softlanding、schedule-growth、random-bond（可再加 best static TTN 作参考）。

**输出图**：

* **Fig A3（稳定性）**：训练曲线（residual/p99 或 loss）随 step + 标记增秩时刻
* **Fig A4（rank trace/heatmap）**：rank 随时间/随 step 的轨迹
* **Fig A5（消融对比）**：最终 $L^2$、time-to-target、p99 residual 对比柱状图/箱线图

**预期现象**：

* **no-softlanding**：增秩瞬间 spike、震荡明显，甚至训练失败；
* **schedule/random-bond**：能跑但更慢、最终误差更差、Pareto 落后；
* **DRA**：增秩平滑、收敛稳定，曲线更“干净”。

---

## Experiment 3（待定）：Problem A — Dimension scaling（d=10 → d=20）

**目的**：表示d为10不是特例维度，并展示低秩方法的 scaling 逻辑。（可选项，看时间是否充裕）

**运行**：Problem A d=20（只跑最关键 3–4 条就够：SIREN-Large、GFM-lite、static TTN(r=32/64)、DRA）。

**输出图**：

* **Fig A6**：error vs \#params 在 d=10 和 d=20 的对比（或单独一张 d=20 的 Pareto）
* **Fig A7**：time-to-target 随维度的趋势

**预期**：dense baseline 难度明显增大；TTN/DRA 受益于低秩结构，效率优势更明显。

---

## Experiment 4：Problem B — FF5 Benchmark performance（无真解，但必须有强对比）

**目的**：证明在真实系数场下仍有效，且不只是 manufactured 才行。

**运行**：FF5 跑 baseline 1–11（+10 可选）。

**输出图**：

* **Fig B1**：p95/p99 residual vs \#params（Pareto）
* **Fig B2**：训练稳定性曲线（重点对比 no-softlanding）
* **Table B**：best NN / best static TTN / DRA 汇总

**预期**：

* GFM-lite 可能提升 MLP 的尾部 residual，但仍难在参数效率上追上 DRA；
* DRA 在同等 p99 residual 下参数更省，且训练更稳。

---

## Experiment 5：Problem B — Monte Carlo external validation（ 必须要写FF5 MC ）

**目的**：让 FF5 不再被质疑 residual 小不代表 value 对。

**运行**：选 20–50 个测试点 $(t_0,x)$（暂定 $t_0=0$，$x$ 取中心+边缘+随机），用上面 Cole–Hopf + Feynman–Kac 的 MC 估计 $\hat u_{\rm MC}$。

**输出**：

* **Table B-MC**：$u_\theta(0,x)$ vs $\hat u_{\rm MC}(0,x)$ ± SE
* （可选项）**Fig B-MC**：散点图 $u_\theta$ vs $\hat u_{\rm MC}$

**预期**：DRA/TTN 系列与 MC 更一致，或者至少误差随 residual 下降单调改善，形成外部一致性的证据。

---

## Experiment 6（解释性，不能抢上面的主结论）：FF5 Geometry diagnostics（thesis 第 5 章的价值）

**目的**：把我们不仅求解，还能诊断几何结构 or 容量分配做成亮点，而不是主性能指标。

**输出**：

* Hessian interaction energy heatmap vs rank allocation
* local Hessian spectrum（已有）
* policy Jacobian vs regime（已有）

---

# 4 最终要达到的结果可以写成直接用的论文结论句

主文里最终要落到这几句（整篇论文的落点）：

1. **On manufactured HJB with known solution**, DRA-TTN achieves **Pareto-optimal accuracy–cost trade-offs**, matching or closely approaching the static-TTN oracle envelope **without manual rank tuning**.
2. **Soft-landing is necessary for stability**: removing function-preserving growth and optimizer-state migration causes loss spikes and degraded convergence.
3. **Spectral prior helps but is not enough**: GFM-lite (spectral modulation) improves dense-INR baselines, yet DRA-TTN remains more parameter-efficient and more stable, highlighting the benefit of **structural adaptivity** for fully nonlinear HJB.
4. **On FF5 calibrated coefficient fields**, the same conclusions persist under realistic anisotropic/heteroscedastic dynamics; additionally, Monte Carlo validation provides an independent consistency check beyond residual minimization.

---

# 5 暂定执行顺序

1. **先把 Problem A（d=10）跑通**：因为它决定能不能画出来标准的要求图。
2. 先出 **Fig A1/A2（Pareto）** 和 **Fig A3/A5（稳定性+消融）**。
3. 再跑 FF5：先做 **Fig B1/B2**（把 no-softlanding 的 spike 拿出来）。
4. 然后做 FF5 的 **MC 表**（20–50 点，不做全域）。
5. 最后才是（可选项，看时间是否充裕）d=20 scaling、RAR baseline、更多诊断图。
