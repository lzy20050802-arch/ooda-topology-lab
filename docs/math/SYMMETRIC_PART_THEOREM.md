# 第49步第一部分：grounded Laplacian 对称部定理与边界

## 1. 候选与严格对象

经验候选为

\[
\mu(G)=\lambda_{\min}\!\left(\frac{L_g+L_g^\mathsf T}{2}\right).
\]

4—6节点发现集、七节点盲测和同成本反事实结果均支持“较大的
\(\mu\) 更倾向于优质拓扑”。本部分不把经验相关性直接提升为全局单调
定理，而是分别解决：可以严格证明什么、该条件是否必要，以及它能否对任意
两张图的实际动力学指标进行全序排序。

## 2. 定理：欧几里得收缩充分证书

设误差系统为

\[
\dot e=-L_g e,
\qquad
S=\frac{L_g+L_g^\mathsf T}{2},
\qquad
\mu=\lambda_{\min}(S).
\]

若 \(\mu>0\)，则对任意 \(t\ge0\)，

\[
\|e^{-L_gt}\|_2\le e^{-\mu t}.
\]

因此对任意 \(0<\varepsilon<1\)，

\[
T_\varepsilon^{\mathrm{math}}
\le \frac{\ln(1/\varepsilon)}{\mu},
\qquad
J_{\mathrm{wc}}\le\frac{1}{2\mu},
\]

并且

\[
\sigma_{\min}(L_g)\ge\mu,
\qquad
\|L_g^{-1}\|_2\le\frac1\mu.
\]

### 证明

由

\[
\frac{\mathrm d}{\mathrm dt}\|e(t)\|_2^2
=-e^\mathsf T(L_g+L_g^\mathsf T)e
=-2e^\mathsf TSe
\le-2\mu\|e(t)\|_2^2,
\]

应用 Grönwall 不等式即得转移矩阵范数界。收敛时间界来自该指数上界首次
低于 \(\varepsilon\) 的时刻；能量界来自对
\(e^{-2\mu t}\) 在 \([0,\infty)\) 上积分。对任意单位向量 \(x\)，

\[
\mu\le x^\mathsf TL_gx\le\|L_gx\|_2,
\]

再对 \(x\) 取下确界即可得到奇异值与逆范数界。

## 3. 等号类

当 \(L_g\) 对称正定时，最慢特征方向使上述界取等号。根广播星形图满足
\(L_g=I_q\)，故

\[
T_{0.02}^{\mathrm{math}}=\ln 50,
\qquad
J_{\mathrm{wc}}=\frac12.
\]

## 4. 非必要性反例

取六个follower，根仅连接第一个follower，第一个follower再连接其余五个。
对应

\[
L_g=I-N,
\qquad N^2=0.
\]

所有 \(L_g\) 特征值均为1，且

\[
e^{-L_gt}=e^{-t}(I+tN)\to0.
\]

但

\[
\lambda_{\min}\!\left(\frac{L_g+L_g^\mathsf T}{2}\right)
=1-\frac{\sqrt5}{2}<0.
\]

因此 \(\mu>0\) 只是欧几里得瞬时收缩的充分条件，不是根可达一致性稳定的
必要条件。

## 5. 固定配置、固定边预算下的单调性反例

考虑配置 \((1,1,1,2)\) 的两张合法拓扑，二者均有7条边。
程序使用项目冻结的严格收敛时间算法和Lyapunov能量算法进行认证：

- 拓扑A：\(\mu_A=0.5\)，但
  \(T_A\approx4.59760380\)、\(J_A\approx0.78867513\)；
- 拓扑B：\(\mu_B\approx0.47431288\)，但
  \(T_B\approx4.53224604\)、\(J_B\approx0.78176354\)。

严格收敛认证满足：拓扑A仍高于阈值的已观测时刻，大于拓扑B的严格收敛
上界，因此 \(T_A>T_B\) 的区间不重叠。两张图的Lyapunov残差均低于
\(10^{-12}\)。

所以即使节点规模、OODA层配置和边数完全相同，较大的 \(\mu\) 也不保证
实际 \(T_{0.02}^{\mathrm{math}}\) 或 \(J_{\mathrm{wc}}\) 必然更小。

## 6. 第一个候选的正式解析结论

`grounded_symmetric_part_eigen_min` 应解析为：

- **已证明**：当 \(\mu>0\) 时，它给出严格、可解释的动力学充分上界；
- **已否定**：它不是稳定性的必要条件；
- **已否定**：它不能作为任意固定预算拓扑之间实际动力学指标的全局单调排序；
- **仍保留**：它作为经验筛选特征在4—7节点上具有稳定统计与反事实证据。

因此不能直接把冻结登记表中的候选整体改为 `proved`。更准确的解析状态是：

```text
proved_sufficient_bounds_but_universal_monotone_ranking_false
```

第47步封存登记表的 `proof_status=not_proved` 在本步骤中保持不变，后续应在
独立的定理解析登记表中记录这一更细粒度结论。
