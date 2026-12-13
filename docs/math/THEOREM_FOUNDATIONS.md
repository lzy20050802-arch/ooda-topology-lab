# 第48步：定理候选的严格数学基础

## 1. 适用模型

设唯一根节点为 \(r=\mathrm{OBS1}\)，follower集合为
\(F=V\setminus\{r\}\)，其大小为 \(q\)。拓扑为简单、无权、有向、
根可达图。项目采用接收者为行、发送者为列的邻接矩阵，并定义

\[
L=D_{\mathrm{in}}-A,\qquad
L_g=L[\text{删除根行和根列}],
\qquad
\dot e=-L_g e.
\]

本文件只证明候选特征之间的恒等式和若干严格充分界，不把第47步的10项
经验候选整体改写为“已证明定理”。正式证据表中的 `proof_status` 仍为
`not_proved`。

## 2. 边分配恒等式

记总边数为 \(m\)，根节点出度为 \(d_r^+\)。所有边的发送者要么是根，
要么是follower，因此

\[
\sum_{i\in F} d_i^+ = m-d_r^+.
\]

于是

\[
\overline d_F^+
=\frac{m-d_r^+}{q}
=\frac{m}{q}\left(1-\frac{d_r^+}{m}\right).
\]

项目中的两个候选正是

\[
\texttt{follower\_out\_degree\_mean}=\overline d_F^+,
\qquad
\texttt{root\_outgoing\_edge\_share}=\frac{d_r^+}{m}.
\]

因此在固定 \(q,m\) 的严格匹配层内，两者是完全反向的仿射等价量，而不是
两条独立规律。较高的根出边占比必然对应较低的follower平均出度。

这个恒等式本身不证明鲁棒性或动力学性能更优；它只证明两项经验特征描述
同一个边预算分配自由度。

## 3. Grounded Laplacian奇异值恒等式

对根可达拓扑，\(L_g\) 可逆。设其奇异值为

\[
\sigma_1\ge\cdots\ge\sigma_q>0.
\]

则严格成立

\[
\|L_g^{-1}\|_2=\frac{1}{\sigma_q},
\]

即

\[
\texttt{grounded\_inverse\_norm\_2}
=
\frac{1}{\texttt{grounded\_singular\_min}}.
\]

因此这两项也是严格等价的反向表达。

此外，

\[
\kappa_2(L_g)
=\frac{\sigma_1}{\sigma_q}
=\sigma_1\|L_g^{-1}\|_2,
\]

而归一化逆Frobenius范数满足

\[
\frac{\|L_g^{-1}\|_F}{\sqrt q}
=
\sqrt{\frac{1}{q}\sum_{i=1}^{q}\frac{1}{\sigma_i^2}},
\]

即逆奇异值的均方根，因而有

\[
\frac{1}{\sigma_1}
\le
\frac{\|L_g^{-1}\|_F}{\sqrt q}
\le
\frac{1}{\sigma_q}.
\]

条件数、逆Frobenius范数和最小奇异值相关，但除上述恒等式外，它们不能在
任意非正规矩阵之间互相完全排序。

## 4. Grounded Laplacian非对角Frobenius范数

在简单无权模型中，每条follower到follower的边恰好在 \(L_g\) 的非对角
部分产生一个 \(-1\)。设此类边数为 \(m_{FF}\)，则

\[
\|\operatorname{offdiag}(L_g)\|_F^2=m_{FF},
\]

所以

\[
\texttt{grounded\_offdiagonal\_frobenius\_per\_sqrt\_follower}
=
\sqrt{\frac{m_{FF}}{q}}.
\]

该候选实际上是follower内部通信边密度的平方根表达。它并非独立的深层谱量。

## 5. 对称部正定所给出的严格动力学界

定义

\[
S=\frac{L_g+L_g^\mathsf T}{2},
\qquad
\mu=\lambda_{\min}(S).
\]

若 \(\mu>0\)，则

\[
\frac{\mathrm d}{\mathrm dt}\|e(t)\|_2^2
=
-e^\mathsf T(L_g+L_g^\mathsf T)e
\le
-2\mu\|e(t)\|_2^2.
\]

由Grönwall不等式得到

\[
\|e^{-L_gt}\|_2\le e^{-\mu t}.
\]

因此对项目的永久保持型严格收敛时间，

\[
T_\varepsilon^{\mathrm{math}}
\le
\frac{\ln(1/\varepsilon)}{\mu}.
\]

对 \(\varepsilon=0.02\)，

\[
T_{0.02}^{\mathrm{math}}
\le
\frac{\ln 50}{\mu}.
\]

又因为

\[
J_{\mathrm{wc}}
=
\sup_{\|e(0)\|_2=1}
\int_0^\infty \|e(t)\|_2^2\,\mathrm dt,
\]

所以

\[
J_{\mathrm{wc}}
\le
\int_0^\infty e^{-2\mu t}\,\mathrm dt
=
\frac{1}{2\mu}.
\]

并且对任意单位向量 \(x\)，

\[
\mu
\le x^\mathsf T L_gx
\le \|L_gx\|_2,
\]

从而

\[
\sigma_{\min}(L_g)\ge\mu,
\qquad
\|L_g^{-1}\|_2\le\frac{1}{\mu}.
\]

这为
`grounded_symmetric_part_eigen_min` 提供了严格的动力学机制解释：
更大的 \(\mu\) 会产生更紧的收敛时间、误差能量和逆范数上界。

必须保留的边界是：这些是充分上界。对任意两张非正规拓扑，较大的
\(\mu\) 不自动保证实际 \(T_\varepsilon^{\mathrm{math}}\) 或
\(J_{\mathrm{wc}}\) 必然严格更小，因为界可能松弛。若 \(L_g\) 对称正定，
则相应界对最慢特征方向取等号。

当 \(\mu\le0\) 时，不能使用上述欧几里得收缩界；这不意味着根可达一致性
系统不稳定。项目现有严格求解器和Lyapunov尾部证书仍可处理这种非收缩但
正稳定的非正规系统。

## 6. 根路径几何界

根的每一条出边对应一个距离为1的follower。其余follower的距离至少为2。
因此

\[
\overline d_r
\ge
\frac{d_r^+\cdot1+(q-d_r^+)\cdot2}{q}
=
2-\frac{d_r^+}{q}.
\]

等号成立当且仅当所有非直接follower都恰好位于距离2。

又因为根出边占比 \(s_r=d_r^+/m\)，所以固定 \(q,m\) 时

\[
\overline d_r\ge 2-\frac{m}{q}s_r.
\]

此外，

\[
d_{\max}=1
\iff d_r^+=q,
\]

而 \(d_r^+<q\) 时必有 \(d_{\max}\ge2\)。

这些结论把根出边占比与根距离候选连接起来，但不能单独推出故障保持率或
严格动力学指标的全序关系。

## 7. 10项候选的依赖归并

10项候选应先归并为以下机制组：

1. **边预算分配组**
   - `follower_out_degree_mean`
   - `root_outgoing_edge_share`
   - 两者在固定 \(q,m\) 下严格仿射等价。

2. **最小奇异值/逆范数组**
   - `grounded_singular_min`
   - `grounded_inverse_norm_2`
   - 两者严格互为倒数。

3. **奇异值谱汇总组**
   - `grounded_condition_number_2`
   - `grounded_inverse_frobenius_per_sqrt_follower`
   - 与最小奇异值有关，但仍包含最大奇异值或全谱信息。

4. **follower内部边组**
   - `grounded_offdiagonal_frobenius_per_sqrt_follower`
   - 严格等于 \(\sqrt{m_{FF}/q}\)。

5. **欧几里得收缩证书组**
   - `grounded_symmetric_part_eigen_min`
   - 直接给出 \(T_\varepsilon^{\mathrm{math}}\)、\(J_{\mathrm{wc}}\) 和
     \(\|L_g^{-1}\|_2\) 的充分上界。

6. **根路径几何组**
   - `root_distance_mean`
   - `root_distance_max`
   - 与根直接覆盖度存在严格组合界。

因此，10项经验候选并不对应10条相互独立的定理。更合理的下一步是将它们
压缩成约6个机制命题，再分别搜索反例、等号条件和OODA结构边界。
