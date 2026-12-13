# Step 49 Part 4: root-backbone and follower-redundancy allocation

## 1. Frozen candidates

This part jointly analyzes:

- `root_outgoing_edge_share`;
- `follower_out_degree_mean`;
- `grounded_offdiagonal_frobenius_per_sqrt_follower`.

The frozen theorem-candidate register is read-only. All ten candidates remain
`proof_status=not_proved` until their full graph-class claims are resolved.

## 2. Exact edge-allocation identities

Let one directed graph contain one root and `q` followers. Let:

- `m` be the total edge count;
- `m_RF` be root-to-follower edges;
- `m_FR` be follower-to-root edges;
- `m_FF` be follower-to-follower edges;
- `rho_r=m_RF/m` be root outgoing edge share;
- `dbar_F` be mean follower out-degree;
- `phi_off=||offdiag(L_g)||_F/sqrt(q)`.

For a simple unweighted directed graph,

\[
m=m_{RF}+m_{FR}+m_{FF},
\]

\[
\bar d_F=\frac{m-m_{RF}}{q}
=\frac{m}{q}(1-\rho_r),
\]

and

\[
\phi_{off}^2=\frac{m_{FF}}{q}.
\]

Therefore

\[
m_{FR}=q\left(\bar d_F-\phi_{off}^2\right).
\]

When no follower-to-root edge is present,

\[
\bar d_F=\phi_{off}^2,
\qquad
\rho_r=1-\frac{q}{m}\phi_{off}^2.
\]

Thus, at fixed `m` and `q`, the three candidates are not independent. They are
three views of the same edge-budget allocation, except that mean follower
out-degree also counts follower-to-root edges.

## 3. Necessary robustness bounds

If deletion of every single edge must preserve root reachability, every
follower must have at least two incoming edges. Hence the number of edges
entering followers is at least `2q`, and therefore

\[
m\ge 2q.
\]

This is necessary, not sufficient. The allowed-edge policy must also provide
at least two possible incoming edges for every follower. If one follower has
only one allowed incoming edge, full single-edge tolerance is structurally
impossible regardless of search effort.

The direct root star has

\[
m=q,\qquad \rho_r=1,\qquad \bar d_F=0,\qquad \phi_{off}=0,
\]

but its single-edge retention is zero. This demonstrates the central tradeoff:
maximal root directness benefits convergence but does not provide redundancy.

## 4. Recommended large-scale construction rule

### Primary control

Use `root_outgoing_edge_share` to set the root-broadcast backbone. It is
scale-free and directly controls one-hop access to the unique leader.

Do not maximize it unconditionally. Once robustness is included, the correct
objective is a high but not isolated root share, followed by verified alternate
paths.

### Secondary control

Use the square of
`grounded_offdiagonal_frobenius_per_sqrt_follower` to set the internal edge
budget because

\[
q\phi_{off}^2=m_{FF}.
\]

This quantity controls how many follower-to-follower edges are available for
redundancy, but it does not prove that those edges form useful alternate root
paths. Exact reachability and `R1` must still be evaluated.

### Derived accounting feature

Retain `follower_out_degree_mean` for interpretation and consistency auditing,
but do not optimize it independently at fixed `m` and `q`. It is exactly
coupled to root outgoing share.

### Follower-to-root edges

In the frozen fixed-root leader-following dynamics, follower-to-root edges do
not enter the grounded follower dynamics. The recommended default for future
large-scale candidate generation is therefore `m_FR=0`. Such edges should be
added only when an explicit application requirement outside the frozen
follower dynamics justifies them.

## 5. Recommended workflow

1. Choose the narrow total edge-budget interval predicted from small scales.
2. Build a legal root-broadcast backbone, preferably root-to-all-follower when
   allowed.
3. Allocate the remaining budget to follower-to-follower edges that create
   verified alternate root paths.
4. Before targeting `R1=1`, check `m>=2q` and at least two allowed incoming
   edges per follower.
5. Preserve several allocation levels rather than selecting one proxy optimum.
6. Evaluate exact `R1`, strict `T_0.02^math`, and `J_wc` on the retained set.

## 6. Counterexample boundary

Six deterministic checks use the same legal OODA configuration `(1,1,1,2)`
and the same seven-edge budget. They disprove universal monotone ranking of
strict settling time and worst-case error energy by each of the three
structural features.

The validation script recomputes all objective values with the frozen project
metric backend. Therefore the exact identities and construction roles are
proved or recommended, but the frozen empirical candidates remain
`not_proved` as universal dynamic ranking rules.

## 7. Large-scale status

The identities and necessary robustness bounds are valid for arbitrary graph
size. The proposed root-backbone plus internal-redundancy construction policy
is the most defensible large-scale rule currently available, but its ability to
produce superior 8-node and larger Pareto candidates still requires external
construction validation.
