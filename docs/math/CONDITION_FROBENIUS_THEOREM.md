# Step 49 Part 3: condition number and normalized inverse Frobenius

## 1. Frozen candidates

This part jointly resolves:

- `grounded_condition_number_2`;
- `grounded_inverse_frobenius_per_sqrt_follower`.

It does not modify the frozen theorem-candidate register. Both records remain
`proof_status=not_proved` until the complete graph-class claim is resolved.

## 2. Exact dimension-independent identities

Let the singular values of an invertible follower grounded Laplacian be

\[
\sigma_1\ge\sigma_2\ge\cdots\ge\sigma_q>0.
\]

Then

\[
\kappa_2(L_g)=\frac{\sigma_1}{\sigma_q},
\]

and

\[
\phi_F(L_g)
=\frac{\|L_g^{-1}\|_F}{\sqrt q}
=\sqrt{\frac1q\sum_{i=1}^q\frac1{\sigma_i^2}}.
\]

Therefore

\[
\frac1{\sigma_1}\le \phi_F(L_g)\le\frac1{\sigma_q},
\]

and

\[
\frac{\kappa_2(L_g)}{\sqrt q}
\le \sigma_1\phi_F(L_g)
\le \kappa_2(L_g).
\]

The scale laws are

\[
\kappa_2(\alpha L_g)=\kappa_2(L_g),\qquad
\phi_F(\alpha L_g)=\frac{\phi_F(L_g)}{|\alpha|}.
\]

## 3. Recommended interpretation

### Preferred feature within this pair

Use `grounded_inverse_frobenius_per_sqrt_follower` as the preferred broad
matrix screening feature because it:

1. is explicitly normalized by follower count;
2. aggregates the entire inverse singular spectrum;
3. retains absolute sensitivity information;
4. remains computationally inexpensive.

It is still only a surrogate. Fixed-budget OODA counterexamples show that a
smaller value does not universally imply smaller strict settling time or
smaller worst-case error energy.

### Secondary feature

Use `grounded_condition_number_2` only as a secondary anisotropy diagnostic or
tie breaker. It is dimensionless, but its scale invariance means it cannot
represent absolute dynamic speed. A well-conditioned matrix can still be slow
if all singular values are simultaneously small.

### Recommended conflict policy

1. Preserve OODA legality, root reachability, edge budget and robustness.
2. Exact `T_0.02^math` and `J_wc` override all surrogate rankings.
3. Before exact metrics are available, a positive symmetric-part certificate
   has priority because it provides a rigorous bound.
4. Next prefer lower normalized inverse Frobenius.
5. Use condition number only as a secondary diagnostic or tie breaker.
6. Retain a diverse shortlist and perform strict dynamic verification; never
   claim global optimality from either candidate alone.

## 4. Counterexample boundary

Four deterministic examples use the same legal OODA allocation `(1,1,1,2)`
and the same seven-edge budget. They separately disprove universal monotone
ranking of:

- strict `T_0.02^math` by condition number;
- `J_wc` by condition number;
- strict `T_0.02^math` by normalized inverse Frobenius;
- `J_wc` by normalized inverse Frobenius.

The project validation script recomputes these examples with the frozen project
metric implementation rather than accepting the embedded reference values.

## 5. Large-scale status

The identities, bounds and role recommendations are valid at arbitrary matrix
dimension. Their effectiveness as 8-node and larger construction heuristics is
not yet externally validated. The final project-wide
`property_scalability_registry.csv` should therefore classify these two
features as screening features requiring large-scale validation, not as
proven construction rules.
