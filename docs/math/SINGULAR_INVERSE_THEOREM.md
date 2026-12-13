# Step 49: minimum singular value and inverse two-norm

## 1. Frozen candidates

This step jointly resolves the following frozen empirical candidates:

- `grounded_singular_min`, empirical direction `+1`;
- `grounded_inverse_norm_2`, empirical direction `-1`.

The frozen candidate register is read-only. Both records remain
`proof_status=not_proved`.

## 2. Exact reciprocal identity

For every invertible grounded Laplacian \(L_g\),

\[
\|L_g^{-1}\|_2=\frac{1}{\sigma_{\min}(L_g)}.
\]

Consequently, the two empirical candidates contain exactly the same scalar
information with opposite order. A larger minimum singular value is equivalent
to a smaller inverse two-norm.

For \(q\) followers,

\[
\frac{\|L_g^{-1}\|_2}{\sqrt q}
\leq
\frac{\|L_g^{-1}\|_F}{\sqrt q}
\leq
\|L_g^{-1}\|_2.
\]

This connects the pair to the later normalized inverse-Frobenius candidate.

## 3. Exact formula on the symmetric positive-definite subclass

If \(L_g=L_g^\mathsf T\succ0\), then

\[
\|e^{-L_gt}\|_2=e^{-\sigma_{\min}(L_g)t}.
\]

Hence, for \(0<\varepsilon<1\),

\[
T_\varepsilon^{\mathrm{math}}
=
\frac{\log(1/\varepsilon)}{\sigma_{\min}(L_g)},
\qquad
J_{\mathrm{wc}}
=
\frac{1}{2\sigma_{\min}(L_g)}.
\]

For the root-broadcast star, \(L_g=I_q\), so

\[
T_{0.02}^{\mathrm{math}}=\log 50,
\qquad
J_{\mathrm{wc}}=\frac12.
\]

Thus the empirical directions are exact on this restricted matrix class.

## 4. Why the formula does not extend to all directed graphs

A general directed grounded Laplacian can be nonnormal. The static quantity
\(\sigma_{\min}(L_g)\) describes the least instantaneous amplification of the
linear map \(L_g\), but it does not uniquely determine the complete transient
family \(e^{-L_gt}\) or the Lyapunov solution

\[
L_g^\mathsf TP+PL_g=I.
\]

The code includes two OODA-valid counterexamples. Both use configuration
\((1,1,1,2)\) and exactly seven edges.

### 4.1 Settling-time reversal

The first pair satisfies

\[
\sigma_{\min}(L_A)>\sigma_{\min}(L_B),
\]

but the monotone crossing brackets satisfy

\[
T_{0.02}^{\mathrm{math}}(L_A)
>
T_{0.02}^{\mathrm{math}}(L_B).
\]

Both symmetric parts are positive definite, so the transition norms are
non-increasing and the separated crossing brackets certify the reversed order.

### 4.2 Worst-case-energy reversal

The second pair also satisfies

\[
\sigma_{\min}(L_A)>\sigma_{\min}(L_B),
\]

but direct Lyapunov evaluation gives

\[
J_{\mathrm{wc}}(L_A)>J_{\mathrm{wc}}(L_B).
\]

The inequality margins are much larger than the reported Lyapunov residuals.

## 5. Formal resolution

The appropriate resolution string is

`exact_reciprocal_identity_and_spd_formula_but_universal_dynamic_ranking_false`.

This means:

1. the reciprocal identity is proved;
2. exact performance formulae are proved for the symmetric positive-definite
   subclass;
3. universal monotone ranking of strict settling time is false;
4. universal monotone ranking of worst-case error energy is false;
5. the sealed empirical records remain `not_proved` because their original
   unrestricted graph-class interpretation is not a valid theorem.
