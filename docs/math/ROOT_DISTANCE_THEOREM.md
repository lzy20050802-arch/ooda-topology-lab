# Step 49 Part 5: Root-Distance Theorem and Scalability Boundary

## Scope

This resolution jointly analyzes the two frozen empirical candidates:

- `root_distance_mean`
- `root_distance_max`

Their names, empirical directions, and `proof_status=not_proved` remain
unchanged. Two scale-normalized excess distances are added only as derived
analysis fields, not as new theorem candidates.

## Exact directed-distance bounds

Let the unique root be `OBS1`, let there be `q` followers, and let `d_i` be
the directed shortest-path distance from the root to follower `i`. Root
reachability implies

\[
1 \le d_i \le q.
\]

Therefore

\[
1 \le \bar d_r \le d_{r,\max} \le q,
\]

where

\[
\bar d_r=\frac{1}{q}\sum_{i=1}^{q}d_i,
\qquad
d_{r,\max}=\max_i d_i.
\]

Because at least one follower attains the maximum distance,

\[
\bar d_r \ge 1+\frac{d_{r,\max}-1}{q}.
\]

If the root has `r` direct outgoing edges to followers, exactly `r` followers
can have distance one and every remaining follower has distance at least two.
Thus

\[
\bar d_r \ge 2-\frac{r}{q}.
\]

Equality holds when every non-direct follower is exactly two hops from the
root. The direct star satisfies `r=q`, `mean=1`, and `max=1`.

## Recommended derived normalization

For cross-scale shape analysis, use excess normalization:

\[
\widetilde d=\frac{d-1}{q-1}.
\]

Applied to the mean and maximum, this produces values in `[0,1]`. The
subtraction removes the unavoidable one-hop baseline; division by `q-1`
uses the maximum possible excess simple-path depth.

This normalization is deliberately **derived only**. Raw hop counts remain
operationally meaningful and remain the two frozen formal candidates.

## Recommended roles

1. **Primary construction constraint: `root_distance_max`.** Use it as a hard
   or tiered worst-depth cap. It prevents a deep follower from being hidden by
   an average.
2. **Secondary screen: `root_distance_mean`.** Use it after the maximum-depth
   constraint to improve average root access or break ties.
3. **Cross-scale diagnostics:** the two excess-normalized variants. Use them to
   compare graph shape across follower counts; do not use them as new formal
   candidates or final-ranking objectives.

## Critical limitation

Shortest-path distance ignores path multiplicity. A graph can have a short
root distance but no alternative path after one edge fails. It also does not
capture nonnormal transient amplification. Therefore root distance must be
combined with exact `R1`, strict `T_0.02^math`, and `J_wc`.

Four fixed-configuration, fixed-seven-edge OODA counterexamples show that
smaller mean or maximum root distance does not universally imply smaller
strict settling time or worst-case error energy.

## Large-scale recommendation

For 8-node and larger construction, retain several maximum-depth and
mean-depth tiers. Use the normalized variants to compare structural shape
across scales, but let exact robustness and strict dynamics select the final
candidate set. No universal large-scale threshold is claimed before external
validation.
