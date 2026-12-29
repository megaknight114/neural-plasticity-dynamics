# What exact minibatch invariance does and does not guarantee

Let pi be a parameter distribution independent of tasks. For every fixed minibatch b, let M_b be the complete proposal/accept/reject transition, including holding after rejection. Suppose pi M_b = pi. Batch sequences may be random but are sampled independently of the starting parameters; condition on the entire sequence in the argument below. Learning-rate and batch schedules are fixed in advance. No stopping upon success is included in M_b.

## Proposition 1: fixed-time performance under a stationary start

Start theta_0 ~ pi. For every fixed task y, every predetermined number j of query attempts, and every integrable observable f_y,

    theta_j | y ~ pi,
    E[f_y(theta_j) | y] = integral f_y(theta) pi(d theta).

Proof: conditional on all batches, theta_0 has law pi. Inductively, pi M_b1 ... M_bj = pi. Integrate over the batch sequence. The same induction applies to any fixed number of historical tasks. Thus a subsequent independent query has the same full path law as a fresh query averaged over pi, if its protocol is the same.

This is an initialization-averaged assertion, not a bound for each fixed initialization. It uses the stronger requirement that each minibatch transition preserves pi; the original historical task-mixture theory only requires the appropriate mixed historical kernel to preserve pi.

In fact, theta_j is independent of the current task Y: its conditional law is the same pi for every Y. This explains the restriction more directly than a waiting-time argument. The current parameter vector cannot encode information about which task was drawn, although the trajectory or a stopping time can.

For comparison, invariance of only the mixture does not imply this independence. On a two-point state/task space, take independent uniform theta_0,Y in {-1,+1} and update theta_1=Y. The task-mixture kernel is reversible with respect to the uniform pi, while theta_1 reveals Y perfectly. This elementary example only distinguishes the two conditions; it is not a proposed benchmark method or a neural-network result.

For a C-class classifier with a class-exchangeable pi and almost surely unique argmax, every fixed input and label has pi-averaged accuracy 1/C. Hence the query test accuracy has expectation exactly 1/C at every predetermined j, and the mean cross entropy is at least log C by Jensen's inequality. The zero-mean independent Gaussian output weights and biases used in the matched-reference branch satisfy this symmetry; ties have probability zero due to the nondegenerate output biases.

This does NOT assert that a trajectory can never hit a low-loss set. A stationary trajectory may make rare visits and then leave. It also does not apply to stopping and returning the best point found, because that selected point does not generally have law pi.

## Proposition 2: a bound for a first-hit query

For fixed task y, let A_y = {theta: L_y(theta) <= epsilon}, p_y = pi(A_y), and T_y = eta * inf{j >= 0: theta_j in A_y}. Under the stationary start of Proposition 1, for every integer J >= 0,

    Pr(T_y <= eta J | y) <= min(1, (J+1) p_y).

Proof: the event is the union of J+1 visits, each having probability p_y. Use the union bound; no independence or mixing assumption is needed. Averaging over an independent task gives the same bound with E_Y[p_Y]. In particular, a q-quantile reached at grid index J must satisfy J >= q / p_y - 1 when p_y > 0. If p_y = 0, the countable union has probability zero.

A positive invariant-measure learning region and suitable accessibility can yield finite hitting quantiles. Invariance alone supplies neither their finiteness nor a useful numerical size. No finite observed non-hit is called an infinite hitting time.

## Why this proposal has a severe rejection cost

As a local calculation ONLY, freeze a gradient g and an isotropic proposal standard deviation sigma. A proposal is z = theta - eta g + sigma xi, xi ~ N(0,I_d). If the reverse gradient and variance equal the forward ones, then

    log(q(z,theta)/q(theta,z))
      = -2 eta^2 ||g||^2 / sigma^2 + 2 eta <g,xi> / sigma.

Taking sigma = c eta ||g|| / sqrt(d) yields a Gaussian term with mean -2d/c^2 and standard deviation 2 sqrt(d)/c. This identifies a dimension-dependent forward/reverse support-overlap problem. It is not a theorem for the varying-gradient network: the actual code recomputes the reverse gradient and variance and includes the target-density term. The experiment logs their exact implemented sum; the local calculation is explanatory, not a replacement for it.

## Experiment boundary

The uniform-initialization branches reuse actual endpoints after 100 historical tasks. The Gaussian branches are new N=0 starts sampled exactly from the chosen reference in mathematical law. No Gaussian N=100 history is claimed to have been simulated. Proposition 1 explains the stationary marginal comparison under the ideal exact kernel; float32 execution is an approximation to that mathematical kernel. Large-budget runs test two existing noise scales, not all detailed-balance proposals or the weaker mixed-task construction.
