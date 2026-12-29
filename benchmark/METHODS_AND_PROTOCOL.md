# Detailed-balance-inspired methods on continual Permuted MNIST

This is a practical method screen. The central methods come from the common-reference-distribution / acceptance-rejection analysis and its waiting-cost obstruction. Literature methods are comparators, not proposed contributions. Earlier generic norm projection and invariant-repair prototypes are excluded.

## Follow-up clocks and large-query checks

The later same_optimization_time/ analysis uses the manuscript clock u=eta times attempted updates, including rejection. It restricts to the39 configurations with eta=.01 so historical dwell and total history time also agree; the .001 rows are not silently pooled. This is not wall-clock timing.

large_budget_exact/ extends the held query to65536 attempts without retraining historical endpoints. It retains the existing SGD, two untempered uncapped FluxGate noise scales, and the earlier relaxed capped FluxGate. A separate matched-Gaussian initialization branch is explicitly N=0. It does not claim to simulate Gaussian historical training. Its stationary-law interpretation is proved separately in STATIONARITY_SCOPE.md and is initialization-averaged, not a pointwise finite-mean assertion.

large_budget_history_cap/ uses the same two untempered proposals with a task-reset rejection cap626, strictly exceeding the historical task length625. Consequently its historical kernel is pathwise identical to the corresponding uncapped kernel; the actual historical endpoints can be reused. A held query can later force. The deterministic-orbit waiting bound does not transfer to noisy proposals. These extended runs use fixed existing noise scales, three initializations and two queries, and do not establish a new tuned benchmark winner. Registration files record configurations before each run.

## Registered screen

36 configurations, 3 paired initializations and history streams, 100 historical tasks, 625 attempts/task, batch16. Official L2_Init MLP: two hidden layers of width100 and default torch Linear initialization. Each task is a fresh random pixel permutation of MNIST; all methods share task permutations and batches within a seed. Task zero is also randomized. Training uses a sample10000 images afresh per task and shuffle batches without replacement; evaluate1000 test images. Normalize pixels to[-1,1] exactly as official ToTensor/Normalize(.5,.5).

The official paper configuration has500 tasks; this first100-task screen is not a reproduction of its final reported scores. We reproduce its network, baseline updates and listed hyperparameter choices. Task ordering and added independent query evaluation are documented adaptations.

At histories0,10,30,100, clone the entire state for two independent fresh task permutations per seed, and learn for625 attempted updates. Keep full loss/accuracy traces every16 attempts and at625. Probes do not change the historical parameters or RNG. Queries use the same algorithm as history. Rejected attempts always count. The six probe observations per configuration are clustered within three histories; they do not establish tail quantiles with high precision.

## Literature baselines

Official source: https://github.com/skumar9876/L2_Init at commit3f86d26ff06c20a39c556dfc43a3ecd844d5c55e.

- SGD: learning rates .01,.001.
- L2 Init: those rates, regularization strengths .01,.001,.0001,.00001; same fixed initialization target as official L2InitAgent.
- Shrink&Perturb: those rates, shrink .001,.0001 crossed with perturbation .001,.0001. This is a prespecified subset of the official sweep, not a claim of fully tuned optimal baselines.

The vectorized updates were numerically checked against the actual official BaseAgent,L2InitAgent,ShrinkAndPerturbAgent at matching parameters and random draws: max discrepancy7.5e-9. Baseline implementation details are not invented. Official repositories for Continual Backpropagation and Self-Normalized Resets were identified, but no result for those algorithms is claimed here.

## Reference density

Use a zero-mean factorized Gaussian reference with each parameter tensor's coordinate variance matching default Linear initialization,1/(3 fan_in). Define U(theta) as its quadratic negative log density, up to the cancelling normalization constant. Actual initialization remains the official uniform law. We do not pretend the run starts in the Gaussian stationary distribution.

## Energy gate: a cheap approximate correction

Propose z=theta-eta*g_B(theta). Accept with min(1,exp(beta*(U(theta)-U(z)))). Beta=.01,.1,1, each with no cap or a cap of16 attempts. Rejecting retains theta. The missing reverse-proposal-density term is deliberate: this is a heuristic reference-density gate, not Metropolis-Hastings or a detailed-balance theorem for GD.

## Flux gate: evaluate both directions

Propose z=theta-eta*g_B(theta)+Sigma(theta,B)^(1/2)*xi, xi standard Gaussian. Each parameter tensor uses a positive isotropic standard deviation equal to noise_multiplier*eta*RMS(g_B(theta)) plus a small positive prior-scaled floor. Noise multiplier1 or10. Recompute the same minibatch gradient at z, including its reverse covariance. Compute

    R = U(theta)-U(z)+log q_B(z,theta)-log q_B(theta,z).
    accept = min(1,exp(beta*R)).

Beta is1,1/sqrt(parameter_count),or1/parameter_count. Each has uncapped and16-attempt-capped versions. For beta1 without a cap, this is the exact mathematical conditional-minibatch MH ratio for the fixed reference. The other versions intentionally relax it; no exact balance claim applies. Computation is floating-point. The implemented Gaussian log-ratio algebra was separately checked against torch.distributions to1.5e-14 in float64. Stable difference-of-squares is used for the quadratic potential difference.

This construction uses Gaussian proposal noise to provide reverse support. It does not assume the intractable deterministic task-mixture SGD density is known. Its reference is not the task posterior. Exact balance can therefore be achieved while learning the current task extremely slowly; the experiment must measure that cost, not just whether a flat history curve exists.

## Waiting cap

Reset the rejection counter at each new task and on acceptance. On attempt16 after consecutive nonacceptance, force the current proposal. This changes the accepted process and generally breaks its balance. We do not transfer the toy deterministic-orbit bound T<=MJ to this fresh-noise proposal process. Both history and query use the same cap.

## Evaluation and inference boundaries

Report every configuration, not only a selected winner. Primary pilot outputs are task accuracy versus history and fresh-query loss/accuracy curves; keep initial query loss and acceptance/forced-update fractions. Flux proposals require two gradient evaluations per attempt; SGD,L2Init,SP and energy proposals require one. Compare query performance also under a common gradient-evaluation budget. Equal attempted steps are not equal total historical compute. Batched wall time is a screening throughput measurement, not per-method latency; selected single-method timing is required for latency claims.

No method is declared practically effective merely for maintaining low performance. Improvement must preserve useful current-task learning and outperform appropriately tuned literature comparators on later fresh queries. This pilot has only3 histories, a shortened horizon and one dataset; any observed gain needs independent seeds, longer histories and a second benchmark. No formal plasticity-protection conclusion or novelty claim follows from finite experiments.

## Preprocessing correction
The earlier pmnist_screen directory was stopped as an engineering run after finding its[0,1] preprocessing did not match the official[-1,1] transform. Its results are excluded. The corrected registered run is pmnist_official_protocol; it also restores random per-task10000-example subsampling, no-replacement minibatch order, and1000-image test evaluation. Source copies and old evidence are retained separately.

Matched-query-compute comparison uses512 gradient evaluations, a point observed exactly for both one-gradient (step512) and two-gradient (step256) proposals on the16-step logging grid. Also retain the original625-attempt endpoint for every method. This choice avoids comparing rounded608 evaluations with625; it does not discard the attempt-budget result.

## Follow-up local acceptance screen, registered before running
After the first10 corrected tasks revealed severe full-network rejection overhead, add12 candidates: layerwise/neuronwise reference-energy acceptances, beta .1/1/10, cap0/16. All retain the identical task law, model, step size. Simultaneous local decisions are heuristic and do not inherit exact MH balance. Same18 official baseline trajectories are reused rather than redefined or rerun. Local accepted/forced fractions are parameter-count weighted, so a partly accepted iteration contributes a fraction rather than a full update. Evidence selection is exploratory; no held-out confirmation claimed.

## Historical-state diagnostic
After both screens complete, reuse every final checkpoint and probe with the same raw SGD learning rate .01 on the same independent new tasks. This is a diagnostic intervention, not a proposed competitor. At512 gradient evaluations decompose the accuracy difference from raw-SGD history into(1)the historical-state difference under common SGD probes and(2)the effect of replacing that common probe by each method's actual probe. Both terms may have either sign for noisy proposals; no general stochastic-order theorem is asserted.

Important scope boundary: the computable exact FluxGate enforces the reference separately for each minibatch kernel, a stronger requirement than invariance/reversibility of the actual task-mixture historical kernel in our original theory. Its failure does not refute that weaker mixed-task route. Energy/local gates are inexpensive approximations rather than faithful estimators of the full mixture density. The original mixture-density interface remains a separate candidate-design problem; do not summarize this screen as disproving detailed-balance-based plasticity control.
