"""Value functions for the one-step / k-step rollout policy under unheralded loss.

Each module subclasses value_rollout.RolloutValuePolicy (or another module here)
and replaces the value of a branch. Bounds marked <= V* are success
probabilities of explicit fallback policies, so they never exceed the optimum.

  cluster     ClusterPolicy        survival of a basis-consistent family of routes (<= V*)
  lsafe       LSafePolicy, LMaxPolicy
                                   safe fallback bound L, and max(L, cluster) (<= V*)
  vfam        FamilyPolicy         family fallback bound V_fam (<= V*)
              EffLpxPolicy         lpx * V_fam(S)/U(S) (estimate)
  vdc         DcPolicy             deferred-conflict bound V_dc (<= V*); how="eff" gives lpx * V_dc(S)/U(S)
  vdcfast     FastDcPolicy         same values as DcPolicy, conflict DP compiled with numba
  static      StaticPolicy         static commitment penalty clipped to [cluster, U]; coverage_pick_idx
  ccov        ConflictCovPolicy    cov with a factor lam per conflicting pick
  covroutes   CovRoutesPolicy      cov's routes valued exactly (u16 / lpx16)
  shortlpx    ShortLpxPolicy       lpx restricted to the short routes
  deep        DeepPolicy           depth-k expectimax rollout (k > 2)
  simpen      SimPenaltyPolicy     U minus a simulated base-policy commitment charge
  recomb      (pools)              recombine pool halves into new valid pairs

Prototypes: none is used by the main code. Experiment drivers and analysis
scripts are in experiments/<study>/; run them from the repository root with
PYTHONPATH=. so that unheralded, value_rollout and value_rollout_study import.
"""
