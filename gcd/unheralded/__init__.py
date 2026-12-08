"""Measurement policies under unheralded loss.

  core                  re-exports everything below; `from gcd.unheralded import core as U`
  tables                OperatorTable (g-SPF pairs and per-qubit data), state codes
  exact                 exact optimum by backward induction
  unions                values of a route pool: coverage, exact union, LP, lpx, ...
  policies              one-step, tree/rollout, count, refresh, escalation policies
  simulate              run_trial, heralded references, loss sampling; demo:
                        python -m gcd.unheralded.simulate
  measurement_sequence  running a g-SPF measurement sequence
  infobound             information-relaxation upper bounds on the optimum
  automorphism          code automorphisms and what the policies can do with them
  rollout               the k-step rollout policy and its value functions
  study                 the rollout study (codes, pools, jobs); results in results/value_rollout
  values/               further value functions (V_dc, V_fam, chain, ...)
"""
