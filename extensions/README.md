# Extensions

These source excerpts cover the payment, caching and evaluation routines we use alongside PRIME's core protocol.

**Payment and repeated requests.** `payment_reserve.py` computes reserves from randomized reports when the selected workers' true costs are uncertain. `window_cache.py` binds a worker's recruitment and inference releases to a sensing window so later requests can reuse them. `wire_authentication.py` shows how sender records are bound to a message during delivery.

**Reconstruction.** `cohort_prior.py` adjusts the strength of the public prior for the number of workers available. `component_controls.py` exposes the individual terms in the reconstruction objective, and `normal_equations.py` separates their contributions to estimation error.

**Comparing outputs.** `common_domain.py` scores predictions on common task and holdout cells so decoders can be compared on the same observations. `recovery_metrics.py` contains identification and discrimination scores. `paired_summary.py` groups measurements by date and computes block intervals.
