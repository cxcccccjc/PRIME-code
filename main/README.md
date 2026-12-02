# Core code and experiments

The protocol example follows one sensing window from worker recruitment to the requester's first local query. It starts with a common cell ordering and generates its own visits, prices and measurements.

```sh
python -m main.scripts.run_protocol
```

The default selector uses joint randomized response for visits and prices. To try the Gaussian-selection replay with public contracts, add `--selection gaussian`. Both examples go on to build a private field estimate, encrypt the coefficient packet and read it on the requester’s side. [Protocol example](scripts/run_protocol.py) · [Recruitment](prime/recruitment.py) · [Joint randomized response](prime/rr.py) · [One-shot decoder](prime/decoder.py) · [Packet delivery](prime/delivery.py)

## Field reconstruction

To compare estimators on a local field dataset, run either command from the repository root.

```sh
python -m main.scripts.run_field_comparison --dataset TaxiBJ --input path/to/BJ14_M32x32_T30_InOut.h5
python -m main.scripts.run_field_comparison --dataset METR-LA --input path/to/metr-la.h5
```

The defaults are inference condition 4 and 20% withholding. Use `--methods PRIME Iterative-LDP` to compare the one-shot and iterative decoders on the same observations. Use `--epsilon` and `--missing` to select another condition. The output gives error on hidden cells and on the full field. For the methods with offline replacement, it also shows what happens when the evaluator restores the observed readings. That step changes the all-cell score and leaves the held-out readings untouched. [Field comparison](scripts/run_field_comparison.py) · [Comparator implementations](prime/comparators.py)

The component experiment compares the full estimator with five controls. They use a fixed public clipping bound, a simpler privacy conversion, a decoder without aggregate-scale calibration, public history alone, or a noise-free report. The first row gives PRIME’s absolute hidden-cell RMSE. Each following row gives the control’s RMSE minus PRIME’s, averaged across the four withholding rates.

```sh
python -m main.scripts.table_ix
python -m main.scripts.run_table_ix --taxibj path/to/BJ14_M32x32_T30_InOut.h5 --metr-la path/to/metr-la.h5
```

The first command calculates the table from the included summaries. The second repeats the estimation from field inputs. [Component experiment](scripts/run_table_ix.py)

## Coverage, cost and repeated queries

The recruitment comparisons measure coverage under changes in the candidate pool, task pattern, grid, location privacy, budget and cost distribution. The price-channel experiments report ranking error and coverage at a budget of 500, then count true-cost overruns at a budget of 200. Timing, uplink and local-query plots use the recorded benchmark measurements. [Recruitment and price measurements](data/) · [Numerical summaries](scripts/main_tables.py) · [Measurement plots](scripts/plot_main.py)

```sh
python -m main.scripts.main_tables
python -m main.scripts.plot_main
python -m main.scripts.plot_figure_09
python -m main.scripts.plot_figure_09 --overview --output build/field-recovery.png
```

Plots are written to `build/` by default. The full reconstruction plot shows all-cell and hidden-cell RMSE across withholding rates. The overview selects the two 20% hidden-cell panels and three private estimators.

To examine the effect of a corrupted report, run `python -m main.scripts.check_aggregation`. The six-worker case averages the projected reports. At 100 workers the coordinatewise trim removes ten values from each tail. The example reports the resulting displacement and the corresponding bound. [Aggregation example](scripts/check_aggregation.py)

## Data and local inputs

- **TaxiBJ** supplies the inflow channel of `BJ14_M32x32_T30_InOut.h5` on a 32 × 32 grid. [Authors’ paper and data page](https://www.microsoft.com/en-us/research/publication/deep-spatio-temporal-residual-networks-for-citywide-crowd-flows-prediction/)
- **METR-LA** supplies `metr-la.h5`. The loader forms hourly speed fields across 207 sensors and treats zero readings as missing. [DCRNN project and data instructions](https://github.com/liyaguang/DCRNN)
- **T-Drive and SUMO** supply the recorded and simulated acquisition settings for the recruitment comparisons. [T-Drive data page](https://www.microsoft.com/en-us/research/publication/t-drive-trajectory-data-sample/) · [Eclipse SUMO](https://github.com/eclipse-sumo/sumo)

To supply a case to `run_protocol`, pass `--input` and a local NPZ containing `visits` and `costs` (workers × aligned cells, per-visit costs in [1, 2]), `task` (a Boolean cell mask), historical route lengths in `cardinalities`, a normalized field in `raw`, and the public model inputs `mu`, `basis`, `variance`, `A0` and `clips`. The two entries of `clips` are the coverage and residual clipping radii. The Gaussian replay also takes one public payment per candidate in `contracts`.

The delivery code can use OpenSSL 3 for Paillier modular exponentiation. Set `PRIME_LIBCRYPTO` to your installed library path if needed. The portable backend uses the same wire format.
