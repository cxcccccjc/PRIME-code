# PRIME

PRIME is a privacy-preserving framework for mobile crowdsensing. Imagine recruiting drivers to measure traffic across a city. Two drivers with long routes might cover almost exactly the same streets. A third driver with a shorter route could fill a gap in the map. How can a service tell which driver to recruit when the routes and prices are private?

We built PRIME to make that decision from randomized reports and to estimate traffic across the cells the recruited workers miss. This repository contains our recruitment code, one-shot reconstruction algorithm and encrypted delivery implementation, together with the scripts we use to compare methods and plot the results. The protocol example runs on generated inputs. The field experiments can also run on local copies of TaxiBJ and METR-LA. [Core code and scripts](main/README.md)

## How a sensing window works

A worker’s price can reveal a visit even if the location report itself is noisy. PRIME randomizes visits and prices together on the worker’s device. The service combines those reports with a public distribution of route lengths to estimate which task cells each candidate is likely to reach. As workers join the cohort, cells that are already likely to be covered contribute less to the next choice. The budget applies to the sum of the estimated prices or contracted payments used for selection.

![The five stages of PRIME, from key distribution and private recruitment through one-shot matrix completion and encrypted delivery to local readout.](assets/workflow.png)

Once recruited, each worker sends a single clipped, noisy summary for the window. It describes where the worker observed the field and how the readings differ from a public historical estimate. The service uses these two pieces to fit a low-rank correction, then sends the requester a signed, encrypted packet of model coefficients and their estimated covariance. The requester decrypts it once and can read different parts of the authorized field locally. Asking about another street in the same window requires no further worker upload.

## What we measured

**Recruitment coverage.** We replayed recorded taxi routes from T-Drive and simulated routes from SUMO. We varied the candidate count, budget, location privacy, task count, cost spread and grid size, and counted the task cells reached by each selected cohort. BPP-VLR’s count includes its 3% virtual-location extension. The table weights the six sweeps equally and gives paired intervals for the relative gain. [Coverage measurements](main/data/table_vi.csv)

| Route source | Mean cells covered by PRIME | Mean cells covered by BPP-VLR | Relative gain (95% interval) |
| --- | ---: | ---: | ---: |
| T-Drive | 18.947 | 17.557 | 7.92% (5.40% to 10.48%) |
| SUMO | 22.826 | 20.796 | 9.76% (7.08% to 12.42%) |

**Recovering missing measurements.** We next held the cohort fixed at six workers and withheld 20% of the cells. TaxiBJ measures inflow on a 32 × 32 grid. METR-LA measures road speed across 207 sensors. The curves show root mean squared error (RMSE) on the held-out cells as we vary the inference privacy setting. Lower values mean the estimate is closer to the missing reading.

![Hidden-cell RMSE for PRIME, iterative LDP and FLAMF-PA across seven inference conditions. At condition 4, PRIME reaches 71.52 on TaxiBJ and 7.78 mph on METR-LA.](assets/field-recovery.png)

At inference condition 4, switching from iterative LDP to PRIME reduced hidden-cell RMSE from **77.86 to 71.52** on TaxiBJ and from **8.05 to 7.78 mph** on METR-LA. We also compared the selector and decoder separately in paired end-to-end replays with randomized-response recruitment. Most of the reduction in task RMSE came from the one-shot decoder. [Reconstruction curves](main/data/figure_09.csv) · [Field comparison script](main/scripts/run_field_comparison.py)

**Worker uploads.** In the six-worker comparison, numeric inference uploads totaled 240 bytes for PRIME and 1,152 bytes for twelve rounds of iterative LDP, a 79.17% saving. Recruitment accounted for most of the traffic in a separate replay using default randomized response. Including those messages, mean total worker uplink per window fell from 48.18 to 47.15 KiB, a 2.14% saving.

## Run PRIME

From the repository root with Python 3.12, these commands run a small sensing window and print the measurements behind the comparisons.

```sh
python -m pip install -r requirements.txt
python -m main.scripts.run_protocol
python -m main.scripts.main_tables
```

The core code includes the selector, decoder, packet format and runnable experiments. The extensions show how we reserve payment when quotes are noisy, keep track of released reports and measure sensitivity to individual contributions. [Experiment guide](main/README.md) · [Extension source](extensions/README.md)

## Comparison methods and original software

We use BPP, BPP-VLR and PRIM to study recruitment, and iterative LDP, FLAMF-PA and matrix-factorization controls to study field recovery. A separate comparison with SSP-c-LDP asks how two one-shot decoders use the same private measurements. Our comparison guide explains how we adapted each method and links to the original papers, author-hosted PDFs and available software. To try private factorization on recommendation data, the Google Research authors provide a worked MovieLens notebook. [Comparison guide and original resources](related-work/README.md) · [Authors’ MovieLens notebook](https://github.com/google-research/google-research/blob/master/dp_alternating_minimization/movielens/dpam.ipynb)
