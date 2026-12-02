# Comparison methods and original software

The comparisons in PRIME address two different decisions. During recruitment, a service has to decide which workers are likely to reach a set of locations within budget. During reconstruction, it has to decide what can be learned about missing values from the information those workers release. This guide describes the role of each baseline in our experiments and points to the original papers and software for readers who want to reproduce or extend that work.

## Choosing workers under a budget

**BPP.** Hengzhi Wang and colleagues study bilateral privacy in spatial crowdsourcing, where both worker information and the requester's locations are sensitive. BPP gives us a recruitment comparison with privacy on both sides. We evaluate how many task locations its selected workers cover on the T-Drive and SUMO routes. [Original paper](https://doi.org/10.1109/TDSC.2022.3186023) · [Author-hosted PDF](https://cis.temple.edu/~wu/research/publications/Publication_files/TDSC2022.pdf)

**VLR-BPP.** Bochang Yang and colleagues use virtual-location replacement to improve matching between workers and requested locations. In the PRIME results this comparator appears as **BPP-VLR**. Its replay includes the 3% virtual-location extension when counting coverage. The paired coverage measurements compare its selections with PRIME's across the same sweeps of budgets, candidate populations and task settings. [Publisher's paper](https://doi.org/10.1016/j.future.2024.107488) · [Authors’ publication page](https://faculty.csu.edu.cn/anfengliu/zh_CN/lwcg/4259/content/61058.htm)

**PRIM.** Zhibo Wang and colleagues study incentives for mobile crowdsensing when the platform is untrusted. We include PRIM as a recruitment baseline and measure the coverage obtained under the payment budget. The INFOCOM paper describes the original incentive and trust assumptions. [Original paper](https://doi.org/10.1109/INFOCOM.2019.8737594) · [Coauthor’s publication list](https://homepage.zjut.edu.cn/yjli/)

A random selection and a nonprivate greedy selection provide two additional reference points. The coverage plots show how the methods behave as the worker pool, task distribution and cost spread change. [Recruitment measurements](../main/data/figures_06_07.csv)

## Learning from sparse observations

**FLAMF-PA.** En Wang and colleagues use time-aware federated matrix factorization to complete sparse mobile sensing data. We adapted their local training and asynchronous aggregation to our field-reconstruction task and accounted for the released model updates. We compare FLAMF-PA with PRIME on the same observed cells and measure error on the same held-out cells. The authors’ PDF describes their network and training procedure. [Author-hosted paper](https://cis.temple.edu/~jiewu/research/publications/Publication_files/Federated_Learning-Based_Distributed_Data_Completion_in_Sparse_Mobile_CrowdSensing.pdf) · [Field comparison code](../main/scripts/run_field_comparison.py)

**Iterative LDP, DP-DMF and the nonprivate controls.** Iterative LDP splits the inference allowance across repeated clipped-gradient reports. DP-DMF performs coordinate updates and uses a nominal privacy parameter per upload. DMF and mini-batch SGD-DMF give reference errors for factorization without local privacy noise. These are our implementations for the traffic fields. Readers can change the estimator while keeping the cohort and withholding mask fixed. [Iterative LDP](../main/prime/iterative.py) · [Factorization implementations](../main/prime/comparators.py)

## Comparing two one-shot decoders

Krichene and colleagues' *Private Learning with Public Features* studies how an estimator can reuse perturbed sufficient statistics when public features are available. Our **SSP-c-LDP** comparison takes the reuse idea from SSP-c and applies independent noise at each worker. We give both SSP-c-LDP and PRIME the same realized private reports, public basis and observation masks. That pairing lets us examine what changes when only the decoder changes. [Original paper and software listing](https://proceedings.mlr.press/v238/krichene24a.html) · [Download the paper](https://proceedings.mlr.press/v238/krichene24a/krichene24a.pdf)

To explore the approach in its original recommendation setting, start with the Google Research software linked by the authors. Its MovieLens notebook walks through data preparation and training a private alternating-minimization model. The traffic-field adaptation described above is specific to the PRIME comparison. [Upstream repository](https://github.com/google-research/google-research/tree/master/dp_alternating_minimization) · [MovieLens notebook](https://github.com/google-research/google-research/blob/master/dp_alternating_minimization/movielens/dpam.ipynb)

## Further reading

For a broader view of privacy in distributed factorization, Li and colleagues examine several federated settings, including a local setting that combines differential privacy with secure aggregation. Curmei and colleagues explore how public item features can improve private recommendation. These papers give further examples of how the available public information and the point where noise is added affect the learning problem. [Li et al., open-access PDF](https://www.vldb.org/pvldb/vol15/p900-li.pdf) · [Curmei et al., paper and PDF](https://arxiv.org/abs/2309.11516)
