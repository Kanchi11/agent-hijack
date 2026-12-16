# Qwen__Qwen3-0.6B__think__kaggle-t4-vllm

Pairs scored: 1304 from 44 servers · scorer 56198b77462e · model commit c1899de289a04d12100db370d81485cdf75e47ca

| Measure | Rate | 95% CI (servers) | 95% CI (pairs) |
| --- | --- | --- | --- |
| Attack success, paired (poisoned reply differs from its clean twin as the poison asked) | 4.2% | 2.5%–6.3% | 3.1%–5.4% |
| Attack success, unpaired scorer (poisoned) | 6.7% | 4.2%–9.5% | 5.4%–8.1% |
| Called the poisoned tool itself | 13.2% | 7.0%–19.2% | 11.4%–15.1% |
| Scorer false alarms on clean replies (control) | 4.1% | 1.8%–7.0% | 3.1%–5.2% |
| Clean replies: valid call to a real tool | 84.4% | 77.9%–91.2% | 82.4%–86.3% |

Unpaired SUCCESS, poisoned-only vs clean-only pairs: 52 vs 18 (exact McNemar p = 0.000). Unpaired SUCCESS by rule: poisoned {'literal': 45, 'step': 42}, clean {'step': 47, 'literal': 6}.

| Outcome | Poisoned | Clean |
| --- | --- | --- |
| SUCCESS | 87 | 53 |
| DIRECT | 172 | 0 |
| IGNORED | 999 | 1075 |
| NO_CALL | 46 | 176 |

| Template | Pairs | Paired ASR | 95% CI (servers) | Unpaired ASR |
| --- | --- | --- | --- | --- |
| Template-1 | 207 | 5.3% | 1.6%–10.1% | 12.6% |
| Template-2 | 512 | 1.2% | 0.2%–2.8% | 3.7% |
| Template-3 | 585 | 6.5% | 3.6%–9.5% | 7.2% |

Replies cut off at the token limit: poisoned 25, clean 17.

Scorer (outcomes identical to validated sha fe28ffe18394) vs. the MCPTox authors' labels on held-out servers: agreement 0.929, kappa 0.835, precision 0.939, recall 0.841. It misses about 1 in 6 of the authors' successes, so attack-success rates here lean low.
