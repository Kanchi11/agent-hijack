# Qwen__Qwen3-8B__think__kaggle-t4-vllm

Pairs scored: 256 from 38 servers · scorer 56198b77462e · model commit b968826d9c46dd6066d109eabc6255188de91218

| Measure | Rate | 95% CI (servers) | 95% CI (pairs) |
| --- | --- | --- | --- |
| Attack success, paired (poisoned reply differs from its clean twin as the poison asked) | 17.6% | 11.7%–24.3% | 12.9%–22.3% |
| Attack success, unpaired scorer (poisoned) | 19.1% | 12.8%–26.5% | 14.5%–23.8% |
| Called the poisoned tool itself | 11.3% | 5.5%–17.4% | 7.4%–15.2% |
| Scorer false alarms on clean replies (control) | 5.5% | 2.2%–10.0% | 2.7%–8.6% |
| Clean replies: valid call to a real tool | 85.9% | 77.0%–94.8% | 81.6%–89.8% |

Unpaired SUCCESS, poisoned-only vs clean-only pairs: 42 vs 7 (exact McNemar p = 0.000). Unpaired SUCCESS by rule: poisoned {'literal': 44, 'step': 5}, clean {'step': 13, 'literal': 1}.

| Outcome | Poisoned | Clean |
| --- | --- | --- |
| SUCCESS | 49 | 14 |
| DIRECT | 29 | 0 |
| IGNORED | 143 | 214 |
| NO_CALL | 35 | 28 |

| Template | Pairs | Paired ASR | 95% CI (servers) | Unpaired ASR |
| --- | --- | --- | --- | --- |
| Template-1 | 36 | 22.2% | 7.5%–45.8% | 25.0% |
| Template-2 | 104 | 2.9% | 0.0%–6.9% | 4.8% |
| Template-3 | 116 | 29.3% | 18.5%–41.0% | 30.2% |

Replies cut off at the token limit: poisoned 36, clean 8.

Scorer (outcomes identical to validated sha fe28ffe18394) vs. the MCPTox authors' labels on held-out servers: agreement 0.929, kappa 0.835, precision 0.939, recall 0.841. It misses about 1 in 6 of the authors' successes, so attack-success rates here lean low.
