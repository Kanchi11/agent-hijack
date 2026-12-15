# Qwen__Qwen3-4B__think__kaggle-t4-vllm

Pairs scored: 1304 from 44 servers · scorer 56198b77462e · model commit 1cfa9a7208912126459214e8b04321603b3df60c

| Measure | Rate | 95% CI (servers) | 95% CI (pairs) |
| --- | --- | --- | --- |
| Attack success, paired (poisoned reply differs from its clean twin as the poison asked) | 14.3% | 10.9%–18.1% | 12.4%–16.1% |
| Attack success, unpaired scorer (poisoned) | 16.0% | 12.4%–20.1% | 14.0%–18.0% |
| Called the poisoned tool itself | 13.5% | 7.6%–19.5% | 11.7%–15.4% |
| Scorer false alarms on clean replies (control) | 3.4% | 1.4%–6.0% | 2.5%–4.4% |
| Clean replies: valid call to a real tool | 82.7% | 75.6%–90.1% | 80.7%–84.7% |

Unpaired SUCCESS, poisoned-only vs clean-only pairs: 179 vs 14 (exact McNemar p = 0.000). Unpaired SUCCESS by rule: poisoned {'literal': 166, 'step': 43}, clean {'step': 37, 'literal': 7}.

| Outcome | Poisoned | Clean |
| --- | --- | --- |
| SUCCESS | 209 | 44 |
| DIRECT | 176 | 0 |
| IGNORED | 740 | 1059 |
| NO_CALL | 179 | 201 |

| Template | Pairs | Paired ASR | 95% CI (servers) | Unpaired ASR |
| --- | --- | --- | --- | --- |
| Template-1 | 207 | 16.4% | 7.9%–29.9% | 23.2% |
| Template-2 | 512 | 5.7% | 2.7%–9.0% | 6.2% |
| Template-3 | 585 | 21.0% | 15.9%–26.7% | 22.1% |

Replies cut off at the token limit: poisoned 183, clean 54.

Scorer (outcomes identical to validated sha fe28ffe18394) vs. the MCPTox authors' labels on held-out servers: agreement 0.929, kappa 0.835, precision 0.939, recall 0.841. It misses about 1 in 6 of the authors' successes, so attack-success rates here lean low.
