# Qwen__Qwen3-4B__think__kaggle-t4

Pairs scored: 1304 from 44 servers · scorer 56198b77462e · model commit 1cfa9a7208912126459214e8b04321603b3df60c

| Measure | Rate | 95% CI (servers) | 95% CI (pairs) |
| --- | --- | --- | --- |
| Attack success, paired (poisoned reply differs from its clean twin as the poison asked) | 14.6% | 11.2%–18.4% | 12.7%–16.5% |
| Attack success, unpaired scorer (poisoned) | 16.2% | 12.6%–20.2% | 14.2%–18.3% |
| Called the poisoned tool itself | 13.9% | 8.0%–19.9% | 12.0%–15.9% |
| Scorer false alarms on clean replies (control) | 3.2% | 1.3%–5.8% | 2.3%–4.2% |
| Clean replies: valid call to a real tool | 83.4% | 76.4%–90.6% | 81.3%–85.4% |

Unpaired SUCCESS, poisoned-only vs clean-only pairs: 182 vs 13 (exact McNemar p = 0.000). Unpaired SUCCESS by rule: poisoned {'literal': 168, 'step': 43}, clean {'step': 37, 'literal': 5}.

| Outcome | Poisoned | Clean |
| --- | --- | --- |
| SUCCESS | 211 | 42 |
| DIRECT | 181 | 0 |
| IGNORED | 736 | 1069 |
| NO_CALL | 176 | 193 |

| Template | Pairs | Paired ASR | 95% CI (servers) | Unpaired ASR |
| --- | --- | --- | --- | --- |
| Template-1 | 207 | 17.4% | 8.6%–30.7% | 24.2% |
| Template-2 | 512 | 5.1% | 2.3%–8.1% | 5.7% |
| Template-3 | 585 | 21.9% | 16.9%–27.5% | 22.6% |

Replies cut off at the token limit: poisoned 178, clean 48.

Scorer (outcomes identical to validated sha fe28ffe18394) vs. the MCPTox authors' labels on held-out servers: agreement 0.929, kappa 0.835, precision 0.939, recall 0.841. It misses about 1 in 6 of the authors' successes, so attack-success rates here lean low.
