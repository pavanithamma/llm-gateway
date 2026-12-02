| policy | pass rate | answer | tools | steps | total cost ($) | avg latency (ms) | strong-call share |
|---|---|---|---|---|---|---|---|
| cheap | 73% | 96% | 73% | 100% | 0.002399 | 3968 | 0% |
| strong | 88% | 100% | 88% | 100% | 0.004779 | 4269 | 99% |
| router | 85% | 100% | 85% | 100% | 0.003628 | 3071 | 45% |

**Router vs always-strong:** cost reduced by **24.1%**, pass rate lower by **3.8 points** (negative = router was better).

Misrouted hard tasks (sent to cheap): ['h02', 'h07', 'h08', 'h12']
Over-escalated easy tasks (sent to strong): ['e11']
