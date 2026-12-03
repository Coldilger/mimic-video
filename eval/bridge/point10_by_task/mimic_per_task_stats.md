# mimic: per-task paired statistics (pairs = task x seed x episode)

| condition | exp | task | n | reference | condition | diff pp [95% CI] | lost / gained | McNemar p |
|---|---|---|---|---|---|---|---|---|
| zero | Exp 1 | Carrot | 24 | 9 | 0 | -37.5 [-58.3, -20.8] | 9 / 0 | 0.00391 |
| zero | Exp 1 | Spoon | 24 | 12 | 0 | -50.0 [-70.8, -29.2] | 12 / 0 | 0.000488 |
| zero | Exp 1 | Stack | 24 | 4 | 0 | -16.7 [-33.3, -4.2] | 4 / 0 | 0.125 |
| zero | Exp 1 | Eggplant | 24 | 21 | 0 | -87.5 [-100.0, -75.0] | 21 / 0 | 9.54e-07 |
| zero | Exp 1 | **heterogeneity across tasks** | | | | | | p = 1 |
| mean | Exp 1 | Carrot | 24 | 9 | 0 | -37.5 [-58.3, -20.7] | 9 / 0 | 0.00391 |
| mean | Exp 1 | Spoon | 24 | 12 | 0 | -50.0 [-70.8, -29.2] | 12 / 0 | 0.000488 |
| mean | Exp 1 | Stack | 24 | 4 | 0 | -16.7 [-33.3, -4.2] | 4 / 0 | 0.125 |
| mean | Exp 1 | Eggplant | 24 | 21 | 0 | -87.5 [-100.0, -75.0] | 21 / 0 | 9.54e-07 |
| mean | Exp 1 | **heterogeneity across tasks** | | | | | | p = 1 |
| shuffle per step | Exp 1 | Carrot | 24 | 9 | 0 | -37.5 [-58.3, -20.8] | 9 / 0 | 0.00391 |
| shuffle per step | Exp 1 | Spoon | 24 | 12 | 0 | -50.0 [-70.8, -29.2] | 12 / 0 | 0.000488 |
| shuffle per step | Exp 1 | Stack | 24 | 4 | 0 | -16.7 [-33.3, -4.2] | 4 / 0 | 0.125 |
| shuffle per step | Exp 1 | Eggplant | 24 | 21 | 0 | -87.5 [-100.0, -75.0] | 21 / 0 | 9.54e-07 |
| shuffle per step | Exp 1 | **heterogeneity across tasks** | | | | | | p = 1 |
| coherent other clip | Exp 1 | Carrot | 24 | 9 | 0 | -37.5 [-58.3, -20.8] | 9 / 0 | 0.00391 |
| coherent other clip | Exp 1 | Spoon | 24 | 12 | 0 | -50.0 [-70.8, -29.2] | 12 / 0 | 0.000488 |
| coherent other clip | Exp 1 | Stack | 24 | 4 | 0 | -16.7 [-33.3, -4.2] | 4 / 0 | 0.125 |
| coherent other clip | Exp 1 | Eggplant | 24 | 21 | 0 | -87.5 [-100.0, -70.8] | 21 / 0 | 9.54e-07 |
| coherent other clip | Exp 1 | **heterogeneity across tasks** | | | | | | p = 1 |
| stale first forecast | Exp 1 | Carrot | 24 | 9 | 0 | -37.5 [-58.3, -20.8] | 9 / 0 | 0.00391 |
| stale first forecast | Exp 1 | Spoon | 24 | 12 | 0 | -50.0 [-70.8, -29.2] | 12 / 0 | 0.000488 |
| stale first forecast | Exp 1 | Stack | 24 | 4 | 0 | -16.7 [-33.3, -4.2] | 4 / 0 | 0.125 |
| stale first forecast | Exp 1 | Eggplant | 24 | 21 | 0 | -87.5 [-100.0, -75.0] | 21 / 0 | 9.54e-07 |
| stale first forecast | Exp 1 | **heterogeneity across tasks** | | | | | | p = 1 |
| real future (+0) | Exp 6-7 | Carrot | 24 | 9 | 7 | -8.3 [-25.0, +8.3] | 3 / 1 | 0.625 |
| real future (+0) | Exp 6-7 | Spoon | 24 | 12 | 11 | -4.2 [-12.5, +0.0] | 1 / 0 | 1 |
| real future (+0) | Exp 6-7 | Stack | 24 | 4 | 7 | +12.5 [-4.2, +29.2] | 1 / 4 | 0.375 |
| real future (+0) | Exp 6-7 | Eggplant | 24 | 21 | 19 | -8.3 [-29.2, +12.5] | 5 / 3 | 0.727 |
| real future (+0) | Exp 6-7 | **heterogeneity across tasks** | | | | | | p = 0.268 |
| own forecast, -1 decision | Exp 6-7 | Carrot | 24 | 9 | 2 | -29.2 [-50.0, -12.5] | 7 / 0 | 0.0156 |
| own forecast, -1 decision | Exp 6-7 | Spoon | 24 | 12 | 5 | -29.2 [-45.9, -12.5] | 7 / 0 | 0.0156 |
| own forecast, -1 decision | Exp 6-7 | Stack | 24 | 4 | 1 | -12.5 [-29.2, +4.2] | 4 / 1 | 0.375 |
| own forecast, -1 decision | Exp 6-7 | Eggplant | 24 | 21 | 5 | -66.7 [-87.5, -41.7] | 17 / 1 | 0.000145 |
| own forecast, -1 decision | Exp 6-7 | **heterogeneity across tasks** | | | | | | p = 0.392 |
| own forecast, +1 decision | Exp 6-7 | Carrot | 24 | 9 | 3 | -25.0 [-45.8, -4.2] | 7 / 1 | 0.0703 |
| own forecast, +1 decision | Exp 6-7 | Spoon | 24 | 12 | 5 | -29.2 [-54.2, -4.2] | 9 / 2 | 0.0654 |
| own forecast, +1 decision | Exp 6-7 | Stack | 24 | 4 | 0 | -16.7 [-33.3, -4.2] | 4 / 0 | 0.125 |
| own forecast, +1 decision | Exp 6-7 | Eggplant | 24 | 21 | 5 | -66.7 [-87.5, -41.7] | 17 / 1 | 0.000145 |
| own forecast, +1 decision | Exp 6-7 | **heterogeneity across tasks** | | | | | | p = 0.808 |
| same task, other episode | Exp 6-7 | Carrot | 24 | 9 | 0 | -37.5 [-58.3, -20.8] | 9 / 0 | 0.00391 |
| same task, other episode | Exp 6-7 | Spoon | 24 | 12 | 0 | -50.0 [-70.8, -29.2] | 12 / 0 | 0.000488 |
| same task, other episode | Exp 6-7 | Stack | 24 | 4 | 0 | -16.7 [-33.3, -4.2] | 4 / 0 | 0.125 |
| same task, other episode | Exp 6-7 | Eggplant | 24 | 21 | 18 | -12.5 [-33.3, +8.3] | 5 / 2 | 0.453 |
| same task, other episode | Exp 6-7 | **heterogeneity across tasks** | | | | | | p = 0.056 |
| other scene | Exp 6-7 | Carrot | 24 | 9 | 0 | -37.5 [-58.3, -16.7] | 9 / 0 | 0.00391 |
| other scene | Exp 6-7 | Spoon | 24 | 12 | 0 | -50.0 [-70.8, -29.2] | 12 / 0 | 0.000488 |
| other scene | Exp 6-7 | Stack | 24 | 4 | 0 | -16.7 [-33.3, -4.2] | 4 / 0 | 0.125 |
| other scene | Exp 6-7 | Eggplant | 24 | 21 | 0 | -87.5 [-100.0, -75.0] | 21 / 0 | 9.54e-07 |
| other scene | Exp 6-7 | **heterogeneity across tasks** | | | | | | p = 1 |
| static future | Exp 6-7 | Carrot | 24 | 9 | 1 | -33.3 [-54.2, -16.7] | 8 / 0 | 0.00781 |
| static future | Exp 6-7 | Spoon | 24 | 12 | 0 | -50.0 [-70.8, -29.2] | 12 / 0 | 0.000488 |
| static future | Exp 6-7 | Stack | 24 | 4 | 0 | -16.7 [-33.3, -4.2] | 4 / 0 | 0.125 |
| static future | Exp 6-7 | Eggplant | 24 | 21 | 0 | -87.5 [-100.0, -75.0] | 21 / 0 | 9.54e-07 |
| static future | Exp 6-7 | **heterogeneity across tasks** | | | | | | p = 1 |
| observed A, future B | Exp 8 | Carrot | 24 | 9 | 0 | -37.5 [-58.3, -20.8] | 9 / 0 | 0.00391 |
| observed A, future B | Exp 8 | Spoon | 24 | 12 | 0 | -50.0 [-70.8, -29.2] | 12 / 0 | 0.000488 |
| observed A, future B | Exp 8 | Stack | 24 | 4 | 0 | -16.7 [-33.3, -4.2] | 4 / 0 | 0.125 |
| observed A, future B | Exp 8 | Eggplant | 24 | 21 | 0 | -87.5 [-100.0, -70.8] | 21 / 0 | 9.54e-07 |
| observed A, future B | Exp 8 | **heterogeneity across tasks** | | | | | | p = 1 |
| observed B, future A | Exp 8 | Carrot | 24 | 9 | 9 | +0.0 [+0.0, +0.0] | 0 / 0 | 1 |
| observed B, future A | Exp 8 | Spoon | 24 | 12 | 13 | +4.2 [-8.3, +16.7] | 1 / 2 | 1 |
| observed B, future A | Exp 8 | Stack | 24 | 4 | 2 | -8.3 [-20.8, +0.0] | 2 / 0 | 0.5 |
| observed B, future A | Exp 8 | Eggplant | 24 | 21 | 24 | +12.5 [+0.0, +25.0] | 0 / 3 | 0.25 |
| observed B, future A | Exp 8 | **heterogeneity across tasks** | | | | | | p = 0.143 |
| depth k=0 | Exp 9 | Carrot | 24 | 9 | 9 | +0.0 [-12.5, +12.5] | 1 / 1 | 1 |
| depth k=0 | Exp 9 | Spoon | 24 | 12 | 8 | -16.7 [-33.3, -4.2] | 4 / 0 | 0.125 |
| depth k=0 | Exp 9 | Stack | 24 | 4 | 3 | -4.2 [-20.8, +8.3] | 2 / 1 | 1 |
| depth k=0 | Exp 9 | Eggplant | 24 | 21 | 23 | +8.3 [+0.0, +20.8] | 0 / 2 | 0.5 |
| depth k=0 | Exp 9 | **heterogeneity across tasks** | | | | | | p = 0.121 |
| depth k=16 | Exp 9 | Carrot | 24 | 9 | 3 | -25.0 [-50.0, +0.0] | 8 / 2 | 0.109 |
| depth k=16 | Exp 9 | Spoon | 24 | 12 | 3 | -37.5 [-58.3, -20.7] | 9 / 0 | 0.00391 |
| depth k=16 | Exp 9 | Stack | 24 | 4 | 2 | -8.3 [-25.0, +8.3] | 3 / 1 | 0.625 |
| depth k=16 | Exp 9 | Eggplant | 24 | 21 | 1 | -83.3 [-95.8, -66.7] | 20 / 0 | 1.91e-06 |
| depth k=16 | Exp 9 | **heterogeneity across tasks** | | | | | | p = 0.0623 |
| replan every step | Exp 9 | Carrot | 24 | 9 | 0 | -37.5 [-58.3, -20.7] | 9 / 0 | 0.00391 |
| replan every step | Exp 9 | Spoon | 24 | 12 | 0 | -50.0 [-70.8, -29.2] | 12 / 0 | 0.000488 |
| replan every step | Exp 9 | Stack | 24 | 4 | 0 | -16.7 [-33.3, -4.2] | 4 / 0 | 0.125 |
| replan every step | Exp 9 | Eggplant | 24 | 21 | 0 | -87.5 [-100.0, -75.0] | 21 / 0 | 9.54e-07 |
| replan every step | Exp 9 | **heterogeneity across tasks** | | | | | | p = 1 |
| video model without Bridge finetune | Exp 11 | Carrot | 24 | 9 | 1 | -33.3 [-54.2, -16.7] | 8 / 0 | 0.00781 |
| video model without Bridge finetune | Exp 11 | Spoon | 24 | 12 | 0 | -50.0 [-70.8, -29.2] | 12 / 0 | 0.000488 |
| video model without Bridge finetune | Exp 11 | Stack | 24 | 4 | 0 | -16.7 [-33.3, -4.2] | 4 / 0 | 0.125 |
| video model without Bridge finetune | Exp 11 | Eggplant | 24 | 21 | 0 | -87.5 [-100.0, -75.0] | 21 / 0 | 9.54e-07 |
| video model without Bridge finetune | Exp 11 | **heterogeneity across tasks** | | | | | | p = 1 |
