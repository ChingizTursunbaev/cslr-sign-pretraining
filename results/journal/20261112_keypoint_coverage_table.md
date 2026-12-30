| target (valid share, conf >= 0.5) | how2sign | hand-visible Kinetics (port) |
|---|---|---|
| hand keypoints, right | 0.177 | 0.151 |
| hand keypoints, left | 0.246 | 0.119 |
| hand angles, right | 0.319 | 0.338 |
| hand angles, left | 0.402 | 0.319 |
| fingertip distances, right | 0.270 | 0.286 |
| fingertip distances, left | 0.342 | 0.279 |
| hand-interaction distances | 0.268 | 0.221 |
| activity (both hands) | 0.627 | 0.570 |
| body keypoints | 0.605 | 0.530 |
| body angles | 0.770 | 0.576 |

| per frame (conf >= 0.5) | how2sign | hand-visible Kinetics (port) |
|---|---|---|
| both shoulders valid | 0.989 | 0.929 |
| right hand >= 11/21 valid | 0.509 | 0.554 |
| left hand >= 11/21 valid | 0.605 | 0.530 |
| either hand >= 11/21 valid | 0.761 | 0.808 |
| screening rule (shoulders and a hand) | 0.752 | 0.770 |
| body keypoints masked (0-18) | 0.139 | 0.308 |
| right hand keypoints masked | 0.548 | 0.529 |
| left hand keypoints masked | 0.472 | 0.548 |

Coverage condition (prereg section 2): hand-visible Kinetics (port) / how2sign per hand target, pass if >= 0.8:

- rh_kpt: 0.85 ok
- lh_kpt: 0.48 BELOW 0.8
- rh_ang: 1.06 ok
- lh_ang: 0.79 BELOW 0.8
- rh_dist: 1.06 ok
- lh_dist: 0.82 ok
- body_dist: 0.82 ok
- act: 0.91 ok

**Coverage condition: NOT met**
