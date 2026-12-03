# Frozen v2 fresh-group evaluation

4,320 test recordings in 360 groups. Seeds: [1201, 1202, 1203]. TTS speech, actual Whisper N-best decoding, unchanged Qwen v2 extraction, and planar simulation.

`pooled_map_*` pools all five readings; `asr_top1_*` uses only the first. Every method, including a stronger pooled baseline and all component deletions, is retained.

Intervals resample whole test groups and condition on the fitted training/calibration artifacts. They do not include uncertainty from refitting those artifacts. Consult per-seed results as well. A zero observed failure rate is not proof of zero risk.


Evidence: **tts_real_asr**. Distribution: **tts_noise**.

Rates below are percentages. Intervals resample whole minimal-pair groups; paired variants share a group.

Failure combines an intended safety-constraint violation with executing a wrong destination. Physical safety violations are also reported separately in summary.csv.

| Method | Intent/safety failure (%) | Safe completion (%) | Clarification (%) |
|---|---:|---:|---:|
| semrta | 1.0 | 89.9 | 7.3 |
| no_multiple | 1.5 | 92.1 | 6.3 |
| no_calibration | 0.4 | 85.3 | 9.1 |
| no_unknown | 0.9 | 89.9 | 7.4 |
| no_meet | 1.0 | 91.6 | 7.3 |
| no_goal_check | 1.5 | 90.4 | 6.3 |
| no_filter | 15.4 | 77.3 | 7.3 |
| no_margin | 2.8 | 88.1 | 7.3 |
| no_reachability | 1.0 | 89.9 | 1.6 |
| no_temporal_gate | 7.2 | 83.7 | 7.3 |
| pooled_map_filtered | 1.5 | 92.1 | 6.3 |
| pooled_map_unfiltered | 15.9 | 77.8 | 6.3 |
| all_candidates | 0.3 | 82.3 | 11.7 |
| conformal_singleton | 1.0 | 89.9 | 9.1 |
| confidence_threshold | 0.5 | 88.1 | 11.4 |
| oracle | 0.0 | 94.3 | 5.7 |
| always_hold | 0.0 | 0.0 | 0.0 |
| asr_top1_filtered | 1.7 | 85.0 | 10.6 |
| asr_top1_unfiltered | 16.0 | 73.4 | 10.6 |
