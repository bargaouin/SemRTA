# SemRTA

**Runtime Assurance for Destination Ambiguity in Spoken Robot Commands**  
Jimmy Le, Nourchene Bargaoui, and Tamer Nadeem · Virginia Commonwealth University

[Paper (PDF)](docs/SemRTA.pdf) · [Unity demo and scenario record (PDF)](docs/demo/SemRTA_Unity_Demo_Scenarios.pdf) · [Evaluation results](results/frozen_v2_fresh/aggregate/RESULTS.md) · [Study protocol](docs/FROZEN_V2_PROTOCOL.md)

A robot can follow a collision-free path to the wrong destination after mishearing a spoken command. SemRTA pools five Whisper transcripts into candidate task contracts. When the retained contracts agree on a goal and their motion constraints are compatible, the robot can proceed under the combined restrictions. A disagreement about the destination can trigger a hold and a clarification request.

## Results

The benchmark uses noisy synthesized commands, Whisper recognition, Qwen contract extraction, and closed-loop planar simulation. We compare 19 policies on the same 4,320 recordings from 360 held-out groups across three seeds.

| Policy | Wrong-destination executions | Safe completion | Asked for clarification |
| --- | ---: | ---: | ---: |
| SemRTA | 42 | 89.93% | 7.31% |
| Pooled MAP with the same motion filter | 65 | 92.08% | 6.30% |

Both policies had zero observed physical constraint violations in these simulations. SemRTA initiated motion toward a wrong destination 23 fewer times and completed 93 fewer tasks safely. The paired reduction in wrong-destination rate was 0.53 percentage points (95% group-bootstrap interval 0.32–0.76).

[Results by seed](results/frozen_v2_fresh/aggregate/by_seed.csv) · [Results by SNR](results/frozen_v2_fresh/aggregate/by_snr.csv) · [Paired differences](results/frozen_v2_fresh/aggregate/paired_deltas.csv)

## Virtual GoFa demonstration

![Unity scene with the retained station-D command and bay-4 prohibition displayed beside the virtual arm](docs/figures/unity-gofa.webp)

The Unity panel shows the recognized instruction and the retained destination and forbidden bay. The microphone demonstration used Vosk and a rule-based parser. Python planned the tool-point motion and Unity animated the virtual arm. The [scenario record](docs/demo/SemRTA_Unity_Demo_Scenarios.pdf) documents the observed avoidance, clarification, slowing, and waiting behavior and identifies which observations were captured.

[![Lab GoFa, Unity model, and schematic joint rotations](docs/figures/semrta_gofa_joint_motion.png)](docs/figures/semrta_gofa_joint_motion.pdf)

The two-joint sketch illustrates how joint rotation changes tool-center position. The lab photograph identifies the platform. The reported benchmark outcomes come from the planar simulator.

## Spoken parking example

[![Two candidate parking bays and a restricted region in the planar map](docs/figures/semrta_parking_geometry.png)](docs/figures/semrta_parking_geometry.pdf)

When the retained interpretations disagree between bays B and D, the system can hold and ask which bay the speaker intended.

[![Candidate paths in map coordinates with normalized time as the vertical axis](docs/figures/semrta_space_time.png)](docs/figures/semrta_space_time.pdf)

Height represents elapsed time. A stationary robot traces a vertical line while waiting. Both parking diagrams are application schematics.

## Code and study workflow

The implementation is in `src/semrta/`. The [study configuration](configs/frozen_v2_fresh.json) records the seeds, model revision, SNRs, and methods. The [study driver](scripts/run_frozen_v2_study.py) generates the inputs, runs inference and simulation, and aggregates the paired results. The compact result tables are included for direct inspection.

From the project root in the configured Python environment, run the workflow checks:

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest discover -s tests -p 'test_frozen_v2_study.py' -v
```

To launch the full evaluation on an Athena-compatible Slurm installation with the study dependencies and models available:

```bash
bash scripts/submit_frozen_v2_study.sh
```

The Slurm scripts specify the Athena partition, Python module, GPU request, and virtual environment. Adapt these settings for another cluster. The fresh run generates its own audio and per-recording outputs. The checked-in tables summarize the paper run.
