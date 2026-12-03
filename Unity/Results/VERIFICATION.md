# Verification record — 19 November 2026

This record separates backend execution from the first Unity Editor run, which remains to be done on your machine.

| Check | Observed result |
|---|---|
| Python unit and integration suite | **25 tests passed**, including the actual subprocess/file bridge, exceptional-input hold, clarification controls, contract validation, calibration isolation, planner/QP behavior and numerical IK |
| Replay benchmark | **28 episodes executed**: seven cases under four methods |
| Dropped NOT | SemRTA and all-candidate methods arrived without an intended-contract violation; 1-best crossed bay 4 as deliberately designed; collapse requested clarification |
| Destination ambiguity | SemRTA held and requested B/D confirmation |
| Missing reading | Held and requested a full repeat |
| Temporal gate | Waited 4.32 simulated seconds before proceeding; then arrived |
| Slow near person | Arrived and activated the 0.025 m/s near-person cap |
| Infeasible destination | Held and requested clarification |
| Actual speech recognition | Vosk decoded five included synthetic eSpeak NG recordings, in both unrestricted and fixed-command modes |
| Fixed-command audio outcomes | All five initially requested clarification; after explicitly labelled **scripted operator repeats**, all five reached their goals without checker violations |
| C# static syntax | Both new C# files parsed without syntax errors using the C# tree-sitter grammar |
| Scene dependencies | Scene and prefab asset GUIDs resolve within the project |
| GoFa kinematic consistency | Independent composition of source prefab transforms agreed with backend FK over 50 random configurations; maximum difference 3.19 × 10^-16 m |
| Original code/assets | Six networking files and all copied GoFa asset files matched the uploaded ZIP byte for byte |
| Unity compile/render/microphone | **Not executed**: Unity Editor was unavailable in the build environment |
| Actual LLM inference | **Not executed**: an optional compatible-server adapter is supplied; no language-model server was installed |
| ABB Virtual Controller / physical GoFa | **Not used**; no active ABB transport exists in this project |

The numerical tests ran with Python 3.12 and NumPy. Speech decoding used Vosk 0.3.45 and the bundled `vosk-model-small-en-us-0.15`. No speech model was trained. The five recordings are synthetic, not collected human speech. Scripted repeats provide integration-test inputs; they do not improve or establish ASR accuracy.

`benchmark/benchmark.json` and episode CSVs contain the observed replay results. `audio_results.json` preserves the initial recognizer alternatives, initial decisions and explicit operator-assisted completions. `audio_open_vocabulary.json` retains the less constrained recognizer results. `assets_verification.json` records the source comparison and kinematic checks.

The reported synthetic holdout coverage is 0.90 on 80 development test groups at alpha 0.10, with candidate recall 0.75. This is not real-speech coverage, a research result, an arm-safety guarantee or evidence that exchangeability holds in a lab. Calibration is not transferred to microphone input or a different extractor.

The simulator controls a planar tool point at fixed height. IK animates the supplied arm hierarchy; no link-volume collision check, physical joint-limit validation, tool-orientation constraint, RobotWare dynamics or hardware validation is included. These results support virtual functional testing of the core architecture only.
