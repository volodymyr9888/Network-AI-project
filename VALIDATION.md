# Local validation — 2026-11-22

## Telemetry recovery — 2026-11-24

- Observed WSL `ENODATA` at measurement 5 while the simulator CSV contained all 180 samples.
- The reader now reopens after transient filesystem errors at the last complete byte offset,
  with bounded retry delay and a visible status message. Partial lines are retried, not skipped.
- Regression checks cover ENODATA, incomplete lines, non-retryable permission failures,
  and restoration without inventing historical forecasts.
- The affected run was restored to 180 measurements with its 6 original forecasts retained.
  Recovery does not create advance predictions retrospectively; a new run is needed for full live evaluation.

## Interface and model update — 2026-11-24

- Monochrome dashboard: main chart and four metrics; detailed sections collapse. Slovak UI retained.
- Browser verified against an actual run snapshot: layout, chart, Bolt selector and generated launch command.
- Chronos-Bolt Tiny and Small passed all 383 held-out origins on both CPU and GTX 1650 Ti CUDA.
  Tiny: 1/9 onsets, 2 false episodes; Small: 3/9 onsets, 1 false episode, on each device.
  p95 CPU: 24.2 / 54.0 ms; CUDA: 59.7 / 63.7 ms (Tiny / Small). Not a controlled hardware ranking.
- Bolt uses target history only; it does not consume link covariates. No new Python dependency needed.
- 14 unit tests pass, including the Bolt median-output and target-only contract.
- Existing server processes require one restart to load this update. Later HTML edits are read on refresh.

Tested on Windows/WSL2, NVIDIA GTX 1650 Ti 4 GB, Python 3.12.16,
PyTorch 2.8.0+cu126, TiRex-2 0.5.0 and chronos-forecasting 2.3.2.
Simulator: OMNeT++ 6.5.0, INET 4.7.0, Simu5G 1.8.0, release build.

- Complete 180-second real-time Cmdenv run with Chronos-2 CUDA: 180 measurements,
  181 forecasts (including the initial prepared prediction), no replaced pending forecasts.
- p95 inference duration approximately 102 ms. All scored +1/+3/+5 forecasts were
  available before target reception at the telemetry's one-second timestamp resolution.
  This does not prove hard wall-clock deadlines on other hardware or under Qtenv animation load.
- Commands acknowledged: power drop at t=6–16; offered load at t=23–33;
  co-channel interference at t=41–51. Automatic scenario resumed after each expiry.
- At t=5: received 4.45 Mbit/s, SINR 35.7 dB. During the 40 dB power drop at t=10:
  received 0, SINR −2.8 dB. At t=20 reception recovered to 4.29 Mbit/s.
- At t=27 offered traffic rose to 50.74 Mbit/s, received traffic was 3.83 Mbit/s,
  RLC queue approximately 7.57 MB. Effects were produced by the packet simulation,
  not injected into the output throughput series.
- Chronos live MAE was worse than persistence by about 14.6%, 6.4%, 9.9% for +1/+3/+5.
  This mixed-intervention run is validation evidence, not a general model ranking.
- Identical-window benchmark smoke test (stride 20, nine windows) passed for TiRex CPU,
  Chronos CPU, Chronos CUDA and persistence. Observed p95: TiRex CPU ~1890 ms,
  Chronos CPU ~386 ms, Chronos CUDA ~105 ms. Small-sample timings are hardware-specific.
- Standard TiRex CUDA inference failed on this pre-Ampere GPU. The adapter now rejects
  that combination explicitly. Ampere+ TiRex CUDA has not been hardware-tested here.
- Unit checks cover strict availability, matching baseline targets, missing measurements,
  zero baseline error, history-only windows, command/run validation, event attribution,
  and prevention of using future offered load to fabricate an advance warning.
- Browser verified: Slovak controls, GPU/model launch command, cause journal,
  metric tables and selectable horizon.

Raw runs and local benchmark outputs are excluded from the source archive. To reproduce,
launch a dedicated test server and use `scripts/smoke_live.py --port PORT --output run.json`.
This script changes the simulation; use it only on a dedicated test run. Actual command
application times may differ by a tick; use the recorded acknowledgement times.


## Early-warning laboratory validation — 2026-11-23

12 complete real Simu5G runs: 6 train, 3 validation, 3 held-out test. Training: 645 eligible windows (90 positive); validation: 329; test: 383 windows and 9 eligible incident onsets. No future intervention schedule enters any model.

| Model | Detected onsets | False episodes | False seconds | Warning precision | p95 ms |
|---|---:|---:|---:|---:|---:|
| logistic | 9/9 | 28 | 168 | 18.8% | 2.4 |
| forest | 9/9 | 19 | 238 | 15.9% | 2.8 |
| trend | 4/9 | 6 | 14 | 36.4% | 0.1 |
| persistence | 0/9 | 0 | 0 | — | 0.3 |
| chronos:cuda | 4/9 | 2 | 13 | 35.0% | 100.1 |
| tirex:cpu | 0/9 | 2 | 2 | 0.0% | 2222.7 |
| always | 9/9 | 12 | 338 | 11.7% | 0.0 |

High recall alone is not success: the always-warning baseline also catches every onset. The learned demo models still generate many false alarms. This is a working comparison laboratory, not validated reliable fault prediction. See [reference report](examples/reference/report.html) for per-run warning timelines and the latency-adjusted estimate.

- AMD Ryzen 5 4600H CPU; Chronos CUDA on GTX 1650 Ti. Ordinary desktop workloads remained active.
- 13 unit tests passed, including no-future-data features, incident confirmation, deadlines, duplicate-run rejection, portable classifier round-trip and float32/double tree thresholds.
- Portable model predictions matched scikit-learn on all training examples before export.
- Replay integration consumed 180 real recorded measurements and evaluated 135 eligible warning decisions, exporting scored incidents. This check is not a live wall-clock benchmark.
- Windows lab.cmd launch, dependency compatibility and JavaScript syntax passed.
- Fresh ZIP extraction passed the documented launcher, training and five-model comparison workflow using the installed Python environment. A completely new machine installation has not been tested.
- The launcher GPU diagnostic confirmed CUDA availability on the GTX 1650 Ti.
- Browser visual verification was not completed: Computer Use stopped because it could not determine the current browser URL.
- Public ZIP includes only source/docs and generated demo/reference outputs; environments, weights and private run folders are excluded.

## Larger GPU models and live incident assessment — 2026-11-24

- Added Chronos-Bolt Base (205M) and Chronos T5 Large (710M). T5 uses FP16 on CUDA,
  20 sampled trajectories and seed 42. Both consume target history only.
- Actual T5 inference on GTX 1650 Ti reached a sampled 99% GPU utilization and 3217 MiB total
  GPU usage out of 4096 MiB. This includes other GPU programs, is not a reserved requirement,
  and does not imply continuous 99% utilization in live mode.
- 23 unit tests passed, including repeatable T5 sampling without changing the caller's RNG,
  strict advance-warning availability, earlier successful warnings, false-episode grouping
  and incomplete confirmation windows.
- JavaScript syntax, unique element IDs, incident table/timeline rendering and the T5 CUDA
  launch command passed a Node DOM-stub check. This is not a browser visual inspection.
- Integration with the recovered 180-measurement recording preserved its six original forecasts
  and correctly showed all three confirmed incidents as lacking a timely forecast. No synthetic
  retrospective forecasts were inserted.
- Live panel scoring is independent of the optional logistic/forest classifier. It separates
  predicted, missed, no timely forecast and false alarms; it does not claim to diagnose causes.

Same 383 eligible windows, three held-out runs, nine incidents; cached GPU inference after warm-up:

| Model | Predicted onsets | False episodes | p95 inference |
|---|---:|---:|---:|
| bolt-base:cuda | 3/9 | 1 | 125.7 ms |
| t5-large:cuda | 0/9 | 0 | 1445.5 ms |

The latency-adjusted estimate also detected 3/9 and 0/9 respectively. These are offline tests,
not full live Qtenv timing tests. T5 Large can skip input origins at a 1 Hz live rate on this GPU.
Larger size did not improve advance-warning accuracy on this test.
Separate cached-weight smoke tests returned five finite forecasts and verified resource reporting:
PyTorch allocated/peak memory was 791.3/792.4 MiB for Bolt Base and 1744.4/2003.5 MiB for T5 Large.
The combined public reference report includes both models; local detailed decisions are in
`comparisons/heavy-gpu-validation/`.

## Telemetry-first live warnings — 2026-11-25

- Random forest is enabled by default in lab.cmd/lab.sh live, start.ps1 and direct run_live.sh.
  Missing default artifacts are trained from bundled train/validation runs; test hashes are excluded.
  Explicit `--warning none` disables it. Throughput forecasting remains a separate task.
- The primary risk plot shows past-only classifier scores and the validation-selected threshold.
  Confirmed incident markers are retrospective ground truth, not inputs. Users can switch the
  incident evaluation between telemetry AI and throughput-derived warnings.
- Available/missing channels are exported for each decision. The 17 measured channels plus derived
  delivery ratio produce 108 features over ten seconds; 128 samples and healthy history gate eligibility.
- 26 unit tests passed, including default/disabled telemetry launcher routing. A controlled SINR change flipped a live warning while throughput stayed fixed;
  this checks wiring, not predictive accuracy. Late predictions are not counted as advance warnings.
- A freshly generated forest artifact was replayed through the live update/snapshot path on three
  held-out Simu5G recordings, without any throughput forecasts. All 9 onsets were detected, with
  19 false-alarm episodes / 238 false-alarm seconds (45 true and 238 false warning decisions,
  precision 15.9%). High recall does not establish reliable prediction. This replay does not measure
  live scheduling latency; six end-of-run decisions per run lack a complete future evaluation window.
- Full dashboard JavaScript rendered a real exported test state in a Node DOM stub: risk curve,
  SINR input listing, telemetry/speed evaluation switch and launch command passed. Browser visual QA
  was not performed for this change.
- Fresh end-to-end Simu5G run (seed 991, dedicated port 8789, Cmdenv, persistence speed baseline,
  default forest warning model) completed all 180 measurements without telemetry/prediction errors.
  All 17 measured input channels were available. Three confirmed onsets were warned 5, 5 and 3 seconds
  in advance; there were five false-warning episodes / 20 false-warning seconds. Six final decisions
  lacked a complete future window. This single-run smoke test is not a general accuracy estimate.
  Its state is saved locally in `comparisons/telemetry-integration/live-seed-991.json`.
