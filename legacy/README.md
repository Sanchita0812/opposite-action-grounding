# Experiment archive

To rebuild the paper’s benchmark, start with the [reproduction guide](../docs/reproduction.md). The run records below give the commands for each experiment.

| Experiment | Run record |
| --- | --- |
| Development set, item construction, grounding and label audits | [Pilot rounds 1–8](docs/reproduce/1_pilot_rounds.md) |
| Forward and reversed frames, held-out confirmation, TAI and TempCompass | [Reversal experiments](docs/reproduce/2_flip_and_tai.md) |
| Charades-Ego, timing and the Qwen3-VL two-sentence prompt | [Additional datasets and prompts](docs/reproduce/3_ego_groupb_c3.md) |
| Refusal training, shuffled frames, PerceptionLM and RaTSG | [Model comparisons](docs/reproduce/4_c3b_c3c_plm_ratsg.md) |

Paths such as `pilot/gpu/` in these records are relative to `legacy/`. The [environment and data notes](REPRODUCE.md) give the checkpoint revisions, input fingerprints and known gaps. The [viewing kit](pilot/viewing_kit/) contains the interface and instructions used for the human audit. [Dated analyses](pilot/posthoc/) record the follow-up questions investigated after the initial results.
