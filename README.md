# temporal

Research code for refusal in video temporal grounding: when a model is asked to find a moment
that is not in the video, does it say so, and does that decision follow what the model itself
sees?

Bibhor Puhan, Sanchita Kiran, Shubhankar Mahanta, Satwik Sai Prakash Sahoo

## Branches

`main` holds only what every branch shares. Each of us works on a personal branch; Bibhor's is
`xbastille`, with the pilot code and the proposal.

Videos, frames, model weights and access tokens never go into the repo.

## Code

`pilot/` holds every script behind the experiments: item builders and label audits (CPU), the GPU runners and one
analysis per experiment (`pilot/gpu/`), post hoc analyses (`pilot/posthoc/`), the scripts behind the paper's figures
and numbers, and the page used for the human viewing study. `REPRODUCE.md` lists the hardware, packages, data,
models and the order of the steps; `docs/reproduce/` gives the exact commands of each experiment.
