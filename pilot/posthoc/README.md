# Post hoc analyses

These scripts were written after a pre-registered readout, to look further into its rows. They are exploratory: none
of them was fixed before the rows existed, and every number they print is reported as post hoc. Each folder is named
after the day its readout was logged.

| Folder | Readout | Scripts |
|---|---|---|
| `2026-11-11/` | the TAI baseline on Charades, and the plain, contrast and TAI yes/no scores as one family | `tai_post.py`, `tai_post2.py`, `tai_post3.py`, `family.py`, `two_signal.py` |
| `2026-11-12/` | Group B on Charades-Ego | `audit_groupb.py` (checks the rows), `groupb_post.py`, `groupb_post2.py`, `one_reader.py` (the three Qwen2.5-VL fine-tunes give the same yes/no) |
| `2026-11-14/` | Group C3 (Qwen3-VL short prompt, the untrained base model) | `audit_c3.py`, `c3_post.py`, `base_forms.py` (the forms of the base model's answers), `session_effect.py` and `session_effect2.py` (whether rows depend on the host that wrote them) |
| `2026-11-15/` | Group C3b (base model on held-out and HI-Charades) | `audit_c3b.py`, `c3b_post.py`, `c3b_post2.py`, `sdt_post.py` and `sdt_hi.py` (separation and threshold in standard units) |
| `2026-11-16/` | Group C3c (edited sentences, shuffled frames) | `audit_c3c.py`, `c3c_post.py`, `c3c_detail.py` and `c3c_detail_kinds.py` (split by sentence length), `plm_frames.py` (PerceptionLM's frame-number answers) |
| `2026-11-16/plm2/`, `2026-11-16/plm3/` | PerceptionLM-8B, first and second prompt | `audit_plm2.py`, `plm2_post.py`, `audit_plm3.py`, `plm3_post.py` |
| `2026-11-16/ratsg/` | RaTSG | `diagnose.py` (its inputs against its own records), `posthoc.py` |
| `2026-11-17/plm4/` | PerceptionLM-8B, runner-up prompt and shuffled frames | `audit_plm4.py`, `plm4_post.py` |
| `2026-11-17/zgap/` | the unrelated-minus-opposite gap in standard units, with intervals | `zgap.py`, `zgap_first_prompt.py` |

The audit scripts check a run before its readout: row counts, the code and item hashes in each manifest, frames
against earlier rows of the same videos.

Inputs come from the command line, in the order the script reads `sys.argv` near its top (most take `pilot/gpu` first,
for `decline_rule.py`, then run folders). The scripts that take no arguments read `$TR_DATA/pilot_outputs/<date>/runs`.
`c3b_post2.py`, `sdt_post.py` and `sdt_hi.py` run the first part of `c3b_post.py` (its readers and bootstrap) before
their own code, so they take its arguments and must sit beside it. Results are printed; save them with `> out.txt`.
