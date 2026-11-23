Derived posteriors for "Limits of Posterior-Shape-Based Adaptive Neural-Language Fusion Across Language-Model Priors in P300 Brain-Computer Interfaces"

What this is
------------
Neural posteriors, language-model prior posteriors and per-selection fusion outcomes for 3,373 online P300-speller selections from 47 people with ALS (studies B, F, L and N of the BigP3BCI archive, doi:10.13026/0byy-ry86), with 24 language-model priors plus a uniform null prior. These are the inputs to every analysis in the paper. No raw EEG is included. Licence: CC BY 4.0, the same as the source archive.

Files
-----
output/intermediate/selections.parquet        one row per online selection (3,373 rows)
output/intermediate/prior_shards/<prior>.parquet   one row per linguistic context (951 rows) per prior; "/" in a model name is written "_"
output/intermediate/attribution.parquet       one row per selection, prior and fusion weight beta (421,625 rows): outcomes of fusing the neural and prior posteriors
authorship/*.py           the code that produced these tables: session decoders and preprocessing, flash-level evidence accumulation, language-model scoring (including the n-gram priors) and fusion. Licence: MIT (file LICENSE)
SHA256SUMS.txt            checksums of every file

Running the analysis code of the paper
--------------------------------------
This folder is laid out as the data root that the analysis code expects. In the public repository github.com/Alon-Gorenshtein/LLM-BCI-Fusion it is the folder data/. From the root of that repository, install the packages in requirements.txt, then run
    export FUSION_COMPANION_ROOT="$(pwd)/data"
    pytest -q
    python scripts/run_revision_ladder.py
The plain-text file README.txt at the root of the repository lists every script and the file it writes.
To check the files, run from this folder:
    shasum -a 256 -c SHA256SUMS.txt

selections.parquet columns
--------------------------
study, participant_id, study_participant_id, session_id, condition   identifiers from the source archive
relative_path             recording file; one file is one copy-spelling phrase
trial_number              order of the selection within the file
target_code               index (1 to 36) of the symbol the participant was asked to select, in the 6 x 6 grid order A-Z, space, 1-9
target_symbol             the same symbol as a character
archive_selected_symbol   symbol selected online in the archive; archive_correct whether it matched the target
n_flashes                 artifact-free flashes accumulated into the neural posterior for this selection
n_flashes_dropped         flashes rejected by artifact screening
p_neural                  36 probabilities (grid order) from the participant's session decoder, fitted on calibration data only
intended_phrase, position_in_phrase, phrase_length, phrase_is_numeric   phrase context
context_prefix            ground-truth copy-spelling prefix before this selection; the key that joins to the prior shards
train_auc                 grouped cross-validated calibration AUC of the session decoder
calibration_fallback      true if the session had no own calibration file and another file of the same participant was used

prior_shards columns
--------------------
context_prefix            join key
p_lm                      36 probabilities (grid order) for the next symbol given that prefix, from the language-model prior

attribution.parquet (main columns)
----------------------------------
prior_model, prior_tier, prior_parameters   prior name, family tier, parameter count
beta                      fusion exponent applied to the neural posterior (0.25, 0.5, 1, 2, 4)
neural_argmax, prior_argmax, fused_argmax   most probable symbol (0-based index) under the neural, prior and fused posteriors
fused_correct, neural_correct, prior_correct   whether each argmax equals the target
phantom_agreement         fused correct and neural wrong
prior_capture             neural correct and fused wrong
p_fused_target            fused posterior probability of the target
other columns             displacement and information measures described in the companion study

Fusion
------
fused posterior is proportional to p_neural ** beta * p_lm, with probabilities floored at 1e-12 before taking logs.
Net correct gain per selection = fused_correct - neural_correct.

Loading example (Python)
------------------------
import numpy as np, pandas as pd
sel = pd.read_parquet("output/intermediate/selections.parquet")
shard = pd.read_parquet("output/intermediate/prior_shards/gpt2.parquet")
m = sel.merge(shard, on="context_prefix", validate="many_to_one")
pn, pl = np.stack(m.p_neural), np.stack(m.p_lm)
fused = np.argmax(np.log(np.maximum(pn, 1e-12)) + np.log(np.maximum(pl, 1e-12)), axis=1)   # beta = 1
print((fused == m.target_code - 1).mean())
