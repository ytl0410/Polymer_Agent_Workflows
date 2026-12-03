# Representative selection

This is the first stage of Task 3, not an illustration drawn after screening.
The Azure agent in `test2.py` calls `generate-supplement-dataset`. Its defaults
are 1,000 representatives, a 50,000-point plotting budget and seed 42.

1. Put the full candidate library in `polyimide.csv` (unique `PID,Smiles`).
   Put the original training references in `Tg.csv` and `Eg.csv`; both need
   `Smiles`. Provide the trusted baseline `Tg.h5` and its three frequency mappings
   listed in the main README. This stage does not require VASP or Materials Studio.
2. From this directory submit `sbatch submit.sh` after configuring the site environment.
3. `tools.py` computes radius-3, 1,024-bit Morgan fingerprints. It clusters
   valid candidate fingerprints with MiniBatchKMeans. Within each populated
   cluster, it prioritizes members at or above the 80th percentile of distance
   to their nearest training fingerprint, then picks the eligible member closest
   to the cluster center. Selection does **not** use distances in the 2-D t-SNE plot.
4. The tool projects the representatives and a sample of the other candidates
   into 2-D. It writes `tsne_analysis/candidate_library_tsne.csv` and
   `tsne_analysis/representative_candidates.csv`. The latter includes
   `Tg_Prediction_ML` in Celsius for initializing MD. It is not an MD label.
   `supplement_completion.py` checks file freshness, identity, counts, coordinates
   and output hashes before accepting success; a second call is blocked.
5. Researchers arrange DFT and MD labeling of selected structures and review
   convergence, identities and fit quality. Move **accepted labels**, not the
   selection CSV, into the sibling `02_finetune_and_screen/supplemental_data/`
   directory. Different properties can have different numbers of valid labels.
   Use the **full candidate library** for the later screening stage.
