# Model checkpoints — manual download steps (README Gap #5/#6/#9)

Nothing in `scripts/` automates these downloads because each has a
different license/access flow that shouldn't be silently automated:

1. **SAM2** — https://github.com/facebookresearch/sam2
   Download `sam2.1_hiera_large.pt` (or a smaller variant if you need
   faster/cheaper inference over accuracy) into `/models/sam2/`.

2. **FTW baselines** — https://github.com/fieldsoftheworld/ftw-baselines
   Follow their README for the released checkpoint download link; place
   into `/models/ftw/`.

3. **Presto (WorldCereal)** — https://github.com/WorldCereal or
   https://github.com/nasaharvest/presto
   Download the pretrained Presto weights used by WorldCereal's
   production pipeline into `/models/presto/`.

4. **WorldCereal default global CatBoost model** — check
   `rdm.esa-worldcereal.org` or the WorldCereal GitHub releases for the
   published `.cbm` file; place into `/models/catboost/`.

Set the corresponding `*_CHECKPOINT_PATH` / `*_MODEL_PATH` variables in
`.env` to match wherever you actually put these files.
