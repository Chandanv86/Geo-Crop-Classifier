# SAM2 — 0 se Advanced Tak (Reference Notes)

Ye file conversation mein diya gaya SAM2 deep-dive hai, reference ke liye
yahan bhi rakha gaya hai taaki `segmentation_service/sam2_runner.py` padhte
waqt context saath mein mile.

See the main chat history / project discussion for the full breakdown of:
- Part 1-2: Problem definition, core components map
- Part 3: Hiera image encoder (hierarchical stages, MAE pretraining, FPN fusion)
- Part 4: Prompt encoder (points/boxes/masks, positional encoding math)
- Part 5: Mask decoder (two-way transformer, ambiguity-aware 3-mask output,
  IoU prediction head — this is what `passes_sanity_check()` in
  `sam2_runner.py` is built around)
- Part 6: Memory mechanism (memory encoder/bank/attention, RoPE, object
  pointers) — and the "multi-date pseudo-video" idea for more robust field
  boundaries across crop-calendar dates
- Part 7: Training (SA-1B/SA-V data engine, focal+dice+IoU loss, prompt
  simulation strategy)
- Part 8: Full inference flow diagram
- Part 9: Why SAM2 specifically struggles on satellite imagery (domain
  mismatch, ambiguity-hierarchy mismatch, FPN low-res semantic bias, weak
  visual cues between same-crop adjacent fields)
- Part 10: The 3 concrete pipeline upgrades this project's code implements
  (top-3 mask UI, IoU-based fallback gating, multi-date video-mode idea)

**GAP:** this repo does not re-paste the full deep-dive text here to avoid
drift between two copies — keep the chat transcript or export it into this
file verbatim if you want a fully offline copy.
