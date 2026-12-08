"""Simulation Distillation (SimDist, Levy et al., RSS 2026) for the Box2D air-hockey juggle.

See notes/docs/training/simdist.md. Pipeline: TD3 experts in the clean source sim ->
generate_data.py -> train_world_model.py -> evaluate.py (MPPI zero-shot) ->
adapt_online.py (dynamics-only finetuning in the target sim).
"""
