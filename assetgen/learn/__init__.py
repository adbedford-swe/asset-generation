"""Dedicated models for the motion-from-video pipeline, trained on what the pipeline itself can render or
measure.

    data.py     characters, motions and cameras sampled at random, rendered with exact labels
    corr.py     surface correspondence: which point of the character each pixel shows (replaces CoTracker)
    init.py     a starting motion for the fitter, predicted from the tracks
    score.py    how good a captured clip is, so several can be made and the best kept
    harvest.py  captured clips laid out as UniMate training data: text-to-motion distilled from the video model
    cli.py      ``assetgen learn ...``
"""
