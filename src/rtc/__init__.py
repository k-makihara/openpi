"""Real-time chunking (RTC) for openpi flow-matching policies (pi0 / pi05), inference only.

Port of ``realtime_action`` from Physical-Intelligence/real-time-chunking-kinetix to openpi's
``Pi0`` model. See ``sampling.py`` (guided sampler) and ``policy.py`` (policy wrapper that keeps
the previous action chunk).
"""
