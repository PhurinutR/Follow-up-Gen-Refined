"""Follow-up-Gen: longitudinal brain-MRI future-scan generation.

Forks the HunyuanVideo-I2V pipeline (local `hyvideo` copy) and adapts it to
predict the next follow-up brain MRI (t1c/t1n/t2f + tumor mask) from
historical scans, clinical data and rebased follow-up dates.
"""

__version__ = "0.1.0"
