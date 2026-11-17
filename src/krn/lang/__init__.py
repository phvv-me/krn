"""The vendor-unique kernels, one module per vendor: `krn.lang.nv` holds the NVIDIA products that have no portable form.
Each call takes device tensors, runs on their device's stream and says in its refusal which target lacks what it needs.
"""
