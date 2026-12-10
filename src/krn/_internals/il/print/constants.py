from ...nvvm.asynchrony import TRANSACTION_PREFIXES
from ...nvvm.atomics import SCOPED_PREFIXES

ELEMENT_PREFIXES = (*SCOPED_PREFIXES, "cache.", "acopy.", *TRANSACTION_PREFIXES, "dsmem.")
