"""Generic tabular and pinned research-dataset adapters."""

from coderdrift.io.multipref import prepare_multipref
from coderdrift.io.webcrowd25k import prepare_webcrowd25k

__all__ = ["prepare_multipref", "prepare_webcrowd25k"]
