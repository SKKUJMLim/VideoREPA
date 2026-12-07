"""Reuse the frozen complete-JEPA MP4 scorer with explicit follow-up variants.

The process-local variant list changes only the input enumeration, not scoring
arithmetic. Parent launcher owns GPU3's research lock. No source files are edited.
"""
import run_jepa_strength_gpu3
from run_energy_followup_gpu3 import VARIANTS
import score_strength_energy_gpu3

if __name__=='__main__':
    run_jepa_strength_gpu3.VARIANTS=list(VARIANTS)
    score_strength_energy_gpu3.main()
