"""Score only the frozen validation pair using the original full-JEPA scorer."""
import argparse
from pathlib import Path
import run_jepa_strength_gpu3
import score_strength_energy_gpu3
from run_energy_validation_gpu3 import selected_variants
from run_threeway_videophy import read

if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--scene-dir', type=Path, required=True)
    args, _ = parser.parse_known_args()
    protocol = read(args.scene_dir.parent / 'experiment.json')
    run_jepa_strength_gpu3.VARIANTS = selected_variants(protocol)
    score_strength_energy_gpu3.main()
