"""Resume the frozen GPU0 batch with a separately recorded PC memory guard.

No generation/scoring arithmetic changes. The exact original evaluator is
copied with only its post-CUDA-init admission threshold lowered from 19 to
18 GiB. Historical matching evaluations peaked at 13.6773 GiB allocated.
"""
import argparse
from pathlib import Path

import run_threeway_videophy as batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    original = batch.ROOT / 'inference/scripts/evaluate_videocon_pc.py'
    replacement = original.with_name('evaluate_videocon_pc_gpu0_18g.py')
    expected = original.read_text().replace(
        'if torch.cuda.mem_get_info()[0] < 19*1024**3:',
        'if torch.cuda.mem_get_info()[0] < 18*1024**3:',
    ).replace('Need at least 19 GiB free on GPU0', 'Need at least 18 GiB free on GPU0')
    assert expected != original.read_text()
    assert replacement.read_text() == expected, 'Unexpected evaluator differences'
    batch.verify_protocol(out, batch.read(out / 'experiment.json'))
    amendment = dict(
        kind='Operational admission guard only; frozen experimental protocol unchanged',
        original_evaluator=str(original), replacement_evaluator=str(replacement),
        original_sha256=batch.sha(original), replacement_sha256=batch.sha(replacement),
        wrapper_sha256=batch.sha(Path(__file__)), physical_gpu=0,
        minimum_cuda_free_gib_before=19, minimum_cuda_free_gib_after=18,
        measured_cuda_free_gib_at_failure=18.8402099609375,
        historical_matching_evaluator_peak_allocated_gib=13.677260398864746,
        reason='CUDA initialization reduces free memory below the old conservative guard; no OOM occurred.',
        unchanged=['checkpoint', 'dtype', 'input frames', 'templates', 'score arithmetic',
                   'seeds', 'generation', 'physical energy', 'guidance', 'GPU assignment'],
    )
    record = out / 'pc_memory_guard_amendment.json'
    if record.exists():
        assert batch.read(record) == amendment, 'Operational amendment drift'
    else:
        batch.save(record, amendment)
    original_launch = batch.launch

    def launch(out, status, command, log, **kwargs):
        command = list(command)
        if str(original) in command:
            assert batch.sha(replacement) == amendment['replacement_sha256']
            command[command.index(str(original))] = str(replacement)
        return original_launch(out, status, command, log, **kwargs)

    batch.launch = launch
    batch.run(out)


if __name__ == '__main__':
    main()
