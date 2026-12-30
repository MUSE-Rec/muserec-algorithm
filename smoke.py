"""Run a tiny CPU training job with generated MIND-format files in a temporary workspace."""

import os
from pathlib import Path
from shutil import copytree
import subprocess
import sys
from tempfile import TemporaryDirectory


def main():
    root = Path(__file__).resolve().parent
    with TemporaryDirectory(prefix='muserec-') as tmp:
        work = Path(tmp)
        copytree(root / 'config', work / 'config')
        raw = work / 'raw' / 'train'
        raw.mkdir(parents=True)
        (work / '.data').write_text(f'mind = {raw.parent}\n')
        with (raw / 'news.tsv').open('w') as out:
            for i in range(64):
                print(f'N{i}', 'news', 'local', f'Title {i}', 'Abstract', '-', '[]', '[]', sep='\t', file=out)
        with (raw / 'behaviors.tsv').open('w') as out:
            for i in range(400):
                clicks = ' '.join(f'N{(i+j)%64}' for j in range(7))
                print(i, f'U{i}', '2019-11-01 12:00:00', clicks, 'N0-0', sep='\t', file=out)
        subprocess.run([sys.executable, str(root / 'trainer.py'), '--data', 'mindf', '--config',
                        'config/trainer/uid.yaml', '--model', 'scratch', '--device', 'cpu',
                        '--epochs', '1', '--hidden_size', '32', '--num_layers', '1',
                        '--num_heads', '2', '--batch_size', '32', '--seed', '42'],
                       cwd=work, env=dict(os.environ, OMP_NUM_THREADS='1', HF_HUB_OFFLINE='1'), check=True)
        if not list(work.glob('artifacts/trained/**/best.pt')):
            raise RuntimeError('Expected a best checkpoint from training')
        print('CPU smoke test passed. Temporary data and weights will be removed.')


if __name__ == '__main__':
    main()
