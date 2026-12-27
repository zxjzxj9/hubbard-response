"""Small deterministic ED, training and conjugation checks for a clean checkout."""
import numpy as np
import tempfile
import os
from pathlib import Path
import neural
from design import ed
from response import chi

def main():
    ed.init(6, 8.)
    fields = ed.potentials(6, 5483, 40, 2.)
    ref = np.array([ed.solve(x)[:-1] for x in fields])
    assert ref[:, -1].max() < 1.e-8
    S, err, _, _ = chi(fields[0])
    assert np.linalg.eigvalsh(S).min() > 0 and err < 1.e-8
    original = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            os.chdir(tmp)
            Path('data').mkdir()
            Path('weights').mkdir()
            np.savez('data/L6U8W2.npz', train0=ref[:32], test=ref[32:])
            for kind in 'FEC':
                row, errors = neural.run((6,8,2,0,32,kind))[0]
                assert errors.shape == (8,4) and np.isfinite(errors).all()
                if kind == 'C':
                    assert row['wrong'] == 0 and row['missed'] == 0
                print(kind, 'energy MAE', row['E'], 'functional MAE', row['F'])
        finally:
            os.chdir(original)
    print('ED, response, training and conjugation checks passed.')

if __name__ == '__main__':
    main()
