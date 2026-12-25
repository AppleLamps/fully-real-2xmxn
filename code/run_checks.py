"""Re-run every interval certificate cited in the paper.
Usage (from the unzipped folder):  python code/run_checks.py      (Windows: python code\\run_checks.py)
Needs Python 3 with numpy, mpmath and sympy (pip install numpy mpmath sympy).
Writes certificates/<name>_cert.json and certificates/summary.txt."""
import os, sys, time
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
from certify import main as certify
root = os.path.dirname(here)
data = os.path.join(root, 'data'); outdir = os.path.join(root, 'certificates')
names = ['control_random_2x3x3', '2x2x2', '2x2x3', '2x3x3', '2x3x4', '2x3x5', '2x4x4', '2x4x5',
         '2x5x5', '2x5x6', '2x6x6', '2x6x7', '3x3x3']
lines = []
for nm in names:
    t0 = time.time()
    ok, nreal, c = certify(os.path.join(data, nm + '.json'), outdir)
    line = '%-22s certified real tuples %3d of %3d  -> %s  (%.0f s)' % (nm, nreal, c, 'ALL REAL' if ok else 'not all real', time.time() - t0)
    print(line, flush=True); lines.append(line)
lines.append('Expected: the control fails (9 of 15); every other line says ALL REAL.')
open(os.path.join(outdir, 'summary.txt'), 'w').write('\n'.join(lines) + '\n')
