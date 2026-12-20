"""
Smoke test: 14 synthetic 'guns', each with its own random breech-face
signature (a fraction deliberately near-identical to the previous gun, to
stand in for consecutively manufactured slides, the hardest real case).
Runs the real X3P reader, the real cleaning pipeline (tilt removal, firing
pin mask, band-pass filter), the real rotation-correlation baseline, and the
real Siamese network + contrastive loss. Both should clearly separate
same-gun from different-gun pairs on this synthetic data.
"""
import subprocess
import sys

if __name__ == "__main__":
    subprocess.run([sys.executable, "src/train.py", "--synthetic", "--epochs", "6"], check=True)
