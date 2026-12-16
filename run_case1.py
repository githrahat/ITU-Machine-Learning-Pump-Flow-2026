import subprocess
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

steps = [
    "Case1_EDA/case1_eda.py",
    "Task0/task0_recover_pump_physics.py",
    "M1_M2_final/compare.py",
    "M3_Final/M3.py",
    "M3_Final/finalize.py",
    "Supplementary_Evaluation/supplementary_evaluation.py",
]

if __name__ == "__main__":
    for script in steps:
        print(f"\nRunning {script}", flush=True)

        if script == 'M3_Final/finalize.py':
            for name in ['predictions.csv', 'comparison.csv']:
                shutil.copy2(ROOT / 'M1_M2_final' / 'results' / name, ROOT / 'M3_Final' / name)

        subprocess.run(
            [sys.executable, script, "--data-dir", str(ROOT / "Data")],
            cwd=ROOT,
            check=True,
        )

    print("\nCase 1 workflow completed successfully.")