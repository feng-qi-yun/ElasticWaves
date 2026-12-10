"""Master runner for the 1D Phononic Crystal physics & deep learning experiments."""

from __future__ import annotations

from pathlib import Path

from src.ai.dataset import generate_dataset
from src.ai.train_and_eval import main as run_ai
from src.physics.verify_physics import run_verification
from src.viz.plot_figures import main as run_plots


def main() -> None:
    print("==========================================")
    print("Step 1/4: Physics Verification (TMM vs PWE)")
    print("==========================================")
    run_verification(Path("results/physics"))

    print("\n==========================================")
    print("Step 2/4: Dihedral-Unique Dataset Generation")
    print("==========================================")
    generate_dataset(Path("results/data"))

    print("\n==========================================")
    print("Step 3/4: Forward Surrogate & Inverse Design")
    print("==========================================")
    run_ai()

    print("\n==========================================")
    print("Step 4/4: Generating Publication Figures")
    print("==========================================")
    run_plots()


if __name__ == "__main__":
    main()
