"""
BioSymphony v2.0 — Main Entry Point
=====================================
Provides CLI access to all BioSymphony tools.

Usage:
    python main.py prototypes    # Run toy prototypes (Step 1 + Step 2)
    python main.py pipeline      # Run integration pipeline (toy mode)
    python main.py info          # Print project info
"""

import sys
import os

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(__file__))


def run_prototypes():
    """Run both toy prototypes (Phase Predictor + RL Agent)."""
    import matplotlib
    matplotlib.use('Agg')
    os.makedirs('prototypes/outputs', exist_ok=True)

    print("\n[1/2] Phase Predictor toy prototype...")
    from prototypes.phase_predictor_toy import train_and_evaluate
    clf, X_test, y_test, y_pred = train_and_evaluate()

    from sklearn.metrics import accuracy_score
    print(f"  ✓ Accuracy: {accuracy_score(y_test, y_pred):.2%}")

    print("\n[2/2] Antithesis RL toy prototype...")
    from prototypes.antithesis_rl_toy import main as run_rl
    run_rl()
    print("  ✓ Q-learning complete.")


def run_pipeline():
    """Run the end-to-end integration pipeline (toy mode)."""
    import matplotlib
    matplotlib.use('Agg')
    from src.run_pipeline import run_pipeline as pipeline
    pipeline(sample_id='toy_001', toy=True)


def show_info():
    """Print project info."""
    from src.biosymphony import __version__
    print(f"""
╔══════════════════════════════════════════════════════════╗
║  BioSymphony v{__version__}                              ║
║  Computational Disease Dynamics Platform                 ║
╠══════════════════════════════════════════════════════════╣
║                                                          ║
║  Commands:                                               ║
║    python main.py prototypes  — Run toy demos            ║
║    python main.py pipeline    — Integration pipeline     ║
║    python main.py info        — This message             ║
║                                                          ║
║  Documentation:                                          ║
║    docs/overview.md           — Scientific rationale     ║
║    docs/glossary.md           — Term definitions         ║
║    docs/research_report.md    — Master research summary  ║
║    architecture/data_flow.md  — Data flow diagrams       ║
║    roadmap/extension_roadmap.md — Milestones & roadmap   ║
║                                                          ║
║  Research use only. Not for clinical decisions.          ║
║                                                          ║
╚══════════════════════════════════════════════════════════╝
""")


def main():
    if len(sys.argv) < 2:
        show_info()
        return

    cmd = sys.argv[1].lower()
    if cmd == 'prototypes':
        run_prototypes()
    elif cmd == 'pipeline':
        run_pipeline()
    elif cmd == 'info':
        show_info()
    else:
        print(f"Unknown command: {cmd}")
        show_info()


if __name__ == '__main__':
    main()
