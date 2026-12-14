"""Use the existing audited inference/export/latency runner for fixed ensembles."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import infer_studies
from src.ensemble_deployment import ProbabilityEnsemble


def main(argv=None):
    original = infer_studies.StudyPredictor
    try:
        infer_studies.StudyPredictor = ProbabilityEnsemble
        return infer_studies.main(argv)
    finally:
        infer_studies.StudyPredictor = original


if __name__ == '__main__':
    main()
