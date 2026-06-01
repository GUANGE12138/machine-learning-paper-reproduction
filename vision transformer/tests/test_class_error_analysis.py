import torch

from src.analysis.class_error_analysis import compute_class_error_summary


def test_compute_class_error_summary_reports_class_accuracy_and_confusions():
    logits = torch.tensor(
        [
            [3.0, 0.2, 0.1],
            [0.1, 2.8, 0.3],
            [0.1, 2.6, 0.4],
            [2.1, 0.2, 0.1],
        ]
    )
    targets = torch.tensor([0, 1, 2, 2])

    summary = compute_class_error_summary(logits, targets, ["a", "b", "c"], top_k=2)

    assert summary.per_class[0].accuracy == 100.0
    assert summary.per_class[1].accuracy == 100.0
    assert summary.per_class[2].accuracy == 0.0
    assert summary.confusions[0].true_name == "c"
    assert summary.confusions[0].predicted_name == "a"
    assert summary.confusions[0].count == 1
