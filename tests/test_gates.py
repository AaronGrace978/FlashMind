import torch

from flashmind import gates
from flashmind.data import TEST_SEED0, record
from flashmind.models import CopyLast


def test_copy_last_cannot_pass_control_or_round_trip():
    dev = torch.device("cpu")
    test = record(range(TEST_SEED0, TEST_SEED0 + 3), 3 + 64)
    model = CopyLast()
    control = gates.control_gate(model, test, 4, dev)
    # It only "succeeds" when standing still is the right answer: stay, or blocked moves.
    assert control["control_acc"] <= 0.5
    memory = gates.memory_gate(model, test, 4, dev, distances=(4,))
    assert memory["round_trip@4"] == 0.0
