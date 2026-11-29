"""Unit test for ChunkExecutor's time alignment. It needs no simulator or GPU.

A fake policy returns chunks whose entry i equals the absolute control step it is meant for
(observation step s + i). With correct alignment every executed action equals the current step
t in every mode and at every delay, including temporal ensembling, which averages equal values.
The test also checks which observation each prediction used and how often it predicted.

Run: python scripts/test_chunk_executor.py
"""

import sys
from pathlib import Path

import torch
from lerobot.policies.act.configuration_act import ACTConfig
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from chunk_eval import ChunkExecutor  # noqa: E402

H = 100


class FakeACT(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = ACTConfig(chunk_size=H, n_action_steps=H)
        self.seen: list[int] = []

    def reset(self) -> None:
        pass

    def predict_action_chunk(self, batch: dict) -> torch.Tensor:
        s = int(batch["t"])
        self.seen.append(s)
        return torch.arange(s, s + H, dtype=torch.float64).reshape(1, H, 1)


def run(mode: str, delay: int, k: int | None = None, steps: int = 400) -> tuple[list[float], list[int]]:
    policy = FakeACT()
    executor = ChunkExecutor(policy, mode, delay=delay, k=k)
    executor.reset()
    actions = [float(executor.select_action({"t": t})) for t in range(steps)]
    return actions, policy.seen


def check_disagreement_trace() -> None:
    # The current target changes across observations. Very large distractors check
    # that left arm and gripper coordinates do not enter the score.
    class ConflictingACT(FakeACT):
        def predict_action_chunk(self, batch):
            s = int(batch["t"])
            chunk = torch.arange(s, s + H, dtype=torch.float64)[None, :, None].repeat(2, 1, 14)
            chunk[:, :, :7] += 100 * s
            chunk[:, :, 13] -= 100 * s
            chunk[0, :, 7:13] += s
            chunk[1, :, 7:13] -= 2 * s
            return chunk

    for delay in (0, 2):
        records = []
        observed = ChunkExecutor(ConflictingACT(), "te", delay=delay,
                                 on_disagreement=lambda t, values: records.append((t, values)))
        baseline = ChunkExecutor(ConflictingACT(), "te", delay=delay)
        for _ in range(2):
            observed.reset()
            baseline.reset()
            records.clear()
            for t in range(H + 5):
                batch = {"t": t}
                assert torch.equal(observed.select_action(batch), baseline.select_action(batch))
                step, scores = records[-1]
                assert step == t
                if t == 0:
                    assert scores == [None, None]
                    continue
                valid = range(max(0, t - (H - delay - 1)), t)
                weights = torch.exp(-0.01 * torch.arange(len(valid), dtype=torch.float64))
                older = torch.tensor([max(0, i - delay) for i in valid], dtype=torch.float64)
                diff = max(0, t - delay) - (weights @ older / weights.sum()).item()
                torch.testing.assert_close(torch.tensor(scores), torch.tensor([diff, 2 * diff]),
                                           rtol=1e-5, atol=1e-5)
    print("disagreement matches an independent offline calculation; actions unchanged across resets")


def main() -> None:
    check_disagreement_trace()
    for mode, k in (("full", None), ("replan", 25), ("replan", 10), ("te", None)):
        for delay in (0, 2, 5, 10, 20):
            actions, seen = run(mode, delay, k)
            # Tolerance: ACTTemporalEnsembler keeps its weights in float32 (errors ~1e-5).
            worst = max(abs(a - t) for t, a in enumerate(actions))
            assert worst < 1e-4, (mode, k, delay, f"misaligned by {worst}")
            # Each prediction must use the observation from max(0, t - delay) at its request step t.
            if mode == "te":
                expected = [max(0, t - delay) for t in range(len(actions))]
            else:
                expected, t = [], 0
                while t < len(actions):
                    s = max(0, t - delay)
                    expected.append(s)
                    t += (H - (t - s)) if mode == "full" else k
            assert seen == expected, (mode, k, delay, seen[:6], expected[:6])
            print(f"ok  {mode:<6} k={str(k):<4} delay={delay:<2} predictions={len(seen)}")
    print("all alignment checks passed")


if __name__ == "__main__":
    main()
