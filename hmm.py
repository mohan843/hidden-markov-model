"""Discrete Hidden Markov Model with forward and Viterbi inference."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class ViterbiResult:
    states: tuple[str, ...]
    log_probability: float


class HiddenMarkovModel:
    """A finite HMM with categorical states and observations."""

    def __init__(
        self,
        states: Sequence[str],
        observations: Sequence[str],
        initial: Sequence[float],
        transition: Sequence[Sequence[float]],
        emission: Sequence[Sequence[float]],
    ) -> None:
        self.states = tuple(states)
        self.observations = tuple(observations)
        self.initial = tuple(float(value) for value in initial)
        self.transition = tuple(tuple(float(value) for value in row) for row in transition)
        self.emission = tuple(tuple(float(value) for value in row) for row in emission)
        self._validate()
        self.state_index = {state: index for index, state in enumerate(self.states)}
        self.observation_index = {observation: index for index, observation in enumerate(self.observations)}

    def _validate(self) -> None:
        state_count, observation_count = len(self.states), len(self.observations)
        if not state_count or len(set(self.states)) != state_count or len(set(self.observations)) != observation_count:
            raise ValueError("states and observations must be non-empty and unique")
        if len(self.initial) != state_count or len(self.transition) != state_count or len(self.emission) != state_count:
            raise ValueError("probability dimensions do not match states")
        if any(len(row) != state_count for row in self.transition):
            raise ValueError("transition matrix must be square")
        if any(len(row) != observation_count for row in self.emission):
            raise ValueError("emission matrix has incorrect width")
        self._validate_distribution(self.initial, "initial")
        for row in self.transition:
            self._validate_distribution(row, "transition")
        for row in self.emission:
            self._validate_distribution(row, "emission")

    @staticmethod
    def _validate_distribution(values: Sequence[float], name: str) -> None:
        if any(value < 0 for value in values) or abs(sum(values) - 1.0) > 1e-8:
            raise ValueError(f"{name} probabilities must be non-negative and sum to 1")

    def _observation_ids(self, sequence: Sequence[str]) -> list[int]:
        if not sequence:
            raise ValueError("sequence must not be empty")
        try:
            return [self.observation_index[item] for item in sequence]
        except KeyError as error:
            raise ValueError(f"unknown observation: {error.args[0]}") from error

    def forward_probability(self, sequence: Sequence[str]) -> float:
        """Return P(sequence) using the forward dynamic program."""
        observation_ids = self._observation_ids(sequence)
        alpha = [self.initial[state] * self.emission[state][observation_ids[0]] for state in range(len(self.states))]
        for observation_id in observation_ids[1:]:
            alpha = [
                self.emission[state][observation_id] * sum(
                    alpha[previous] * self.transition[previous][state]
                    for previous in range(len(self.states))
                )
                for state in range(len(self.states))
            ]
        return sum(alpha)

    def viterbi(self, sequence: Sequence[str]) -> ViterbiResult:
        """Return the most likely hidden-state path for a sequence."""
        observation_ids = self._observation_ids(sequence)
        state_count = len(self.states)
        scores = [[self.initial[state] * self.emission[state][observation_ids[0]]] for state in range(state_count)]
        backpointers: list[list[int]] = []
        for observation_id in observation_ids[1:]:
            current_scores, current_backpointers = [], []
            for state in range(state_count):
                candidates = [scores[previous][-1] * self.transition[previous][state] for previous in range(state_count)]
                best_previous = max(range(state_count), key=candidates.__getitem__)
                current_scores.append(candidates[best_previous] * self.emission[state][observation_id])
                current_backpointers.append(best_previous)
            for state, score in enumerate(current_scores):
                scores[state].append(score)
            backpointers.append(current_backpointers)
        last_state = max(range(state_count), key=lambda state: scores[state][-1])
        path = [last_state]
        for pointers in reversed(backpointers):
            path.append(pointers[path[-1]])
        path.reverse()
        probability = scores[last_state][-1]
        return ViterbiResult(tuple(self.states[state] for state in path), probability)


def load_model(path: str | Path) -> HiddenMarkovModel:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return HiddenMarkovModel(**payload)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="JSON HMM configuration")
    parser.add_argument("sequence", type=Path, help="text file with one observation per line")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    model = load_model(args.model)
    sequence = [line.strip() for line in args.sequence.read_text(encoding="utf-8").splitlines() if line.strip()]
    result = model.viterbi(sequence)
    print(f"Observations decoded: {len(sequence)}")
    print(f"Most likely states: {' -> '.join(result.states)}")
    print(f"Path probability: {result.log_probability:.6f}")
    print(f"Sequence probability: {model.forward_probability(sequence):.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
