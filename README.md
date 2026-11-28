# Hidden Markov Model

A dependency-free probabilistic-AI mini-project implementing a discrete Hidden Markov Model (HMM) with forward likelihood evaluation and Viterbi hidden-state decoding.

## Overview

HMMs model sequences where the underlying state is not directly observed but emits visible symbols. This project demonstrates a classic foundation of speech recognition, activity recognition, bioinformatics, and time-series modeling using transparent dynamic-programming algorithms.

## Problem statement

Given a sequence of observed activities, estimate how likely the sequence is under a probabilistic state model and recover the most likely hidden-state path.

## Features

- Categorical states and observations.
- Forward algorithm for sequence probability.
- Viterbi algorithm for most likely hidden-state decoding.
- JSON model configuration and text sequence input.
- Strict validation of probability distributions and dimensions.
- Unit tests for likelihoods, decoding, loading, and invalid inputs.

## Technology stack

- Python 3.10+
- Probabilistic machine learning
- Hidden Markov Models
- Forward dynamic programming and Viterbi decoding
- Python `json`, `argparse`, `dataclasses`, and `unittest`
- Standard library only

## Installation

```bash
git clone https://github.com/mohan843/hidden-markov-model.git
cd hidden-markov-model
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

No third-party dependencies are required.

## Input format

The model JSON contains `states`, `observations`, `initial`, `transition`, and `emission` arrays. The sequence file contains one known observation per line.

## Execution

Decode the included activity sequence:

```bash
python hmm.py data/weather_model.json data/observations.txt
```

Use the Python API:

```python
from hmm import load_model

model = load_model("data/weather_model.json")
result = model.viterbi(["walk", "shop", "clean"])
print(result.states)
print(model.forward_probability(["walk", "shop", "clean"]))
```

## Sample output

```text
Observations decoded: 3
Most likely states: sunny -> rainy -> rainy
Path probability: 0.012960
Sequence probability: 0.035640
```

## Testing

```bash
python -m unittest discover -s tests -v
```

## How it works

The forward algorithm stores the probability of reaching each hidden state after each observation and sums the final values. Viterbi uses the same dynamic-programming structure but keeps only the best predecessor for each state, allowing the most likely path to be reconstructed in reverse.

## Limitations and responsible use

This implementation assumes known categorical probabilities and the first-order Markov property. Real sequences may have continuous observations, long-range dependencies, missing values, or nonstationary behavior. A high-probability path is a model-based explanation, not ground truth; validate assumptions before using it in health, security, or other consequential systems.

## Future improvements

- Add Baum-Welch parameter learning from unlabeled sequences.
- Support log-space arithmetic for very long sequences.
- Add Gaussian emissions for continuous observations.
- Implement sequence batching and model serialization.
- Compare HMMs with CRFs and recurrent neural networks.
