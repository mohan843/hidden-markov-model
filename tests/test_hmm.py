import unittest

from hmm import HiddenMarkovModel, ViterbiResult, load_model


class HMMTests(unittest.TestCase):
    def setUp(self):
        self.model = HiddenMarkovModel(
            states=["sunny", "rainy"],
            observations=["walk", "shop", "clean"],
            initial=[0.6, 0.4],
            transition=[[0.7, 0.3], [0.4, 0.6]],
            emission=[[0.6, 0.3, 0.1], [0.1, 0.4, 0.5]],
        )

    def test_forward_probability(self):
        probability = self.model.forward_probability(["walk", "shop", "clean"])
        self.assertAlmostEqual(probability, 0.035640, places=6)
        self.assertGreater(probability, 0)

    def test_viterbi_path(self):
        result = self.model.viterbi(["walk", "shop", "clean"])
        self.assertIsInstance(result, ViterbiResult)
        self.assertEqual(result.states, ("sunny", "rainy", "rainy"))
        self.assertGreater(result.log_probability, 0)

    def test_unknown_and_empty_sequences_rejected(self):
        with self.assertRaises(ValueError):
            self.model.forward_probability([])
        with self.assertRaises(ValueError):
            self.model.viterbi(["unknown"])

    def test_invalid_probabilities_rejected(self):
        with self.assertRaises(ValueError):
            HiddenMarkovModel(["a"], ["x"], [0.5], [[1.0]], [[1.0]])

    def test_json_loader(self):
        model = load_model("data/weather_model.json")
        self.assertEqual(model.states, ("sunny", "rainy"))
        self.assertAlmostEqual(model.forward_probability(["walk"]), 0.4)


if __name__ == "__main__":
    unittest.main()
