"""Run with: python -m unittest discover -s tests -v."""

import unittest
from unittest.mock import patch

import torch
from fastapi.testclient import TestClient

from app.main import app
from app.rl_model import RLTextGenerator


class RLAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loader = patch.object(
            RLTextGenerator,
            "from_checkpoint",
            wraps=RLTextGenerator.from_checkpoint,
        )
        cls.load_checkpoint = cls.loader.start()
        cls.client = TestClient(app)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)
        cls.loader.stop()

    def test_real_checkpoint_and_startup_loading(self):
        generator = app.state.rl_generator
        self.assertFalse(generator.model.training)
        self.assertTrue(all(p.device.type == "cpu" for p in generator.model.parameters()))
        for prompt in ["he opened the door", "THE " * 40 + "unknownwordxyz"]:
            response = self.client.post("/generate_with_rl", json={"prompt": prompt})
            self.assertEqual(response.status_code, 200)
            data = response.json()
            words = data["generated_text"].split()
            self.assertEqual(len(words), 8)
            self.assertFalse({"<PAD>", "<UNK>"}.intersection(words))
            self.assertEqual(data["starts_with_the"], words[0] == "the")
            self.assertEqual(data["ends_with_said"], words[-1] == "said")
            self.assertEqual(
                data["format_reward"], int(words[0] == "the") + int(words[-1] == "said")
            )
        self.load_checkpoint.assert_called_once()

    def test_reward_scores_only_new_words(self):
        for first in ["the", "a"]:
            for last in ["said", "captain"]:
                words = [first] + ["captain"] * 6 + [last]
                with patch.object(app.state.rl_generator, "generate", return_value=words):
                    response = self.client.post(
                        "/generate_with_rl", json={"prompt": "the captain said"}
                    )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(
                    response.json()["format_reward"],
                    int(first == "the") + int(last == "said"),
                )

    def test_invalid_prompts_and_existing_routes(self):
        for body in [{}, {"prompt": ""}, {"prompt": " \t\n"}, {"prompt": None}, {"prompt": 1}]:
            self.assertEqual(self.client.post("/generate_with_rl", json=body).status_code, 422)
        paths = self.client.get("/openapi.json").json()["paths"]
        for path in ["/", "/generate", "/embedding", "/classify-image", "/generate-digits",
                     "/generate-diffusion", "/generate-ebm", "/generate_with_rl"]:
            self.assertIn(path, paths)
        self.assertEqual(self.client.get("/").json(), {"Hello": "World"})
        self.assertEqual(
            self.client.post("/generate", json={"start_word": "the", "length": 3}).status_code,
            200,
        )

    def test_every_word_is_sampled_and_special_tokens_are_masked(self):
        class PredictCaptain(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.contexts = []

            def forward(self, context):
                self.contexts.append(context.tolist()[0])
                logits = torch.full((1, context.size(1), 5), -torch.inf)
                logits[:, :, :2] = 1000.0
                logits[:, :, 4] = 0.0
                return logits, None

        model = PredictCaptain()
        vocab = {"<PAD>": 0, "<UNK>": 1, "the": 2, "said": 3, "captain": 4}
        generator = RLTextGenerator(model, vocab, seq_len=3)
        self.assertEqual(generator.generate("the captain said"), ["captain"] * 8)
        self.assertEqual(len(model.contexts), 8)
        self.assertEqual(model.contexts[0], [2, 4, 3])
        self.assertEqual(model.contexts[1], [4, 3, 4])
        self.assertTrue(all(len(context) == 3 for context in model.contexts))


if __name__ == "__main__":
    unittest.main()
