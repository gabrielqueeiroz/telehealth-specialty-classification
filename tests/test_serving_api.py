"""Serving API tests — mock llama.cpp; no GPU / GGUF required."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from serving.adapters.llamacpp_client import LlamaCppResult
from serving.app import create_app
from serving.config import ServingSettings, clear_settings_cache

REPO = Path(__file__).resolve().parent.parent
VOCAB = REPO / "serving" / "vocab" / "vocabulario_14_elegiveis.json"


def _settings(**overrides) -> ServingSettings:
    base = dict(
        llama_url="http://127.0.0.1:8084/completion",
        model_id="qwen2.5_7b_q4",
        vocab_path=VOCAB,
        timeout_s=5,
        chat_model_id="Qwen/Qwen2.5-7B-Instruct",
        max_tokens=64,
        temperature=0.0,
        top_p=0.95,
        top_k=40,
        force_json_object=True,
    )
    base.update(overrides)
    return ServingSettings(**base)


class ServingApiTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_settings_cache()
        self.settings = _settings()
        self.app = create_app(settings=self.settings)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        clear_settings_cache()

    def test_health_reports_app_and_model(self) -> None:
        with patch(
            "serving.api.routes_health.check_llama_reachable", return_value=True
        ):
            resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["app"], "up")
        self.assertEqual(data["model_id"], "qwen2.5_7b_q4")
        self.assertTrue(data["llama_reachable"])
        self.assertTrue(data["vocab_loaded"])
        self.assertEqual(data["vocab_size"], 14)

    def test_assist_route_does_not_exist(self) -> None:
        resp = self.client.post("/v1/assist", json={"doubts": "x"})
        self.assertEqual(resp.status_code, 404)
        paths = {route.path for route in self.app.routes}
        self.assertIn("/v1/predict", paths)
        self.assertNotIn("/v1/assist", paths)

    def test_health_degraded_when_llama_down(self) -> None:
        with patch(
            "serving.api.routes_health.check_llama_reachable", return_value=False
        ):
            resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "degraded")
        self.assertFalse(data["llama_reachable"])

    def test_valid_prediction(self) -> None:
        with patch(
            "serving.services.specialty_predict.chat_completion",
            return_value=LlamaCppResult(
                content=json.dumps({"specialty": "Cardiologia"}),
                latency_ms=12.5,
            ),
        ) as mock_chat:
            resp = self.client.post(
                "/v1/predict",
                json={
                    "casedescription": "dor toracica",
                    "diagnostichypothesis": "avaliar angina",
                },
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(
            data,
            {
                "specialty": "Cardiologia",
                "abstained": False,
                "model_id": "qwen2.5_7b_q4",
                "prompt_version": "specialty_chat_json_v3",
                "latency_ms": 12.5,
            },
        )
        self.assertNotIn("raw", json.dumps(data).lower())
        mock_chat.assert_called_once()
        # Prompt must have received normalized uppercase primary_text
        messages = mock_chat.call_args.kwargs["messages"]
        user = next(m for m in messages if m["role"] == "user")
        self.assertIn("DOR TORACICA", user["content"])

    def test_abstention(self) -> None:
        with patch(
            "serving.services.specialty_predict.chat_completion",
            return_value=LlamaCppResult(
                content=json.dumps({"specialty": ""}),
                latency_ms=9.0,
            ),
        ):
            resp = self.client.post(
                "/v1/predict",
                json={"casedescription": "texto insuficiente"},
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIsNone(data["specialty"])
        self.assertTrue(data["abstained"])

    def test_invalid_request_extra_field(self) -> None:
        resp = self.client.post(
            "/v1/predict",
            json={"casedescription": "ok", "primary_text": "not allowed"},
        )
        self.assertEqual(resp.status_code, 422)

    def test_empty_effective_text(self) -> None:
        resp = self.client.post(
            "/v1/predict",
            json={
                "doubts": "   ",
                "casedescription": "",
                "clinicalexam": None,
            },
        )
        self.assertEqual(resp.status_code, 400)
        data = resp.json()
        self.assertEqual(data["error_category"], "empty_clinical_text")

    def test_llama_unavailable(self) -> None:
        from serving.adapters.llamacpp_client import LlamaCppUnavailableError

        with patch(
            "serving.services.specialty_predict.chat_completion",
            side_effect=LlamaCppUnavailableError("down"),
        ):
            resp = self.client.post(
                "/v1/predict",
                json={"casedescription": "dor abdominal"},
            )
        self.assertEqual(resp.status_code, 503)
        self.assertEqual(resp.json()["error_category"], "llama_unavailable")

    def test_llama_timeout(self) -> None:
        from serving.adapters.llamacpp_client import LlamaCppTimeoutError

        with patch(
            "serving.services.specialty_predict.chat_completion",
            side_effect=LlamaCppTimeoutError("timeout"),
        ):
            resp = self.client.post(
                "/v1/predict",
                json={"casedescription": "dor abdominal"},
            )
        self.assertEqual(resp.status_code, 504)
        self.assertEqual(resp.json()["error_category"], "llama_timeout")

    def test_malformed_model_output(self) -> None:
        with patch(
            "serving.services.specialty_predict.chat_completion",
            return_value=LlamaCppResult(
                content="not json at all",
                latency_ms=3.0,
            ),
        ):
            resp = self.client.post(
                "/v1/predict",
                json={"casedescription": "dor abdominal"},
            )
        self.assertEqual(resp.status_code, 502)
        self.assertEqual(resp.json()["error_category"], "malformed_output")

    def test_transport_error_string_not_abstention(self) -> None:
        """call_llama_cpp_chat REQUEST_ERROR must become 503, not abstention."""
        from teleconsultations.slm_benchmark_specialty_prompt import call_llama_cpp_chat

        def fake_call(**kwargs):
            return ("REQUEST_ERROR: connection refused", 1.0, False)

        with patch(
            "serving.adapters.llamacpp_client.call_llama_cpp_chat",
            side_effect=fake_call,
        ):
            # Hit real adapter path
            from serving.adapters import llamacpp_client as client_mod

            with self.assertRaises(client_mod.LlamaCppUnavailableError):
                client_mod.chat_completion(
                    llama_url=self.settings.llama_url,
                    messages=[{"role": "user", "content": "x"}],
                    timeout_s=1,
                    max_tokens=8,
                    temperature=0.0,
                    top_p=0.95,
                    top_k=40,
                )

        # Silence unused import warning in some linters
        self.assertTrue(callable(call_llama_cpp_chat))


class PrimaryTextUnitTests(unittest.TestCase):
    def test_matches_normalize_uppercase(self) -> None:
        from serving.services.primary_text import build_primary_text_from_fields

        text = build_primary_text_from_fields(
            doubts="duvida",
            casedescription="caso clinico",
        )
        self.assertEqual(text, "DUVIDA CASO CLINICO")


if __name__ == "__main__":
    unittest.main()
