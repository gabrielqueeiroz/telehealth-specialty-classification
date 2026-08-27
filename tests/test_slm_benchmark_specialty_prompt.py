import unittest

from teleconsultations.slm_benchmark_specialty_prompt import (
    ENVELOPE_KIND,
    PROMPT_VERSION,
    build_chat_messages,
    build_system_content,
    completion_url_to_chat_url,
    infer_chat_template_family,
    strip_specialty_output,
)


class SlmBenchmarkSpecialtyPromptTests(unittest.TestCase):
    def test_shared_messages_include_all_specialties(self):
        vocab = ["Cardiologia", "Dermatologia", "Reumatologia Adulto"]
        msgs = build_chat_messages(primary_text="dor toracica", specialty_list=vocab)
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertIn("Reumatologia Adulto", msgs[0]["content"])
        self.assertIn("Sem sugestao", msgs[0]["content"])
        self.assertEqual(msgs[1]["role"], "user")
        self.assertIn("dor toracica", msgs[1]["content"])

    def test_gemma_merges_system_into_user(self):
        vocab = ["Cardiologia"]
        msgs = build_chat_messages(
            primary_text="dor toracica",
            specialty_list=vocab,
            model_id="google/gemma-2-2b-it",
        )
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0]["role"], "user")
        self.assertIn("Cardiologia", msgs[0]["content"])
        self.assertIn("dor toracica", msgs[0]["content"])

        url = completion_url_to_chat_url("http://127.0.0.1:8081/completion")
        self.assertEqual(url, "http://127.0.0.1:8081/v1/chat/completions")

    def test_chat_template_family_labels(self):
        self.assertEqual(infer_chat_template_family("gemma2_2b_q4"), "gemma2")
        self.assertEqual(infer_chat_template_family("qwen2.5_3b_q4"), "qwen2")
        self.assertEqual(infer_chat_template_family("mistral_7b_q4"), "mistral")

    def test_strip_markdown_fences(self):
        raw = "```\n```\nDermatologia"
        self.assertEqual(strip_specialty_output(raw), "Dermatologia")

    def test_constants(self):
        self.assertEqual(PROMPT_VERSION, "specialty_chat_json_v3")
        self.assertEqual(ENVELOPE_KIND, "gguf_native_chat_template")


if __name__ == "__main__":
    unittest.main()
