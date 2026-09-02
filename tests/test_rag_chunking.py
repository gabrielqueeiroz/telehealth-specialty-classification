"""Structure-aware chunking (synthetic fixtures, no network)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rag.chunk.assemble import chunks_from_sections
from rag.chunk.config import ChunkingConfig
from rag.chunk.filters import (
    UNRELATED_PORTARIA,
    filter_ratc_span,
    skip_empty_pages,
    skip_graphic_pages,
)
from rag.chunk.ids import make_chunk_id
from rag.chunk.normalize import join_linebreak_hyphens, normalize_whitespace
from rag.chunk.pipeline import chunk_pages
from rag.chunk.persist import write_chunks
from rag.chunk.segment_manual import segment_numbered_manual
from rag.chunk.segment_ratc import segment_ratc
from rag.chunk.types import PageText, Section
from rag.parsing.model import ParsedPage
from rag.sources.schema import REGISTRY_VERSION
from rag.sources.validation import validate_registry
from tests.rag_pdf_bytes import eligible_source_row


def _doc(**overrides):
    row = eligible_source_row(
        document_id="gm-ms-portaria-10341-2026-ratc",
        guidance_role="normative",
        document_type="information_model",
        title="Portaria GM/MS nº 10.341",
    )
    row.update(overrides)
    return validate_registry(
        {"registry_version": REGISTRY_VERSION, "documents": [row]}
    ).documents[0]


RATC_P1 = """\
PORTARIA GM/MS Nº 10.339, DE 12 DE MARÇO DE 2026
texto alheio SAMU
PORTARIA GM/MS Nº 10.340, DE 12 DE MARÇO DE 2026
texto alheio UTI
PORTARIA GM/MS Nº 10.341, DE 12 DE MARÇO DE 2026
Altera a Portaria de Consolidação para instituir o RATC e o RELC.
Art. 1º Fica instituído o RATC, na forma do Anexo XXXIX, e menciona RELC.
ANEXO I
MODELO DE INFORMAÇÃO PARA REGISTRO DE ATENDIMENTO VIA TELECONSULTORIA - RATC
Art. 2º O Registro conterá o relato do caso clínico, contendo informações relevantes, tais como:
a) sinais e sintomas;
b) histórico clínico;
c) resultados de exames, se houver;
d) tratamentos em curso;
e) evolução clínica; e
f) demais observações pertinentes ao caso.
"""

RATC_P2 = """\
Art. 3º Orientações do teleconsultor sem caráter de prescrição direta ao paciente.
ANEXO II
MODELO DE INFORMAÇÃO DE RESULTADO DE EXAME COM LAUDO CLÍNICO - RELC
Art. 1º O RELC compreende o registro padronizado do laudo.
PORTARIA GM/MS Nº 10.342, DE 13 DE MARÇO DE 2026
Comitê de Governança Digital
"""

MANUAL = """\
front matter catalog ISBN 978-00-000-0000-0

SUMÁRIO
2.1    Motivação ......................................................................................................17

2 MONTAGEM DA SOLICITAÇÃO
2.1 Motivação
Texto sobre dúvida real e aprendizado.

2.1.1 Casos pessoais / teleconsulta
Texto sobre teleconsulta versus teleconsultoria.

2.2 Foco Principal e Focos Secundários
Texto sobre clareza da solicitação.

2.2.1 Escopo
Texto sobre escopo AB/APS.

2.3 Enfoque
Texto sobre diagnóstico e promoção.

2.4 Formato
Texto sobre formato síncrono e assíncrono.
"""


class NormalizeTests(unittest.TestCase):
    def test_whitespace_and_line_endings(self) -> None:
        text = "foo  \r\n\r\n\r\nbar\t\tbaz  "
        self.assertEqual(normalize_whitespace(text), "foo\n\nbar baz")

    def test_safe_dehyphenation(self) -> None:
        self.assertEqual(join_linebreak_hyphens("ges-\ntores"), "gestores")
        self.assertEqual(join_linebreak_hyphens("Nacio-\nnal"), "Nacional")
        self.assertEqual(
            join_linebreak_hyphens("PRÉ-\nHOSPITALAR"), "PRÉ-HOSPITALAR"
        )


class FilterTests(unittest.TestCase):
    def test_empty_pages_skipped(self) -> None:
        pages = (
            PageText(1, "conteúdo suficiente para página"),
            PageText(2, "  \n"),
            PageText(3, "mais conteúdo textual aqui"),
        )
        kept, skipped = skip_empty_pages(pages)
        self.assertEqual(skipped, (2,))
        self.assertEqual([p.page_number for p in kept], [1, 3])

    def test_ratc_span_drops_unrelated_portarias_keeps_relc_mention(self) -> None:
        pages = (PageText(1, RATC_P1), PageText(2, RATC_P2))
        filtered = filter_ratc_span(pages)
        blob = "\n".join(p.text for p in filtered)
        self.assertIn("10.341", blob)
        self.assertIn("RELC", blob)
        self.assertIn("relato do caso clínico", blob)
        self.assertNotIn("10.339", blob)
        self.assertNotIn("10.340", blob)
        self.assertNotIn("10.342", blob)
        self.assertNotIn("Comitê de Governança Digital", blob)
        self.assertNotIn("registro padronizado do laudo", blob)
        self.assertIsNone(UNRELATED_PORTARIA.search(blob))

    def test_graphic_pages_skipped(self) -> None:
        soup = "\n".join(["[Senão]"] * 10) + "\nFigura 1 - fluxo\njusti/f_icativa\n/f_icação"
        pages = (
            PageText(1, "conteúdo textual suficiente da introdução da teleconsultoria"),
            PageText(2, soup),
        )
        kept, skipped = skip_graphic_pages(pages)
        self.assertEqual(skipped, (2,))
        self.assertEqual([p.page_number for p in kept], [1])


class SegmentTests(unittest.TestCase):
    def test_ratc_keeps_list_with_governing_article(self) -> None:
        pages = filter_ratc_span((PageText(1, RATC_P1), PageText(2, RATC_P2)))
        sections = segment_ratc(pages)
        art2 = next(s for s in sections if s.section.startswith("Art. 2"))
        self.assertEqual(art2.section, "Art. 2º")
        self.assertIn("relato do caso clínico", art2.text)
        self.assertIn("a) sinais e sintomas", art2.text)
        self.assertIn("e) evolução clínica", art2.text)
        self.assertTrue(art2.atomic)
        self.assertEqual(art2.page_start, 1)

    def test_manual_numbered_headings_and_path(self) -> None:
        pages = (PageText(1, MANUAL),)
        sections = segment_numbered_manual(pages)
        montagem_paths = [s.section_path for s in sections if "2.1 Motivação" in s.section]
        self.assertTrue(montagem_paths)
        self.assertTrue(any("2 MONTAGEM" in path for path in montagem_paths))
        self.assertFalse(any(s.section.startswith("2 MONTAGEM") for s in sections))
        escopo = next(s for s in sections if "2.2.1" in s.section)
        self.assertIn("2.2", escopo.section_path)
        self.assertIn("2.2.1", escopo.section_path)
        self.assertIn("Escopo", escopo.section_path)
        self.assertGreaterEqual(escopo.page_start, 1)
        self.assertGreaterEqual(escopo.page_end, escopo.page_start)

    def test_telerregulation_numbered_hierarchy(self) -> None:
        text = """\
2 TELERREGULAÇÃO
Introdução da telerregulação.

2.1 Avaliação da Solicitação
Texto da avaliação.

2.1.1 Escopo
Texto de escopo.

2.1.2 Casos Pessoais/Teleconsulta
Texto de casos pessoais.

2.1.3 Formato
Texto de formato.

2.1.4 Profissional Solicitante x Enfoque
Texto de enfoque.

2.1.5 Foco Principal e Focos Secundários
Texto de focos.

2.1.6 Classificação
Texto de classificação.
"""
        sections = segment_numbered_manual((PageText(1, text),))
        labels = [s.section for s in sections]
        self.assertTrue(any(s.startswith("2 TELERREGULAÇÃO") for s in labels))
        self.assertTrue(any("2.1 Avaliação da Solicitação" in s for s in labels))
        classificacao = next(s for s in sections if "2.1.6" in s.section)
        self.assertIn("2 TELERREGULAÇÃO", classificacao.section_path)
        self.assertIn("2.1 Avaliação da Solicitação", classificacao.section_path)
        self.assertIn("2.1.6 Classificação", classificacao.section_path)

    def test_footnotes_and_grade_cells_are_not_headings(self) -> None:
        text = """\
INTRODUÇÃO
Texto introdutório longo o bastante para permanecer como capítulo.

1 Agentes de saúde, técnicos de saúde, profissionais de nível superior, profissionais de apoio e gestores em saúde.
2 Redefine e amplia o Programa Telessaúde Brasil, que passa a ser denominado Programa Nacional.

LEITURA DA RESPOSTA
Texto sobre leitura.

3.1 Resposta Direta à Teleconsultoria Assíncrona
Parágrafo da resposta direta.

1 A Benefícios superam claramente riscos e encargos.
1 B Benefícios superam claramente riscos.
2 C Benefícios parecem superar riscos.

3.2 Contextualização Estruturada
Parágrafo da contextualização estruturada.
"""
        sections = segment_numbered_manual((PageText(1, text),))
        labels = [s.section for s in sections]
        self.assertFalse(any(s.startswith("1 Agentes") for s in labels))
        self.assertFalse(any(s.startswith("1 A") for s in labels))
        self.assertFalse(any(s == "2 C" or s.startswith("2 C ") for s in labels))
        contextualizacao = next(s for s in sections if "3.2" in s.section)
        self.assertIn("LEITURA DA RESPOSTA", contextualizacao.section_path)
        self.assertNotIn("1 A", contextualizacao.section_path)
        self.assertNotIn("Agentes", contextualizacao.section_path)

    def test_isbn_fragment_is_not_a_heading(self) -> None:
        text = """\
REFERÊNCIAS
BRASIL. Ministério da Saúde. Manual de telessaúde. 2013.
9 788533 420107
"""
        sections = segment_numbered_manual((PageText(1, text),))
        labels = [s.section for s in sections]
        self.assertFalse(any("788533" in s for s in labels))
        self.assertTrue(any(s == "REFERÊNCIAS" for s in labels))

    def test_toc_wrap_and_letter_soup_are_not_headings(self) -> None:
        text = """\
INTRODUÇÃO
Texto introdutório da teleconsultoria com corpo suficiente.

3.3 Exemplos Concretos de Atividades no Contexto do Solicitante: atribu-

2.1 Motivação
Texto da motivação.

I R B O
texto de ficha que não é título.
"""
        sections = segment_numbered_manual((PageText(1, text),))
        labels = [s.section for s in sections]
        self.assertFalse(any("3.3" in s for s in labels))
        self.assertFalse(any("I R B O" in s for s in labels))
        self.assertTrue(any("2.1 Motivação" in s for s in labels))

    def test_mixed_figure_and_prose_page_kept(self) -> None:
        prose = (
            "A primeira etapa da telerregulação de uma teleconsultoria é a avaliação "
            "da solicitação, que fornecerá subsídios ao Telerregulador. "
        ) * 8
        page = f"2.1 Avaliação da Solicitação\n{prose}\nPro/f_issional solicitante\nClassi/f_icação"
        kept, skipped = skip_graphic_pages((PageText(22, page),))
        self.assertEqual(skipped, ())
        self.assertEqual(len(kept), 1)


class AssembleTests(unittest.TestCase):
    def test_deterministic_ids_and_order(self) -> None:
        document = _doc()
        pages = (ParsedPage(1, RATC_P1), ParsedPage(2, RATC_P2))
        first = chunk_pages(pages, document)
        second = chunk_pages(pages, document)
        self.assertEqual(
            [c.chunk_id for c in first.chunks],
            [c.chunk_id for c in second.chunks],
        )
        self.assertEqual(
            [c.section_path for c in first.chunks],
            [c.section_path for c in second.chunks],
        )
        self.assertGreaterEqual(len(first.chunks), 2)

    def test_long_section_splits_deterministically(self) -> None:
        document = _doc(
            document_id="ms-ufrgs-manual-telessaude-solicitacao-2013",
            document_type="teleconsultation_request_protocol",
            guidance_role="complementary",
        )
        para = "Parágrafo sobre telessaúde na APS. " * 4
        text = "2.1 Motivação\n" + "\n\n".join([para] * 8)
        config = ChunkingConfig(
            target_min_chars=80,
            target_max_chars=200,
            hard_max_chars=400,
            overlap_chars=20,
        )
        first = chunk_pages((ParsedPage(1, text),), document, config=config)
        second = chunk_pages((ParsedPage(1, text),), document, config=config)
        self.assertGreater(len(first.chunks), 1)
        self.assertEqual(
            [c.chunk_id for c in first.chunks],
            [c.chunk_id for c in second.chunks],
        )
        self.assertTrue(all(c.split_count == len(first.chunks) for c in first.chunks))
        self.assertTrue(all(c.page_start == 1 and c.page_end == 1 for c in first.chunks))
        over = [c for c in first.chunks if c.char_count > config.hard_max_chars]
        self.assertEqual(over, [])
        self.assertTrue(all(c.section == first.chunks[0].section for c in first.chunks))

    def test_oversized_paragraph_respects_hard_max(self) -> None:
        document = _doc(
            document_id="ms-ufrgs-manual-telessaude-solicitacao-2013",
            document_type="teleconsultation_request_protocol",
            guidance_role="complementary",
        )
        text = "2.1 Motivação\n" + ("Frase objetiva sobre a solicitação. " * 40)
        config = ChunkingConfig(
            target_max_chars=120,
            hard_max_chars=180,
            overlap_chars=0,
        )
        result = chunk_pages((ParsedPage(1, text),), document, config=config)
        self.assertGreater(len(result.chunks), 1)
        self.assertTrue(
            all(c.char_count <= config.hard_max_chars for c in result.chunks)
        )

    def test_atomic_list_not_split_from_requirement(self) -> None:
        document = _doc()
        result = chunk_pages(
            (ParsedPage(1, RATC_P1), ParsedPage(2, RATC_P2)), document
        )
        joined = "\n".join(c.text for c in result.chunks)
        self.assertIn("10.341", joined)
        self.assertIn("RATC", joined)
        self.assertNotIn("10.339", joined)
        self.assertNotIn("10.340", joined)
        self.assertNotIn("10.342", joined)
        self.assertNotIn("Comitê de Governança Digital", joined)
        art2 = next(c for c in result.chunks if "Art. 2" in c.section)
        self.assertIn("a) sinais e sintomas", art2.text)
        self.assertIn("relato do caso clínico", art2.text)
        self.assertTrue(
            all(1 <= c.page_start <= c.page_end <= 2 for c in result.chunks)
        )

    def test_no_network_access(self) -> None:
        document = _doc()

        def _blocked(*_args, **_kwargs):
            raise AssertionError("network access is not allowed during chunking")

        with patch("socket.socket", _blocked):
            result = chunk_pages(
                (ParsedPage(1, RATC_P1), ParsedPage(2, RATC_P2)), document
            )
        self.assertGreaterEqual(len(result.chunks), 1)

    def test_chunk_id_changes_with_text(self) -> None:
        a = make_chunk_id(
            document_id="doc",
            section_path="s",
            split_index=0,
            text="alpha",
            config_id="chunk_v1",
        )
        b = make_chunk_id(
            document_id="doc",
            section_path="s",
            split_index=0,
            text="beta",
            config_id="chunk_v1",
        )
        self.assertNotEqual(a, b)
        self.assertFalse(a.startswith("{"))

    def test_hard_max_exception_flag_for_atomic(self) -> None:
        document = _doc()
        long_list = "a) item; " * 200
        section = Section(
            section="Art. 2º",
            section_path="ANEXO I > Art. 2º",
            text="relato do caso clínico:\n" + long_list,
            page_start=1,
            page_end=1,
            atomic=True,
        )
        config = ChunkingConfig(hard_max_chars=100, target_max_chars=80)
        chunks = chunks_from_sections((section,), document, config)
        self.assertEqual(len(chunks), 1)
        self.assertTrue(chunks[0].exceeds_max_atomic)
        self.assertGreater(chunks[0].char_count, config.hard_max_chars)


class PersistTests(unittest.TestCase):
    def test_jsonl_written_under_parsed(self) -> None:
        document = _doc()
        result = chunk_pages(
            (ParsedPage(1, RATC_P1), ParsedPage(2, RATC_P2)), document
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = write_chunks(result, repo_root=root)
            self.assertTrue(path.as_posix().replace("\\", "/").endswith(
                "rag/parsed/gm-ms-portaria-10341-2026-ratc/chunks.jsonl"
            ))
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line
            ]
            self.assertEqual(len(rows), len(result.chunks))
            gitignore = (
                Path(__file__).resolve().parent.parent / ".gitignore"
            ).read_text(encoding="utf-8")
            self.assertIn("rag/parsed/**", gitignore)


if __name__ == "__main__":
    unittest.main()
