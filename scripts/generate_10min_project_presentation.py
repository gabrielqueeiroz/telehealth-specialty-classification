from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "slides"
OUT_FILE = OUT_DIR / "apresentacao_10min_pipeline_professores.pptx"


def add_title(slide, title, subtitle=""):
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.2), Inches(12.3), Inches(0.8))
    tf = tb.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    p.text = title
    p.font.bold = True
    p.font.size = Pt(30)
    p.font.color.rgb = RGBColor(18, 38, 66)
    if subtitle:
        sb = slide.shapes.add_textbox(Inches(0.5), Inches(0.92), Inches(12.3), Inches(0.45))
        sf = sb.text_frame
        sf.clear()
        sp = sf.paragraphs[0]
        sp.text = subtitle
        sp.font.size = Pt(15)
        sp.font.color.rgb = RGBColor(70, 85, 105)


def add_bullets(slide, items, left=0.6, top=1.45, width=6.2, height=5.5, font_size=20):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = item
        p.level = 0
        p.font.size = Pt(font_size)
        p.font.color.rgb = RGBColor(30, 41, 59)


def add_footer(slide, text):
    box = slide.shapes.add_textbox(Inches(0.5), Inches(7.05), Inches(12.3), Inches(0.3))
    tf = box.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    p.text = text
    p.alignment = PP_ALIGN.RIGHT
    p.font.size = Pt(10)
    p.font.color.rgb = RGBColor(100, 116, 139)


def add_picture_if_exists(slide, rel_path, left, top, width):
    p = ROOT / rel_path
    if p.is_file():
        slide.shapes.add_picture(str(p), Inches(left), Inches(top), width=Inches(width))
    else:
        ph = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(1.0))
        tf = ph.text_frame
        tf.text = f"[Figura não encontrada]\n{rel_path}"
        tf.paragraphs[0].font.size = Pt(11)
        tf.paragraphs[0].font.color.rgb = RGBColor(148, 163, 184)


def slide_problem(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(s, "1. Problema e Motivação", "Necessidade de apoio à triagem com segurança operacional")
    add_bullets(
        s,
        [
            "• Dados clínicos textuais heterogêneos e com variação temporal.",
            "• Risco de sugestão indevida em cenários de baixa confiança.",
            "• Objetivo prático: melhorar consistência sem impactar atendimento real.",
        ],
        left=0.6,
        top=1.6,
        width=6.1,
        height=2.4,
        font_size=18,
    )
    add_picture_if_exists(
        s,
        Path("teleconsultations/processed/eda_v2/stable_qualificacao/full_context/evolucao_mensal_registros_full.png"),
        left=0.8,
        top=4.0,
        width=12.0,
    )
    add_footer(s, "Snapshot full: 2024-06-21 a 2026-04-29 (UTC)")


def slide_objective(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(s, "2. Objetivo e Proposta", "Pipeline em shadow mode com rastreabilidade e evolução incremental")
    add_bullets(
        s,
        [
            "• Qualificar um pipeline robusto para recomendação de especialidade.",
            "• Comparar baseline clássico (RF + texto + CIAP) com trilha SLM + LoRA.",
            "• Manter governança experimental: baseline congelado e comparação justa.",
        ],
        left=0.7,
        top=1.7,
        width=6.4,
        height=4.8,
        font_size=19,
    )
    add_picture_if_exists(
        s,
        Path("docs/diagrams/pipeline_visao_geral_qualificacao.png"),
        left=7.1,
        top=1.8,
        width=5.6,
    )
    add_footer(s, "Obs.: se preferir, substituir por diagrama HTML já usado na qualificação")


def slide_dataset_pipeline(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(s, "3. Dataset e Pipeline", "Camadas de dados, pré-processamento e recorte para modelagem")
    add_bullets(
        s,
        [
            "• Fluxo de dados: Firestore -> raw -> internal -> research.",
            "• Pré-processamento: primary_text, normalização de rótulos e code_dict CIAP.",
            "• Coorte de modelagem: status completed + filtros de elegibilidade.",
        ],
        left=0.6,
        top=1.45,
        width=6.2,
        height=2.2,
        font_size=17,
    )
    add_picture_if_exists(
        s,
        Path("docs/diagrams/pipeline_camadas_dados_coortes_h.png"),
        left=0.6,
        top=3.0,
        width=6.2,
    )
    add_picture_if_exists(
        s,
        Path("docs/diagrams/pipeline_construcao_primary_text_h.png"),
        left=6.95,
        top=3.0,
        width=6.1,
    )
    add_footer(s, "Snapshot stable usado na rodada principal: 2025-01-03 a 2026-04-29 (UTC)")


def slide_methodology(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(s, "4. Metodologia", "Avaliação técnica + operacional em cenários complementares")
    add_bullets(
        s,
        [
            "• Cenarios Ax (A1, A3, A5, A6, A9) para ablação controlada.",
            "• Shadow mode com holdout temporal e política de fallback.",
            "• Métricas: accuracy, macro-F1, weighted-F1, top-3 e fallback_rate.",
            "• Explicabilidade: SHAP (RF/embeddings) e explicação operacional no SLM.",
        ],
        left=0.8,
        top=1.7,
        width=11.8,
        height=4.6,
        font_size=20,
    )
    add_footer(s, "Fontes: docs/RESULTADOS_TABELAS_COMPARATIVAS.md e docs/EXPERIMENTOS.md")


def slide_results_v1(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(s, "5. Resultados Oficiais — Pipeline v1 (shadow/modular)")
    add_bullets(
        s,
        [
            "• v1_stable_2025_01_to_2026_03_03: acc=0.711 | macro-F1=0.455 | top3=0.855 | fallback=0.375",
            "• v2_stable_from_2025_01 (referência de protocolo igual): acc=0.735 | macro-F1=0.482 | top3=0.868 | fallback=0.356",
            "• Leitura: recorte estável + calibração melhoram consistência sem aumentar fallback.",
            "• Ax temporal: A6 mantém desempenho de A5 com fallback_rate=0.184 (camada de segurança).",
        ],
        left=0.6,
        top=1.55,
        width=12.0,
        height=2.8,
        font_size=17,
    )
    add_picture_if_exists(
        s,
        Path("teleconsultations/processed/eda_v2/stable_qualificacao/status_mensal_empilhado.png"),
        left=0.7,
        top=4.15,
        width=6.1,
    )
    add_picture_if_exists(
        s,
        Path("teleconsultations/processed/eda_v2/stable_qualificacao/especialidades_cumulativo.png"),
        left=6.95,
        top=4.15,
        width=5.9,
    )
    add_footer(s, "Números: docs/RESULTADOS_TABELAS_COMPARATIVAS.md")


def slide_results_v2(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(s, "6. Resultados Oficiais — v2 SLM + LoRA")
    add_bullets(
        s,
        [
            "• Qwen2.5-3B + LoRA (full): macro-F1=0.7146 | weighted-F1=0.8258 | fallback=0.0000 | p95=8885 ms.",
            "• Qwen2.5-3B + LoRA (GPU): macro-F1=0.7146 | weighted-F1=0.8258 | p95=2269 ms.",
            "• Phi-3.5-mini + LoRA: desempenho insuficiente na rodada (reprovado).",
            "• Embeddings + RF + SHAP (exploratório): macro-F1=0.3990 | weighted-F1=0.6738 | p95=62 ms.",
        ],
        left=0.7,
        top=1.6,
        width=12.0,
        height=3.5,
        font_size=17,
    )
    add_bullets(
        s,
        [
            "• Decisão da rodada: promover Qwen + LoRA como trilha principal.",
            "• SHAP concluído no caminho embeddings+RF para interpretação técnica.",
        ],
        left=0.9,
        top=5.35,
        width=11.5,
        height=1.2,
        font_size=16,
    )
    add_footer(s, "Números: docs/MATRIZ_RESULTADOS_RODADA.md (Snapshot da rodada atual)")


def slide_conclusion(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(s, "7. Conclusão, Riscos e Próximos Passos")
    add_bullets(
        s,
        [
            "Conclusão",
            "• Pipeline qualificado com baseline robusto e trilha v2 validada.",
            "",
            "Riscos (monitorados)",
            "• Drift temporal, desbalanceamento entre classes e calibragem de confiança.",
            "• Dependência de qualidade do texto clínico para performance.",
            "",
            "Próximos passos",
            "• Comparação final v1 vs v2 no mesmo protocolo de produção.",
            "• Expandir explicabilidade para classes críticas e governança de risco.",
            "• [LACUNA] Inserir decisão operacional final do projeto (quando houver).",
        ],
        left=0.8,
        top=1.6,
        width=11.9,
        height=5.6,
        font_size=18,
    )
    add_footer(s, "Tempo estimado: 10 minutos | Versão para grupo de professores")


def slide_cover(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(
        s,
        "Qualificação do Pipeline de Triagem em Teleconsultas",
        "Apresentação executiva (10 minutos) — projeto com professores",
    )
    add_bullets(
        s,
        [
            "Estrutura",
            "• Problema e motivação",
            "• Objetivo e proposta",
            "• Dataset e pipeline",
            "• Metodologia",
            "• Resultados oficiais (v1 e v2 SLM+LoRA)",
            "• Conclusão, riscos e próximos passos",
        ],
        left=0.9,
        top=1.8,
        width=6.7,
        height=4.8,
        font_size=22,
    )
    add_picture_if_exists(
        s,
        Path("docs/diagrams/pipeline_camadas_dados_coortes_v2.png"),
        left=7.2,
        top=1.9,
        width=5.2,
    )
    add_footer(s, "Snapshot de dados reportado no deck: até 2026-04-29 (UTC)")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width = Inches(13.33)
    prs.slide_height = Inches(7.5)

    slide_cover(prs)
    slide_problem(prs)
    slide_objective(prs)
    slide_dataset_pipeline(prs)
    slide_methodology(prs)
    slide_results_v1(prs)
    slide_results_v2(prs)
    slide_conclusion(prs)

    prs.save(OUT_FILE)
    print(f"Deck gerado em: {OUT_FILE}")


if __name__ == "__main__":
    main()
