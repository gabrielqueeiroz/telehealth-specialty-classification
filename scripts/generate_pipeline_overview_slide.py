from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


def add_block(slide, title, bullets, left, top, width, height, fill_rgb):
    shape = slide.shapes.add_shape(1, left, top, width, height)  # MSO_SHAPE.RECTANGLE
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor(*fill_rgb)
    shape.line.color.rgb = RGBColor(200, 210, 224)

    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True

    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.bold = True
    p0.font.size = Pt(20)
    p0.font.color.rgb = RGBColor(20, 30, 50)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = b
        p.level = 0
        p.font.size = Pt(14)
        p.font.color.rgb = RGBColor(35, 45, 65)


def main():
    out_dir = Path("docs/slides")
    out_dir.mkdir(parents=True, exist_ok=True)

    prs = Presentation()
    prs.slide_width = Inches(13.33)
    prs.slide_height = Inches(7.5)
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank

    # Title
    title = slide.shapes.add_textbox(Inches(0.5), Inches(0.2), Inches(12.3), Inches(0.7))
    ttf = title.text_frame
    ttf.clear()
    p = ttf.paragraphs[0]
    p.text = "Pipeline de Triagem em Saúde Digital (Visão Geral)"
    p.font.size = Pt(30)
    p.font.bold = True
    p.font.color.rgb = RGBColor(18, 38, 66)
    p.alignment = PP_ALIGN.LEFT

    subtitle = slide.shapes.add_textbox(Inches(0.5), Inches(0.88), Inches(12.3), Inches(0.45))
    stf = subtitle.text_frame
    stf.text = "Resumo para qualificação: descrição, problema, objetivo e metodologia"
    stf.paragraphs[0].font.size = Pt(15)
    stf.paragraphs[0].font.color.rgb = RGBColor(70, 85, 105)

    # Grid blocks
    add_block(
        slide,
        "Descrição",
        [
            "Pipeline para apoio à recomendação de especialidade em teleconsultas.",
            "Execução em shadow mode, sem impacto no atendimento real.",
        ],
        Inches(0.5),
        Inches(1.45),
        Inches(6.25),
        Inches(2.55),
        (231, 244, 255),
    )
    add_block(
        slide,
        "Problema",
        [
            "Dados clínicos heterogêneos, com ruído e variação temporal.",
            "Necessidade de reduzir risco de sugestão indevida (fallback).",
        ],
        Inches(6.85),
        Inches(1.45),
        Inches(6.0),
        Inches(2.55),
        (255, 244, 230),
    )
    add_block(
        slide,
        "Objetivo",
        [
            "Qualificar uma arquitetura robusta e auditável para suporte à triagem.",
            "Comparar baseline clássico (RF) com evolução SLM + LoRA.",
        ],
        Inches(0.5),
        Inches(4.1),
        Inches(6.25),
        Inches(2.55),
        (235, 252, 238),
    )
    add_block(
        slide,
        "Metodologia",
        [
            "Coleta e organização em camadas: raw -> internal -> research.",
            "Pré-processamento: primary_text, extração CIAP e normalização de rótulos.",
            "Avaliação em cenários modulares e shadow mode com métricas operacionais.",
        ],
        Inches(6.85),
        Inches(4.1),
        Inches(6.0),
        Inches(2.55),
        (243, 240, 255),
    )

    out_path = out_dir / "pipeline_visao_geral_qualificacao_slide.pptx"
    prs.save(out_path)
    print(f"Slide gerado em: {out_path}")


if __name__ == "__main__":
    main()
