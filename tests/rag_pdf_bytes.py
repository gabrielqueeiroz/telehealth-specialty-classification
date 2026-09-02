"""Minimal one-page PDF bytes for RAG tests (no official documents)."""


def simple_pdf_bytes(page_text: str) -> bytes:
    escaped = (
        page_text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    )
    stream = f"BT /F1 24 Tf 50 200 Td ({escaped}) Tj ET".encode("ascii")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        ),
        (
            f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream\nendobj\n"
        ),
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    header = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"
    body = header
    offsets = [0]
    for obj in objects:
        offsets.append(len(body))
        body += obj
    xref_start = len(body)
    xref = [b"xref\n0 6\n0000000000 65535 f \n"]
    for offset in offsets[1:]:
        xref.append(f"{offset:010d} 00000 n \n".encode("ascii"))
    trailer = (
        f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref_start}\n%%EOF\n"
    ).encode("ascii")
    return body + b"".join(xref) + trailer


def eligible_source_row(**overrides) -> dict:
    row = {
        "document_id": "fixture-official-manual",
        "title": "Fixture official manual",
        "authority": "EXAMPLE",
        "jurisdiction": "BR-national",
        "source_url": "https://example.invalid/fixture-manual",
        "document_type": "manual",
        "status": "active",
        "source_type": "official_guidance",
        "approved": True,
        "approved_by": "reviewer",
        "guidance_role": "complementary",
    }
    row.update(overrides)
    return row
