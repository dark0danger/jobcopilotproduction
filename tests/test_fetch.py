"""Tests for CV upload decoding and job page HTML parsing."""

import pytest

from infra.fetch import fetch_job_from_url, parse_job_html, read_uploaded_cv


def test_parse_job_html_prefers_json_ld():
    html = """
    <html>
      <head>
        <title>Ignored title</title>
        <script type="application/ld+json">
          {
            "@type": "JobPosting",
            "title": "Backend Engineer",
            "hiringOrganization": {"name": "Nile Tech"},
            "description": "<p>We build APIs in Python and FastAPI with PostgreSQL and Docker in production.</p>"
          }
        </script>
      </head>
      <body><nav>Menu</nav><p>Noise</p></body>
    </html>
    """
    title, company, text = parse_job_html(html, "https://example.com/jobs/1")
    assert title == "Backend Engineer"
    assert company == "Nile Tech"
    assert "Python and FastAPI" in text
    assert "<p>" not in text


def test_parse_job_html_falls_back_to_meta_and_body():
    html = """
    <html>
      <head>
        <meta property="og:title" content="ML Engineer" />
        <meta property="og:site_name" content="Northwind" />
        <style>.x { color: red; }</style>
      </head>
      <body>
        <script>console.log("skip")</script>
        <div>Build RAG pipelines in Python with LangGraph and Docker for enterprise teams.</div>
      </body>
    </html>
    """
    title, company, text = parse_job_html(html, "https://northwind.test/role")
    assert title == "ML Engineer"
    assert company == "Northwind"
    assert "RAG pipelines" in text
    assert "console.log" not in text
    assert "color: red" not in text


def test_fetch_job_rejects_bad_url():
    with pytest.raises(ValueError, match="http://"):
        fetch_job_from_url("ftp://example.com/job")


def test_read_uploaded_cv_decodes_text():
    assert read_uploaded_cv("cv.txt", b"  Omar Khaled\nPython  ") == "Omar Khaled\nPython"
    with pytest.raises(ValueError, match="empty"):
        read_uploaded_cv("cv.txt", b"   ")
