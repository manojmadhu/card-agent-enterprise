"""/docs and /redoc must work without internet: no CDN links, assets served by the API."""


def test_docs_pages_use_bundled_assets(client):
    for path in ("/docs", "/redoc"):
        html = client.get(path).text
        assert "cdn.jsdelivr.net" not in html and "fonts.googleapis" not in html, path
        assert "/docs-assets/" in html and "/openapi.json" in html, path
    for asset in ("swagger-ui-bundle.js", "swagger-ui.css", "redoc.standalone.js", "favicon-32x32.png"):
        r = client.get(f"/docs-assets/{asset}")
        assert r.status_code == 200 and len(r.content) > 500, asset
    spec = client.get("/openapi.json").json()["paths"]
    assert "/v1/ai/config" in spec and "/v1/ai/test" in spec and "/v1/access/keys" in spec
    assert "/v1/cards/{family_id}/references/{ref_id}/layout" in spec
    assert "/docs-assets/swagger-ui.css" not in spec
