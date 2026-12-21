Swagger UI and ReDoc files for `/docs` and `/redoc`, served by the API itself so the pages work on a
network without internet (FastAPI's defaults load them from a public CDN).

- swagger-ui-dist 5.36.0 (`swagger-ui-bundle.js`, `swagger-ui.css`, `favicon-32x32.png`), Apache-2.0: LICENSE.swagger-ui
- redoc 2.5.4 (`redoc.standalone.js`), MIT: LICENSE.redoc

To update: `npm pack swagger-ui-dist@5 redoc@2`, unpack, copy the same files here.
