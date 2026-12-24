# Deploy the API and web console as Docker images (Qdrant not included)

Two images: **cardagent-api** (FastAPI, port 8080) and **card-agent-console** (React, port 8081).
Qdrant is not part of this deployment: the API connects to your existing Qdrant (v1.18.x).

Branches: API `feature/docker-images` (`feature/ai-field-layout` plus these deployment files), console `feature/docker-images`. Deploy them together.
All commands are one line, so they work in PowerShell and in bash.

**The browser calls the API directly.** Two addresses must therefore be right:

| Address | Where it is set | When |
|---|---|---|
| API, as the user's browser reaches it | `VITE_API_BASE` | at console **build** time; changing it means rebuilding the console |
| Console, as typed in the browser | `CONSOLE_URL` in `.env` (API CORS) | at run time |

The examples use server `10.0.0.5`. To try it on one PC, use `localhost`.

## 1. Build the API image
```bash
git clone -b feature/docker-images https://github.com/manojmadhu/card-agent-enterprise.git
cd card-agent-enterprise
docker build -f deploy/Dockerfile -t cardagent-api:1.0.0 .
cd ..
```
The first build needs internet: it downloads and converts the DINOv2 model unless
`models/dinov2/dinov2_vits14.onnx` is already in the folder.

## 2. Build the console image
```bash
git clone -b feature/docker-images https://github.com/manojmadhu/card-agent-web.git
cd card-agent-web
docker build -f deploy/Dockerfile -t card-agent-console:1.0.0 --build-arg VITE_API_BASE=http://10.0.0.5:8080 .
cd ..
```

## 3. Move the images to the server
Skip this if you built on the server.
```bash
docker save -o card-agent-images.tar cardagent-api:1.0.0 card-agent-console:1.0.0
# copy the file to the server, then on the server:
docker load -i card-agent-images.tar
```
With a private registry, use `docker tag` / `docker push` instead and put the full names in the compose file.
Keep the registry private.

## 4. Create the server folder
Make a folder `card-agent` on the server and copy two files from this repo into it:

| From | To |
|---|---|
| [`deploy/images/docker-compose.yml`](../deploy/images/docker-compose.yml) | `docker-compose.yml` |
| [`deploy/images/.env.example`](../deploy/images/.env.example) | `.env`, then fill it in (never commit it) |

This is separate from `deploy/docker-compose.yml`, which builds from source and includes Qdrant.

For access from other machines: `CONSOLE_URL=http://10.0.0.5:8081` and `PUBLISH_ADDR=0.0.0.0`.

**Always set `CARDAGENT_ADMIN_TOKEN` to a new value.** `config/settings.yaml` in the public repo contains a
default admin token; the value in `.env` replaces it.

### Which QDRANT_URL?
| Where Qdrant runs | `QDRANT_URL` |
|---|---|
| Another server | `http://<qdrant-server>:6333` |
| Same PC, Docker Desktop (`cardagent-qdrant` from SETUP_WINDOWS.md) | `http://host.docker.internal:6333` |
| Same Linux server, in a container | `http://cardagent-qdrant:6333`, and connect the network in step 6 |

On Linux, a Qdrant published on `127.0.0.1:6333` is not reachable through `host.docker.internal`.

## 5. Arabic OCR model (once)
Run in the `card-agent` folder, with internet. Without it, only Latin text is read.
```bash
docker run --rm -u 0 -v "${PWD}/models/paddleocr:/out" cardagent-api:1.0.0 python tools/download_ocr_models.py --to /out
```
No internet on the server: run it on another PC and copy `models/paddleocr` over.

## 6. Start
```bash
docker compose up -d
docker network connect card-agent_default cardagent-qdrant    # only for Qdrant in a container on the same Linux server
docker compose ps
```

## 7. Check
```bash
curl http://localhost:8080/health/ready      # PowerShell: curl.exe. Expect "status":"ready"
```
Open the console (`CONSOLE_URL`), click **Sign in**, and enter `CARDAGENT_ADMIN_TOKEN`.

From other machines, open ports 8080 and 8081 in the firewall for trusted hosts only. Traffic, including the
admin token and card photos, is plain HTTP: put TLS in front of both before production. With HTTPS, rebuild the
console with the `https://` API address and update `CONSOLE_URL`.

## Moving from an existing (non-Docker) install
Cards, vectors and history are in Qdrant, but photos are on disk. Copy them once, for each of
`reference_store`, `run_store` and `evaluations`:
```bash
docker run --rm -u 0 -v "<path to card-agent-enterprise>/data/reference_store:/src:ro" -v card-agent_reference_store:/dst cardagent-api:1.0.0 sh -c "cp -a /src/. /dst/ && chown -R 10001 /dst"
```
The image uses the DINOv2 matcher. If your Qdrant was filled with the `classic` matcher, add
`CARDAGENT_EMBEDDER__KIND: classic` and `CARDAGENT_EMBEDDER__SIMILARITY_FLOOR: "0.55"` to the API environment,
or re-embed ([OPERATIONS.md](OPERATIONS.md) §3).

## Handle more requests at once
Set `API_WORKERS` in `.env` and run `docker compose up -d`. The workers are processes in the same container that
share port 8080; each also handles several requests in parallel. Each loads its own copy of the models, so memory
grows with the number. Start with 2 on up to 4 CPU cores and 3-4 on 8 or more, and keep a higher number only if
cards per minute rise in your own test (`docker stats` shows CPU and memory). Workers do not add CPU power: when
the CPU is full, add cores or a GPU. A client that reuses one connection stays on one worker, so a backend that
sends many cards should use several connections.

## Update and roll back
Build with a new tag (for example `1.0.1`), load it on the server, change `API_TAG` / `CONSOLE_TAG` in `.env`,
and run `docker compose up -d`. To roll back, restore the old tag and run it again.
Do not use `docker compose down -v`: it deletes the photo volumes.

## GPU server (NVIDIA T4)
Build with `-f deploy/Dockerfile.gpu -t cardagent-api:1.0.0-gpu`, set `API_TAG=1.0.0-gpu`, use `python3` instead of
`python` in step 5, and add to the `api` service (the host needs the NVIDIA Container Toolkit):
```yaml
    environment:        # add to the existing block
      CARDAGENT_EMBEDDER__ONNX_PROVIDERS: '["CUDAExecutionProvider", "CPUExecutionProvider"]'
    deploy:
      resources:
        reservations:
          devices: [{driver: nvidia, count: 1, capabilities: [gpu]}]
```

## Troubleshooting
| Symptom | Fix |
|---|---|
| `api` keeps restarting, log says `qdrant unreachable` | Wrong `QDRANT_URL` or API key. Inside a container `127.0.0.1` is the container itself |
| Log says `built with embedder …` | Matcher mismatch, see "Moving from an existing install" |
| Console opens but shows the API as unreachable | `VITE_API_BASE` is wrong (rebuild), port 8080 is blocked, or `CONSOLE_URL` differs from the address bar (`localhost` ≠ `127.0.0.1`) |
| Changed `.env`, no effect | Run `docker compose up -d` (a `restart` does not re-read `.env`) |

Logs: `docker compose logs -f api`

## What was tested
On 2026-12-22: the compose file validates; the console builds with `VITE_API_BASE` and is served by `serve`; the
API starts with these environment variables, accepts the token and allows the console's origin; it exits when
Qdrant is unreachable (Compose then restarts it). Tested with embedded Qdrant and the classic matcher, outside
Docker. **Not tested:** the image builds and running containers (Docker Hub was not reachable), the DINOv2
export, a remote Qdrant and the GPU image.
