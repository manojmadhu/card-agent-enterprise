"""Result webhook: every finished validation (the response the caller gets) is also POSTed to a URL
configured in the console (Admin -> Webhook, /v1/webhook). Off by default; the real-time response is
never delayed or changed: deliveries run in background threads, with retries, and are logged."""
