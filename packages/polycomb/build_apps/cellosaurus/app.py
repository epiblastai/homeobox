"""Modal app that keeps the Cellosaurus cell line reference tables up to date on the Hub.

On the 1st of each month it checks Cellosaurus's current release and, if the
Hugging Face dataset repo (``epiblastai/polycomb-cellosaurus``) does not hold
that snapshot yet, builds the tables and publishes them as a new tagged commit.
Cellosaurus releases a few times a year, so most runs only check.

Needs a Modal secret named ``huggingface-secret`` holding ``HF_TOKEN``, with
write access to the repo.

Run from ``packages/polycomb``. Build now (skipped if already up to date,
unless --force):
    modal run -m build_apps.cellosaurus.app [--force]
Deploy the schedule:
    modal deploy -m build_apps.cellosaurus.app
"""

import modal

app = modal.App("polycomb-cellosaurus")

image = modal.Image.debian_slim(python_version="3.13").uv_pip_install(
    "huggingface_hub==2.7.0",
    "lancedb==0.42.1",
    "polars==2.2.0",
    "pyarrow==26.0.1",
    "requests==2.34.2",
)

secret = modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])


@app.function(
    image=image,
    secrets=[secret],
    cpu=2,
    # Parsing the 2026-10 release (57.0) peaked under 1 GB.
    memory=4 * 1024,
    timeout=60 * 60,
    # Monthly. A run is skipped when the repo already holds the latest snapshot.
    schedule=modal.Cron("0 6 1 * *"),
    # One writer at a time: a second build would publish over the first.
    max_containers=1,
    retries=modal.Retries(max_retries=2, initial_delay=60.0),
)
def update(force: bool = False) -> str:
    from .build import publish

    return publish(force=force)


@app.local_entrypoint()
def main(force: bool = False) -> None:
    print(update.remote(force=force))
