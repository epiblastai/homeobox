"""Modal app that keeps the PubChem compound reference tables up to date on the Hub.

On the 1st of each month it checks the date of PubChem's bulk compound files and,
if the Hugging Face dataset repo (``epiblastai/polycomb-pubchem``) does not hold
that snapshot yet, builds the tables and publishes them as a new tagged commit.

Needs a Modal secret named ``huggingface-secret`` holding ``HF_TOKEN``, with
write access to the repo.

Run from ``packages/polycomb``. Build now (skipped if already up to date,
unless --force):
    modal run -m build_apps.pubchem.app [--force]
Deploy the schedule:
    modal deploy -m build_apps.pubchem.app
"""

import modal

app = modal.App("polycomb-pubchem")

image = modal.Image.debian_slim(python_version="3.13").uv_pip_install(
    "huggingface_hub==2.7.0",
    "lancedb==0.42.1",
    "polars==2.2.0",
    # Lance's own cleanup, for pruning tagged snapshots.
    "pylance==15.0.0",
    "pyarrow==26.0.1",
    "requests==2.34.2",
)

secret = modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])


@app.function(
    image=image,
    secrets=[secret],
    cpu=8,
    # The first build (2026-12) peaked at 16-20 GB.
    memory=32 * 1024,
    # Modal's minimum request. The build needs about 13 GB of downloads, plus
    # the kept snapshots downloaded from the Hub and the new one beside them.
    ephemeral_disk=512 * 1024,
    timeout=6 * 60 * 60,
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
