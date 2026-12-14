"""Modal app that keeps the gene and protein reference tables up to date on the Hub.

Twice a month (the 1st and 15th) it checks the latest Ensembl and UniProt releases and, if the
Hugging Face dataset repo (``epiblastai/polycomb-ensembl``) does not hold that
snapshot yet, builds the tables and publishes them as a new tagged commit.

Needs a Modal secret named ``huggingface-secret`` holding ``HF_TOKEN``, with
write access to the repo.

Run from ``packages/polycomb``. Build now (skipped if already up to date,
unless --force):
    modal run -m build_apps.ensembl.app [--force] [--ensembl-release 116]
Deploy the schedule:
    modal deploy -m build_apps.ensembl.app
"""

import modal

app = modal.App("polycomb-ensembl")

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
    memory=8 * 1024,
    timeout=60 * 60,
    # Roughly biweekly, to keep up with Ensembl releases. A run is skipped when
    # the repo already holds the latest snapshot.
    schedule=modal.Cron("0 6 1,15 * *"),
    # One writer at a time: a second build would publish over the first.
    max_containers=1,
    retries=modal.Retries(max_retries=2, initial_delay=60.0),
)
def update(force: bool = False, ensembl_release: int | None = None) -> str:
    from .build import publish

    return publish(ensembl_release=ensembl_release, force=force)


@app.local_entrypoint()
def main(force: bool = False, ensembl_release: int = 0) -> None:
    print(update.remote(force=force, ensembl_release=ensembl_release or None))
