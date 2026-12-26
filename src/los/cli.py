"""Command line:  los --help"""
from __future__ import annotations

import json

import typer

from los import settings

app = typer.Typer(add_completion=False, help="Length of stay system: data, training, registry, serving, worker.")
data_app = typer.Typer(help="Download and build datasets.")
app.add_typer(data_app, name="data")

ADAPTERS = {"sparcs": "los.data.adapters.sparcs", "clinical": "los.data.adapters.clinical",
            "diabetes": "los.data.adapters.diabetes", "icu": "los.data.adapters.icu",
            "nhds": "los.data.adapters.nhds", "mimic_demo": "los.data.adapters.mimic_demo"}


@data_app.command("download")
def data_download(source: str = typer.Argument("all", help="all, sparcs, small, or one source name")):
    """Download raw files into data/raw/."""
    from los.data import download

    settings.ensure_dirs()
    if source == "all":
        download.download_all()
    elif source == "sparcs":
        download.download_sparcs()
    elif source == "small":
        for s in download.SIMPLE_SOURCES:
            typer.echo(f"{s}:")
            download.download_simple(s)
    else:
        download.download_simple(source)


@data_app.command("build")
def data_build(family: str = typer.Argument("all"), overwrite: bool = False):
    """Turn raw files into the canonical Parquet store."""
    import importlib

    settings.ensure_dirs()
    for name in (ADAPTERS if family == "all" else [family]):
        typer.echo(f"{name}:")
        try:
            periods = importlib.import_module(ADAPTERS[name]).build(overwrite=overwrite)
            typer.echo(f"  periods: {periods}")
        except FileNotFoundError as e:
            typer.echo(f"  skipped, raw files missing: {e}")


@data_app.command("list")
def data_list():
    """What is in the store."""
    from los.config import list_families
    from los.data import store

    for family in list_families():
        periods = store.list_periods(family)
        rows = sum(store.row_count(family, p) for p in periods)
        typer.echo(f"{family:12s} {len(periods):3d} periods  {rows:>12,} rows  {periods[:3]}{'...' if len(periods) > 3 else ''}")


@app.command()
def retrain(family: str, as_of: int = typer.Option(None, help="Pretend the newest period is this one"),
            feature_set: str = typer.Option(None), tune: bool = typer.Option(None, "--tune/--no-tune"),
            auto_promote: bool = typer.Option(None, "--auto-promote/--no-auto-promote"),
            reason: str = "manual (command line)"):
    """Train a challenger now, run the gate, publish or reject."""
    from los import pipeline

    result = pipeline.retrain(family, as_of=as_of, trigger=reason, feature_set=feature_set, tune=tune, auto_promote=auto_promote)
    raise typer.Exit(0 if result.status != "failed" else 1)


@app.command()
def rollback(family: str, reason: str = "manual rollback (command line)"):
    """Swap champion and previous."""
    from los.registry import registry

    typer.echo(json.dumps(registry.rollback(family, reason=reason)))


@app.command()
def approve(family: str, version: int = typer.Option(None)):
    """Publish a challenger that passed the gate while auto_promote was off."""
    from los import pipeline
    from los.registry import registry

    v = version or registry.get_alias(family, "challenger")
    if v is None:
        typer.echo("no challenger is waiting")
        raise typer.Exit(1)
    typer.echo(json.dumps(pipeline.approve(family, v)))


@app.command()
def status(family: str = typer.Argument(None)):
    """Champion, previous and challenger per family, and every version."""
    from los.config import list_families
    from los.registry import registry

    for f in ([family] if family else list_families()):
        st = registry.status(f)
        typer.echo(f"{f}: champion={st['champion']} previous={st['previous']} challenger={st['challenger']}")
        for v in registry.list_versions(f):
            typer.echo(f"    v{v['version']:<3d} {v['tags'].get('state', ''):<12s} as_of={v['tags'].get('as_of', '')} trigger={v['tags'].get('trigger', '')[:60]}")


@app.command()
def replay(family: str, start: int, end: int = typer.Option(None)):
    """Feed stored periods one by one as new data and let the retrain loop run."""
    from los import replay as replay_mod

    steps = replay_mod.replay(family, start, end)
    for s in steps:
        typer.echo(f"{s['period']}: {s['status']:<10s} champion_mae={s.get('champion_mae')} challenger_mae={s.get('challenger_mae')} "
                   f"psi={s.get('max_psi')} failed={s.get('failed')}")


@app.command()
def worker(families: str = typer.Option(None, help="Comma separated. Default: every servable family"),
           interval: float = typer.Option(None), once: bool = False):
    """Run the retrain loop."""
    from los.config import get_config, list_families
    from los.worker import loop

    fams = families.split(",") if families else None
    if once:
        for f in (fams or [x for x in list_families() if get_config(x).servable]):
            typer.echo(json.dumps(loop.run_cycle(f), default=str))
        from los.monitoring import reports
        reports.write_status_page()
    else:
        loop.run_forever(fams, interval)


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000):
    """Run the API."""
    import uvicorn

    uvicorn.run("los.serving.app:app", host=host, port=port, log_level="info")


@app.command()
def report():
    """Rewrite the status page (reports/index.html)."""
    from los.monitoring import reports

    typer.echo(str(reports.write_status_page()))


if __name__ == "__main__":
    app()
