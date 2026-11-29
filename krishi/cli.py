import typer

app = typer.Typer(help="Krishi AI command line")


@app.command()
def ingest(folder: str = typer.Argument("data/raw")) -> None:
    """Embed every PDF in FOLDER into the local vector store."""
    from krishi.ingest import ingest_dir

    n = ingest_dir(folder)
    typer.echo(f"Ingested {n} chunks.")


@app.command()
def ask(question: str) -> None:
    """Ask a question and print the cited answer."""
    from krishi.rag import ask as rag_ask

    a = rag_ask(question)
    typer.echo(a.answer)
    for s in a.sources:
        typer.echo(f"  [{s['n']}] {s['source']} p.{s['page']} (score {s['score']:.2f})")
    if a.model:
        typer.echo(f"-- {a.model} · {a.latency_ms} ms · ${a.cost_usd}")


if __name__ == "__main__":
    app()
