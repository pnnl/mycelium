# Talk To Your Microbe (TTYM)

TTYM is a lightweight BioCyc integration package with:

- an authenticated API client
- XML parsers
- an MCP server exposing BioCyc tools
- a BioCyc agent skill for grounded query workflows

## Quickstart

Requirements:

- Python 3.11+
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- BioCyc credentials: `BIOCYC_USERNAME`, `BIOCYC_PASSWORD`

Install and configure:

```bash
uv sync
uv pip install -e .
cp template.env .env
# edit .env with BIOCYC_USERNAME and BIOCYC_PASSWORD
```

Run server:

```bash
uv run python -m ttym.mcp_server
```

Run tests:

```bash
uv run pytest -m "not integration"
```

## API Docs

API docs are generated into [docs](docs) with lazydocs:

```bash
uv run --python 3.11 lazydocs src/ttym --output-path docs --overview-file api-overview.md --no-watermark
```

Review module-level API docs in:

- [docs/api-overview.md](docs/api-overview.md)
- [docs/biocyc_client.md](docs/biocyc_client.md)
- [docs/ptools_parser.md](docs/ptools_parser.md)
- [docs/mcp_server.md](docs/mcp_server.md)

## Claude Code CLI

Use this repository with Claude Code CLI by combining the local MCP server and
the BioCyc skill.

1. Start in this workspace so Claude can load [.mcp.json](.mcp.json).
2. Ensure `.env` contains `BIOCYC_USERNAME` and `BIOCYC_PASSWORD`.
3. Use/allow the BioCyc skill at [SKILL.md](SKILL.md).
4. Ask biological queries (for example: "What is the function of acnB?" or
	"List genes in ARO-PWY").

The workflow is: `search_biocyc` to resolve frame IDs, then
`get_biocyc_object`/`get_related_objects` for grounded answers.

## Development

```bash
uv run tox -e all
```

## License

See [LICENSE](LICENSE).
