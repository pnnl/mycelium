# Mycelium provider bundles

`bundles/<bundle-id>/` is the only repository location for provider-owned
agent and tool codebases used by Mycelium. A bundle is self-contained: source,
skill instructions, tests, documentation, ownership material, dependency
metadata, and its Mycelium runtime manifest all remain together.

## Required bundle contents

Every bundle must contain:

- `bundle.yaml` with `schema_version: 1`, an ID matching its directory name,
  ownership paths, and its runtime contract;
- the original provider `README` and `LICENSE` or equivalent ownership files;
- the reviewed `SKILL.md` referenced by the manifest;
- an environment template naming required secrets without containing values;
- an installable Python project when `runtime.kind` is `python-mcp-stdio`.

Never commit `.env`, credentials, virtual environments, caches, build output,
or the provider repository's `.git` directory. Keep local overrides inside the
bundle directory and ignored by that bundle's own `.gitignore`.

## Installation

Create or update every bundle's isolated virtual environment:

```bash
venv/bin/python bundles/install.py
```

Install one bundle and its provider-local test dependencies without touching
other provider environments:

```bash
venv/bin/python bundles/install.py --bundle genome_scale_modeling --with-test
```

The installer discovers only direct children containing `bundle.yaml`,
validates path containment, creates `bundles/<bundle-id>/.venv`, and performs an
editable install inside that environment. Mycelium launches each stdio MCP provider
with its own bundle Python. Provider dependencies never enter Mycelium's virtual
environment and cannot silently upgrade the server's packages.

## Runtime boundary

Mycelium exposes a small composite tool to its outer agent. The bundle's skill body
becomes the inner system prompt, the provider's MCP schemas become inner tools,
and `bundle.yaml` is an exact allowlist for the tools the provider may expose.
Provider code remains responsible for its domain implementation; Mycelium owns
installation, routing, logging, timeouts, and the outer tool contract.

## Credentials

No credentials ship with this repository. A bundle that calls an external
service needs your own account for that service, and does not work without it.
Its `bundle.yaml` lists the required variable names under
`secrets.environment`, and its environment template names them with empty
values.

| Bundle | Needs | Variables |
|---|---|---|
| `ttym` (BioCyc) | Your own BioCyc subscription account. With an institutional subscription, BioCyc may also need to allow your server's IP address | `BIOCYC_USERNAME`, `BIOCYC_PASSWORD` |
| `genome_scale_modeling` | Nothing | None |

To configure a bundle, copy its template and fill in your own values:

```bash
cp bundles/ttym/template.env bundles/ttym/.env
chmod 600 bundles/ttym/.env
# edit bundles/ttym/.env with your BioCyc username and password
```

`.env` files are ignored by Git, so a normal pull leaves them in place. On a
remote server, copy the file over an encrypted channel, make it readable only
by the server's user, and check that the variables are set without printing
their values.
