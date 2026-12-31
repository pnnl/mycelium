# Genome-scale metabolic modeling provider

This OPAL provider keeps COBRApy, MICOM, libSBML, and solver dependencies in
its own virtual environment. The main OPAL interpreter never imports them.

The provider reads only a trusted workspace data root supplied by OPAL. Models
must be staged under `genome_scale_metabolic_models/` with a generated
`model_catalog.json`. Model names are resolved by exact normalized aliases;
missing and ambiguous names fail before a solver is invoked.

Install only this bundle:

```bash
venv/bin/python bundles/install.py --bundle genome_scale_modeling --with-test
```

Stage a workspace's models:

```bash
bundles/genome_scale_modeling/.venv/bin/python -m genome_scale_modeling.stage_models \
  --source /path/to/genome_scale_metabolic_models \
  --workspace-data-dir data/<workspace_id>
```

Additional model sets merge into the verified catalog. Stage a reviewed MICOM
example script as a named preset without executing it:

```bash
bundles/genome_scale_modeling/.venv/bin/python \
  -m genome_scale_modeling.stage_micom_preset \
  --script /path/to/MICOM_script.py \
  --workspace-data-dir data/<workspace_id> \
  --preset-id lanl_iba999_ims595_default \
  --alias "LANL default" \
  --default-fraction 0.5
```

Run the provider-local deterministic suite, which root pytest deliberately
does not discover:

```bash
bundles/genome_scale_modeling/.venv/bin/pytest -q bundles/genome_scale_modeling/tests
```

The virtual environment and child process provide dependency and failure
isolation. They are not an operating-system security sandbox.
