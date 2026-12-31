# TTYM provenance in OPAL

TTYM (Talk To Your Microbe) is provider-owned BioCyc integration code vendored
into OPAL for the 2026 biology pilots. Its original README, Battelle Memorial
Institute license, disclaimer, source, tests, documentation, and lockfile are
retained in this directory.

The original source snapshot was supplied to the OPAL team and imported on
2026-08-08. The BioVelo atomic-tool release was supplied as
`ttym-feature-biovelo-atomic-tool.zip` and imported on 2026-08-20. The release
archive is 894,802 bytes with SHA-256
`063c1de8761f065582302bf45eea70608eb8325f4e4c33fd821846e1f0e340e5`; its ZIP
comment identifies upstream commit `957db32131c26f664516306fdf4a767b47e65ba7`.
No upstream `.git` metadata was included, so OPAL records but does not
independently verify that commit identity. OPAL excluded the supplied virtual
environment, `.env` credentials, caches, and generated outputs.

OPAL-specific additions are `bundle.yaml` and this provenance record. OPAL
keeps the provider's reviewed skill at the bundle root as `SKILL.md` because
the upstream `.claude/` directory is not vendored. Runtime adaptation lives in
OPAL's `src/opal/external_skill.py`; provider implementation logic remains in
`src/ttym/`.

Governing OPAL issue: #104.
