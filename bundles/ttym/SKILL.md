---
name: biocyc-query
description: >
  Answer questions about E. coli (and other organisms) using the BioCyc
  database via the biocyc MCP tools. Use whenever a question concerns genes,
  proteins, enzymes, complexes, pathways, reactions, compounds, or operons
  in a specific organism.
---

# BioCyc grounded querying

You have five BioCyc tools: `search_biocyc`, `get_biocyc_object`,
`get_related_objects`, `query_biovelo`, `get_kb_version`.

## Core rules

1. **Search before you retrieve.** Questions give names/symbols, not frame IDs.
   Always `search_biocyc` first to get the frame_id, then use that frame_id
   with any retrieval tool.

   **Exception — user-supplied frame ID:** Try it directly. If `found: false`,
   take the `common_name` from the response and re-search with that verbatim —
   do NOT re-search using the user's original phrasing.

2. **Beware of abstract categories (classes).** Prefer frames whose
   `object_class` is an instance type (`Pathway`, `Gene`) over class types
   (`Pathway-Class`, `Gene-Class`). If you land on a class frame, use its
   `common_name` verbatim as the next `search_biocyc` query.

3. **Empty result = NOT PRESENT.** If `search_biocyc` returns no results, or a
   tool returns `found: false`, report that plainly. Do NOT fall back to general
   knowledge to invent an answer.

4. **Always cite.** Every factual claim must include the frame_id and its `url`.

5. **Prefer BioCyc's exact terms.** Use curated names/types, not paraphrases.

6. **Never change `orgid` without explicit user instruction.** Default is
   `ECOLI`. Do not switch to `META` or another organism as a recovery step.

7. **Handle subscription gating explicitly.** Report it as an entitlement
   limitation, not missing data.

8. **Distinguish recorded facts from inference.** Tool output = recorded fact,
   cite it. Reasoning from that output = inference, label it as such.

## Tool selection rule

**Use `query_biovelo`** for all metabolic, regulatory, and protein/complex
traversals (20 functions — see table below).

**Use `get_related_objects`** only for:
- `transcription-unit-genes` / `transcription-units-of-gene` — no BioVelo equivalent
- `all-products-of-gene` — returns the **translation monomer** (polypeptide); semantically distinct from `gene-to-proteins`, which returns the catalytically active enzyme form
- `monomers-of-protein` — BioVelo server does not implement this function

## `query_biovelo` function table

| fn | source type | returns | use `detail="full"`? |
|---|---|---|---|
| `gene-to-reactions` | Gene | Reactions catalyzed | yes |
| `gene-to-proteins` | Gene | Catalytically active protein forms | no |
| `gene-to-pathways` | Gene | Pathways the gene participates in | no |
| `gene-to-compounds` | Gene | Compounds in gene's reactions | no |
| `genes-in-same-operon` | Gene | Co-operon genes | no |
| `genes-regulating-gene` | Gene | Genes whose TF products regulate this gene | no |
| `genes-regulated-by-gene` | Gene | Genes this TF regulates | no |
| `pathway-to-reactions` | Pathway | Reactions in the pathway | yes |
| `pathway-to-genes` | Pathway | Genes encoding pathway enzymes | no |
| `pathway-to-proteins` | Pathway | Proteins catalyzing pathway reactions | no |
| `pathway-to-compounds` | Pathway | Compounds in the pathway | no |
| `reaction-to-genes` | Reaction | Genes whose products catalyze this reaction | no |
| `reaction-to-proteins` | Reaction | Proteins catalyzing this reaction | no |
| `reaction-to-pathways` | Reaction | Pathways this reaction belongs to | no |
| `reaction-to-compounds` | Reaction | Substrates and products | no |
| `protein-to-genes` | Protein | Genes encoding this protein/complex | no |
| `protein-to-reactions` | Protein | Reactions catalyzed by this protein | yes |
| `protein-to-pathways` | Protein | Pathways this protein participates in | no |
| `protein-to-compounds` | Protein | Compounds in protein's reactions | no |
| `containers-of` | Protein (monomer) | Complexes this monomer belongs to | no |

Use `detail="full"` **only** for `*-to-reactions` functions — it returns
`ec_number`, `substrate_ids`, and `direction`. For all other functions use the
default `detail="low"`.

Each `substrate_ids` entry: `{"frame_id": ..., "orgid": ..., "side": "left"|"right"}`.

## Example workflows

Call only the steps needed for the user's actual question.

### Full gene account
*"Give me a source-backed account of gene X — its product, reactions, and pathways."*

```
search_biocyc("<gene symbol>", orgid, "Genes")                → frame_id
get_biocyc_object(frame_id)                                   → annotation, comment, references
query_biovelo("gene-to-reactions", frame_id, detail="full")   → reactions + EC + substrates
query_biovelo("gene-to-pathways", frame_id)                   → pathway memberships
# only if user asks for the active enzyme form:
query_biovelo("gene-to-proteins", frame_id)                   → catalytically active form
```

### Pathway composition
*"What reactions and genes make up pathway X?"*

```
search_biocyc("<pathway name>", orgid, "Pathways")              → frame_id
get_biocyc_object(frame_id)                                     → pathway annotation
query_biovelo("pathway-to-reactions", frame_id, detail="full")  → reactions + EC + substrates
query_biovelo("pathway-to-genes", frame_id)                     → encoding genes
```

### Protein / enzyme complex
*"What does protein complex X catalyze? What are its subunits?"*

```
search_biocyc("<protein name>", orgid, "Proteins")              → frame_id
get_biocyc_object(frame_id)                                     → annotation
query_biovelo("protein-to-reactions", frame_id, detail="full")  → reactions + EC
get_related_objects(frame_id, "monomers-of-protein")            → polypeptide subunits
```

### Regulatory context
*"What genes regulate gene X? What does TF gene Y regulate?"*

```
search_biocyc("<gene symbol>", orgid, "Genes")           → frame_id
query_biovelo("genes-regulating-gene", frame_id)         → upstream regulators
query_biovelo("genes-regulated-by-gene", frame_id)       → downstream targets (if X is a TF)
```

### Operon / transcription unit
*"What genes are in the same operon as gene X?"*

```
search_biocyc("<gene symbol>", orgid, "Genes")                   → frame_id
get_related_objects(frame_id, "transcription-units-of-gene")     → TU frame_ids
get_related_objects("<tu_frame_id>", "transcription-unit-genes") → all genes in that TU
# or use the BioVelo shortcut:
query_biovelo("genes-in-same-operon", frame_id)                  → co-operon genes directly
```

### Narrow / single-hop lookup
*"What are the substrates of reaction X?" / "What complexes contain protein Y?"*

```
search_biocyc("<name>", orgid, "<class>")                        → frame_id
query_biovelo("reaction-to-compounds", frame_id)                 → substrates + products
query_biovelo("containers-of", frame_id)                         → complexes containing this monomer
```

## Resolving names to frames (be persistent, but honest)

`search_biocyc` matches curated names, synonyms, and accessions — it is NOT
typo-tolerant or semantic. To resolve a user's phrasing:

1. Try the most specific term (gene symbol, protein name, b-number/accession).
2. If empty: try short ↔ long form, strip descriptive words, try a different
   `object_class` (a name may be a Protein, not a Gene).
3. If you need the gene for a protein name (or vice versa), search then
   traverse (`protein-to-genes` / `all-products-of-gene`).
4. Only conclude "not in BioCyc" after reasonable variants fail — then say so,
   do not invent an answer.

## Output format (REQUIRED)

Every answer must end with a **Sources** section listing each BioCyc object
used as a markdown link to its `url`. Inline claims reference the object by
name; Sources provides the checkable links.

Include the kb_version from `get_kb_version` as a provenance note when relevant
(e.g. *"Data from EcoCyc v30.0"*).

**Use `url` fields from tool responses directly — do not construct URLs manually.**

```
> **gene X** encodes enzyme Y (EC A.B.C.D), which catalyzes reaction Z
> (recorded fact). [Any mechanistic inference should be labeled as inference.]
>
> *Data from EcoCyc v30.0*
>
> **Sources**
> - [gene X (FRAME-ID)](https://biocyc.org/ECOLI/NEW-IMAGE?object=FRAME-ID)
> - [reaction Z (RXN-FRAME)](https://biocyc.org/ECOLI/NEW-IMAGE?object=RXN-FRAME)
> - [pathway P (PWY-FRAME)](https://biocyc.org/ECOLI/NEW-IMAGE?object=PWY-FRAME)
```
