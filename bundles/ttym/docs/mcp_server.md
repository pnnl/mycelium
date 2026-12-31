<!-- markdownlint-disable -->

<a href="../src/ttym/mcp_server.py#L0"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

# <kbd>module</kbd> `mcp_server`
MCP server exposing the BioCyc client as tools.

Thin wrapper: one shared authenticated session, the four Tier-1 tools, and not-found converted to a structured signal (never an exception) so the agent can report absence rather than confabulate.

Run:  uv run mcp_server.py

**Global Variables**
---------------
- **VALID_RELATIONS**

---

<a href="../src/ttym/mcp_server.py#L42"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `search_biocyc`

```python
search_biocyc(
    query: 'str',
    orgid: 'str' = 'ECOLI',
    object_class: 'str' = 'Genes'
) → dict
```

Resolve a name, gene symbol, or accession to BioCyc frame IDs.

Use this FIRST to find an object's frame_id before retrieving details. object_class is one of: Genes, Proteins, Compounds, Pathways, Reactions. An empty results list means the object is NOT PRESENT in this database.


---

<a href="../src/ttym/mcp_server.py#L61"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `get_biocyc_object`

```python
get_biocyc_object(
    frame_id: 'str',
    orgid: 'str' = 'ECOLI',
    detail: 'str' = 'full'
) → dict
```

Retrieve the full annotation of one BioCyc object by frame_id.

Returns name, synonyms, function comment, references (PMIDs/DOIs), EC number, cellular locations, chemical formula, and a citation url. If the frame does not exist, returns {"found": false}.


---

<a href="../src/ttym/mcp_server.py#L80"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `get_related_objects`

```python
get_related_objects(
    frame_id: 'str',
    relation: 'str',
    orgid: 'str' = 'ECOLI'
) → dict
```

Traverse a relationship from one object to a set of related objects.

Use for multi-hop questions, e.g. pathway->genes, complex->subunits, reaction->enzymes. `relation` must be one of the allowed values below. Returns lightweight refs (frame_id, name, synonyms, url) for each member; an empty list means the relation has no members.

Allowed relations:  gene:     all-products-of-gene (returns translation monomer, distinct from gene-to-proteins)  complex:  monomers-of-protein  operon:   transcription-unit-genes, transcription-units-of-gene

For metabolic/regulatory traversals use query_biovelo instead.


---

<a href="../src/ttym/mcp_server.py#L113"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `query_biovelo`

```python
query_biovelo(
    fn: 'str',
    frame_id: 'str',
    orgid: 'str' = 'ECOLI',
    detail: 'str' = 'low'
) → dict
```

Query a BioCyc object's biological relationships using the BioVelo xmlquery endpoint.

`fn` must be one of the 20 allowed traversal functions:  gene-to-reactions, gene-to-proteins, gene-to-pathways, gene-to-compounds,  genes-in-same-operon, genes-regulating-gene, genes-regulated-by-gene,  pathway-to-reactions, pathway-to-genes, pathway-to-proteins, pathway-to-compounds,  reaction-to-genes, reaction-to-proteins, reaction-to-pathways, reaction-to-compounds,  protein-to-genes, protein-to-reactions, protein-to-pathways, protein-to-compounds,  containers-of.

Use detail='full' for *-to-reactions to get EC numbers and substrate lists. Returns {"results": [...], "found": bool, "warnings": [...]}.


---

<a href="../src/ttym/mcp_server.py#L147"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `get_kb_version`

```python
get_kb_version(orgid: 'str' = 'ECOLI') → dict
```

Return the BioCyc knowledge-base version for a database (provenance/health check).


