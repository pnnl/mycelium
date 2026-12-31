<!-- markdownlint-disable -->

# API Overview

## Modules

- [`biocyc_client`](./biocyc_client.md#module-biocyc_client): Minimal BioCyc web-services client.
- [`mcp_server`](./mcp_server.md#module-mcp_server): MCP server exposing the BioCyc client as tools.
- [`ptools_parser`](./ptools_parser.md#module-ptools_parser): Parser for BioCyc ptools-xml single-object and xmlquery responses.

## Classes

- [`biocyc_client.BioCycClient`](./biocyc_client.md#class-biocycclient): Authenticated client for querying BioCyc web-service endpoints.
- [`biocyc_client.BioCycError`](./biocyc_client.md#class-biocycerror): Raised for auth failures or unexpected API responses.
- [`ptools_parser.ObjectNotFoundError`](./ptools_parser.md#class-objectnotfounderror): Response indicates the frame does not exist (<Error> element).
- [`ptools_parser.PToolsXMLError`](./ptools_parser.md#class-ptoolsxmlerror): Malformed or unparseable ptools-xml.

## Functions

- [`mcp_server.get_biocyc_object`](./mcp_server.md#function-get_biocyc_object): Retrieve the full annotation of one BioCyc object by frame_id.
- [`mcp_server.get_kb_version`](./mcp_server.md#function-get_kb_version): Return the BioCyc knowledge-base version for a database (provenance/health check).
- [`mcp_server.get_related_objects`](./mcp_server.md#function-get_related_objects): Traverse a relationship from one object to a set of related objects.
- [`mcp_server.query_biovelo`](./mcp_server.md#function-query_biovelo): Query a BioCyc object's biological relationships using the BioVelo xmlquery endpoint.
- [`mcp_server.search_biocyc`](./mcp_server.md#function-search_biocyc): Resolve a name, gene symbol, or accession to BioCyc frame IDs.
- [`ptools_parser.parse_object`](./ptools_parser.md#function-parse_object): Parse a ptools-xml single-object response into a flat dict.
- [`ptools_parser.parse_object_list`](./ptools_parser.md#function-parse_object_list): Parse an apixml (traversal) response into a list of lightweight refs.
- [`ptools_parser.parse_reaction_detail_full`](./ptools_parser.md#function-parse_reaction_detail_full): Parse a <Reaction detail='full'> element into a dict with substrate_ids and direction.
- [`ptools_parser.parse_xmlquery_response`](./ptools_parser.md#function-parse_xmlquery_response): Parse a BioVelo xmlquery response.
