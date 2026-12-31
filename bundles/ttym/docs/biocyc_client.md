<!-- markdownlint-disable -->

<a href="../src/ttym/biocyc_client.py#L0"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

# <kbd>module</kbd> `biocyc_client`
Minimal BioCyc web-services client. 

v0.1: session establishment (login) + kb-version health check. Credentials are read from environment: BIOCYC_USERNAME, BIOCYC_PASSWORD. 

**Global Variables**
---------------
- **BASE_URL**
- **LOGIN_URL**
- **MIN_REQUEST_INTERVAL**
- **VALID_CLASSES**
- **VALID_DETAIL**
- **VALID_RELATIONS**


---

<a href="../src/ttym/biocyc_client.py#L76"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>class</kbd> `BioCycError`
Raised for auth failures or unexpected API responses. 





---

<a href="../src/ttym/biocyc_client.py#L80"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>class</kbd> `BioCycClient`
Authenticated client for querying BioCyc web-service endpoints. 

<a href="../src/ttym/biocyc_client.py#L83"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `__init__`

```python
__init__(username: 'str | None' = None, password: 'str | None' = None)
```

Create a BioCyc client using explicit or environment credentials. 


---

#### <kbd>property</kbd> session

Return a live session, logging in lazily when needed. 



---

<a href="../src/ttym/biocyc_client.py#L121"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `close`

```python
close() → None
```

Close the HTTP session and drop auth cookies. 

---

<a href="../src/ttym/biocyc_client.py#L299"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `get_biocyc_object`

```python
get_biocyc_object(
    frame_id: 'str',
    orgid: 'str' = 'ECOLI',
    detail: 'str' = 'full'
) → dict
```

Retrieve one BioCyc object's annotation, parsed from ptools-XML. 



**Returns:**
 
 - <b>`dict`</b>:  Flat annotation payload with keys frame_id, orgid, object_class, common_name, synonyms, comment, references, ec_number, locations, chemical_formula, and url. 



**Raises:**
 
 - <b>`ObjectNotFoundError`</b>:  If the frame does not exist (HTTP 404 or an <Error> element in the response). 
 - <b>`BioCycError`</b>:  On other HTTP or parse failures. 

---

<a href="../src/ttym/biocyc_client.py#L220"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `get_kb_version`

```python
get_kb_version(orgid: 'str' = 'ECOLI') → str
```

Return the KB version string for a PGDB (confirms auth works). 

---

<a href="../src/ttym/biocyc_client.py#L342"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `get_related_objects`

```python
get_related_objects(
    frame_id: 'str',
    relation: 'str',
    orgid: 'str' = 'ECOLI',
    detail: 'str' = 'low'
) → list[dict]
```

Traverse a relationship from one object to a set of related objects. 

`relation` is one of VALID_RELATIONS (an apixml API function). 



**Returns:**
 
 - <b>`list[dict]`</b>:  Lightweight refs in the form [{frame_id, orgid, object_class, common_name, synonyms, url}, ...]. An empty list means the relation yielded no objects. 



**Raises:**
 
 - <b>`ObjectNotFoundError`</b>:  If the source frame does not exist. 
 - <b>`BioCycError`</b>:  On other HTTP or parse failures. 

---

<a href="../src/ttym/biocyc_client.py#L97"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `login`

```python
login() → None
```

Establish a session and store auth cookies. 

---

<a href="../src/ttym/biocyc_client.py#L232"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `search_biocyc`

```python
search_biocyc(
    query: 'str',
    orgid: 'str' = 'ECOLI',
    object_class: 'str' = 'Genes'
) → list[dict]
```

Resolve a name / symbol / accession to BioCyc frame IDs. 

Returns a list of {"frame_id": str, "common_name": str, "url": str}. An empty list means no match in the given PGDB (i.e. absence signal). 


