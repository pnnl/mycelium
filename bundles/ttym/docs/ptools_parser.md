<!-- markdownlint-disable -->

<a href="../src/ttym/ptools_parser.py#L0"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

# <kbd>module</kbd> `ptools_parser`
Parser for BioCyc ptools-xml single-object and xmlquery responses.

Pure functions, no network. Extracts core annotation fields from a getxml or xmlquery response body.


---

<a href="../src/ttym/ptools_parser.py#L29"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `parse_object`

```python
parse_object(xml_text: 'str') → dict
```

Parse a ptools-xml single-object response into a flat dict.

 {frame_id, orgid, object_class, common_name, synonyms,  comment, ec_number, locations, chemical_formula, url}



**Raises:**

 - <b>`ObjectNotFoundError`</b>:  If an <Error> element is present.
 - <b>`PToolsXMLError`</b>:  If malformed or no usable object.


---

<a href="../src/ttym/ptools_parser.py#L55"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `parse_object_list`

```python
parse_object_list(xml_text: 'str') → list[dict]
```

Parse an apixml (traversal) response into a list of lightweight refs.

Returns [] when the result set is empty.



**Raises:**

 - <b>`ObjectNotFoundError`</b>:  If the response is an <Error> element.
 - <b>`PToolsXMLError`</b>:  If malformed.


---

<a href="../src/ttym/ptools_parser.py#L206"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `parse_reaction_detail_full`

```python
parse_reaction_detail_full(el: 'Element') → dict
```

Parse a <Reaction detail='full'> element into a dict with substrate_ids and direction.


---

<a href="../src/ttym/ptools_parser.py#L223"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `parse_xmlquery_response`

```python
parse_xmlquery_response(xml_text: 'str') → tuple[list[dict], list[str]]
```

Parse a BioVelo xmlquery response.

Returns (results, warnings).



**Raises:**

 - <b>`BioCycError`</b>:  If the response metadata contains an <error> element.
 - <b>`PToolsXMLError`</b>:  If the XML is malformed.


---

<a href="../src/ttym/ptools_parser.py#L21"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>class</kbd> `PToolsXMLError`
Malformed or unparseable ptools-xml.





---

<a href="../src/ttym/ptools_parser.py#L25"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>class</kbd> `ObjectNotFoundError`
Response indicates the frame does not exist (<Error> element).





