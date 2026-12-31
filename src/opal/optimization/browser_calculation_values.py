"""Read exact table selectors and calculate aggregates without losing source precision.

Delimited fields remain text until selected for measurement. In Excel, text cells
retain their spelling and numeric cells retain the decimal stored in the worksheet.
Use read_table, measurements and aggregate in execution order, then encode_numbers
once the final subtraction has also been computed exactly.
"""
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
from io import BytesIO
import math
from xml.etree.ElementTree import iterparse
from zipfile import ZipFile

import pandas as pd
from openpyxl.utils.cell import coordinate_to_tuple


# Match the standard pandas table-reader null vocabulary for the measured
# field only. Filters continue to use the literal cell identifiers.
MISSING_VALUE_RULE = 'pandas-default-na'
_MISSING_VALUES = frozenset({
    '', '#N/A', '#N/A N/A', '#NA', '-1.#IND', '-1.#QNAN', '-NaN', '-nan',
    '1.#IND', '1.#QNAN', '<NA>', 'N/A', 'NA', 'NULL', 'NaN', 'None',
    'n/a', 'nan', 'null',
})


class UnsupportedPrecision(ValueError):
    """The bounded calculator cannot encode this input or result."""


def _decimal(value):
    literal = str(value)
    if len(literal) > 1024:
        raise UnsupportedPrecision('Numeric literal exceeds precision limit.')
    try:
        number = Decimal(literal)
    except InvalidOperation as exc:
        raise ValueError('Non-numeric measurement.') from exc
    if not number.is_finite() or abs(number.as_tuple().exponent) > 1024:
        raise UnsupportedPrecision('Non-finite measurement or unsupported scale.')
    return number


def _restore_excel_numbers(frame, stream):
    # The workbook reader supplies labels, dates, shared strings and styles.
    # Its converted floats cannot recover the original decimal from the <v> cell.
    cell_tag = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}c'
    value_tag = cell_tag[:-1] + 'v'
    row_tag = cell_tag[:-1] + 'row'
    for _, node in iterparse(stream, events=('end',)):
        if node.tag == row_tag:
            node.clear()
        if node.tag != cell_tag:
            continue
        if node.get('t', 'n') == 'n':
            row, col = coordinate_to_tuple(node.attrib['r'])
            literal = node.findtext(value_tag)
            if literal and 2 <= row <= len(frame) + 1 and col <= len(frame.columns):
                current = frame.iat[row-2, col-1]
                if type(current) in (float, int):
                    frame.iat[row-2, col-1] = _decimal(literal)
        node.clear()


def read_table(data, suffix, sheet):
    """Read a bounded worksheet or text file, preserving original text and numeric field identities."""
    if suffix in ('.csv', '.tsv'):
        frame = pd.read_csv(BytesIO(data), sep=',' if suffix == '.csv' else '\t', dtype=str,
                            keep_default_na=False, na_filter=False, nrows=100001)
        if sheet is not None:
            raise ValueError('Text inputs have no sheet selector.')
        sheets = []
    elif suffix == '.xlsx':
        with ZipFile(BytesIO(data)) as archive:
            if sum(item.file_size for item in archive.infolist()) > 128 * 1024 * 1024:
                raise ValueError('Workbook exceeds capture limit.')
            with pd.ExcelFile(BytesIO(data), engine='openpyxl') as book:
                sheets = book.sheet_names
                chosen = sheet or sheets[0]
                frame = book.parse(chosen, nrows=100001, dtype=object, keep_default_na=False, na_filter=False)
                with archive.open(book.book[chosen]._worksheet_path) as stream:
                    _restore_excel_numbers(frame, stream)
    else:
        raise ValueError('Unsupported input format.')
    if len(frame) > 100000 or len(frame.columns) > 4096:
        raise ValueError('Table exceeds capture limit.')
    return sheets, frame


def _label(value):
    if isinstance(value, Decimal):
        text = format(value, 'f')
        return text.rstrip('0').rstrip('.') if '.' in text else text
    return str(value)


def _select_rows(frame, filters):
    for key, expected in filters.items():
        if not isinstance(expected, str):
            raise ValueError('Filter values must be strings.')
        frame = frame[frame[key].map(_label) == expected]
    if frame.empty:
        raise ValueError('Group does not exist.')
    # Only the complete conjunction defines the group. A remaining text '1'
    # and numeric 1 cannot be distinguished by the current string selector.
    for key in filters:
        if len({type(value) for value in frame[key]}) > 1:
            raise ValueError('Ambiguous typed group.')
    return frame


def measurements(frame, column, filters, operation):
    """Select literal row labels, then exclude missing measured fields from every statistic."""
    selected = _select_rows(frame, filters or {})
    values = selected[column].dropna()
    values = values[~values.isin(_MISSING_VALUES)]
    if values.empty and operation != 'count':
        raise ValueError('No observed measurements.')
    return values


def aggregate(values, operation):
    """Use rationals through aggregation and subtraction; counts exclude blank observations."""
    if operation == 'count':
        return Fraction(len(values))
    numbers = [Fraction(_decimal(value)) for value in values]
    if operation == 'min':
        return min(numbers)
    if operation == 'max':
        return max(numbers)
    if operation == 'range':
        return max(numbers) - min(numbers)
    total = sum(numbers)
    return total / len(numbers) if operation == 'mean' else total


def _exact_text(value):
    if value.denominator == 1:
        return str(value.numerator)
    denominator = value.denominator
    for prime in (2, 5):
        while denominator % prime == 0:
            denominator //= prime
    if denominator > 1:
        return str(value)
    with localcontext() as context:
        context.prec = len(str(abs(value.numerator))) + 4 * len(str(value.denominator)) + 2
        return format(Decimal(value.numerator) / Decimal(value.denominator), 'f')


def encode_numbers(**fields):
    """Provide finite JSON numbers and exact decimal or rational strings for lossless rendering."""
    encoded = {}
    exact = {}
    approximate = []
    for field, value in fields.items():
        try:
            floating = float(value)
        except OverflowError as error:
            raise UnsupportedPrecision('Result exceeds finite JSON number range.') from error
        if not math.isfinite(floating) or (value and not floating):
            raise UnsupportedPrecision('Result exceeds finite JSON number range.')
        encoded[field] = value.numerator if value.denominator == 1 else floating
        exact[field] = _exact_text(value)
        if Fraction(str(encoded[field])) != value:
            approximate.append(field)
    return dict(**encoded, exact_values=exact, approximate_numeric_fields=approximate)
