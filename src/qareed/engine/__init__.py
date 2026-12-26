"""The prosody engine: text -> arudi units -> meter alignment -> rhyme."""
from .meters import BY_KEY, EXAMPLES, METERS, Meter
from .request import Request, parse_request
from .rhyme import LETTER_NAMES, VOWEL_NAME
from .scan import hemistich_cost, PoemScan, VerseScan, describe_errors, scan_poem, scan_text, split_verse, symbols
from .text import normalize, strip_marks
from .units import arudi_writing, hemistich_units, pattern

__all__ = ["BY_KEY", "EXAMPLES", "METERS", "Meter", "Request", "parse_request", "LETTER_NAMES", "VOWEL_NAME",
           "hemistich_cost", "PoemScan", "VerseScan", "describe_errors", "scan_poem", "scan_text", "split_verse", "symbols",
           "normalize", "strip_marks", "arudi_writing", "hemistich_units", "pattern"]
