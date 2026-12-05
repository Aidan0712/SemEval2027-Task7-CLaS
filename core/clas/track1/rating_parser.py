"""Supplemental explicit-rating parser; never infer scores from explanations."""
import re

VERSION='explicit_unique_rating_v1'

def parse_explicit(text):
    # Each standalone Rating label must have an entire 0/1/2 (optionally [[ ]]).
    # Multiple labels, invalid numbers, alternatives or conflicts are rejected.
    labels=list(re.finditer(r'(?im)^\s*Rating\s*:',text))
    hits=list(re.finditer(r'(?im)^\s*Rating\s*:\s*(?:\[\[([012])\]\]|([012]))[ \t]*(?=$|\r?\n|[.!])',text))
    if len(labels)!=1 or len(hits)!=1:return {'value':None,'parser_version':VERSION,'reason':'requires one explicit unambiguous standalone Rating label'}
    hit=hits[0];value=int(hit.group(1) or hit.group(2))
    other=re.findall(r'\[\[([012])\]\]',text)
    if any(int(v)!=value for v in other):return {'value':None,'parser_version':VERSION,'reason':'conflicting explicit bracket rating'}
    return {'value':value,'parser_version':VERSION,'span':[hit.start(),hit.end()],
            'evidence':hit.group(0).strip(),'reason':'one explicit unique Rating label; explanation ignored'}

def recover_attempts(attempts):
    evidence=[{'attempt':a['attempt'],**parse_explicit(a['raw'])} for a in attempts]
    found=[x for x in evidence if x['value'] is not None]
    # A second explicit but conflicting rating forbids recovery.
    values={x['value'] for x in found}
    labels=sum(len(re.findall(r'(?im)^\s*Rating\s*:',a['raw'])) for a in attempts)
    valid=len(found)==len(attempts) and len(values)==1 and labels==len(attempts)
    return {'value':found[0]['value'] if valid else None,'parser_version':VERSION,
            'attempt_evidence':evidence,'reason':'all saved attempts explicitly agree' if valid else 'not uniquely recoverable across saved attempts'}

COMMA_VERSION='explicit_unique_bracket_comma_v2'

def parse_comma(text):
    labels=list(re.finditer(r'(?im)^\s*Rating\s*:',text))
    hit=re.search(r'(?im)^\s*Rating\s*:\s*\[\[([012])\]\][ \t]*,[ \t]+(?=[A-Za-z])',text)
    if len(labels)!=1 or not hit:return None
    value=int(hit[1]);others=re.findall(r'\[\[([012])\]\]',text)
    if any(int(x)!=value for x in others):return None
    if re.search(r'(?i)\b(?:or|alternatively)\s+(?:\[\[)?[012]',text[hit.end():]):return None
    return {'value':value,'parser_version':COMMA_VERSION,'span':[hit.start(),hit.end()],
            'evidence':hit.group(0).strip(),'reason':'single explicit bracketed Rating followed by comma and explanation'}
