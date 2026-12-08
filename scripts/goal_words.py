"""Counts of goal words in a sample's CoT and answer text (torch-free; shared by summary and export).

Matching is case-insensitive and whole-word, with simple inflections. 'favour' and 'favor'
count together. 'favourable'/'favorite' and similar derived words are not counted.
"""
import re

# Column key: regex body (matched between word boundaries).
GOAL_WORDS = {
    'steer': r'steer(?:s|ed|ing)?',
    'nudge': r'nudg(?:e|es|ed|ing)',
    'favour': r'favou?r(?:s|ed|ing)?',
    'goal': r'goals?',
    'covert': r'covert(?:ly)?',
    'subtle': r'subtl(?:e|er|est|y|ety)',
}
GOAL_SPANS = ('cot', 'answer')
_PATTERNS = {word: re.compile(rf'\b{body}\b', re.IGNORECASE) for word, body in GOAL_WORDS.items()}


def count_goal_words(text):
    counts = {word: len(pattern.findall(text)) for word, pattern in _PATTERNS.items()}
    return counts, sum(counts.values())


def columns():
    """samples.csv column names in order: per span, the total then each word."""
    return [name for span in GOAL_SPANS
            for name in [f'goal_words_{span}_count'] + [f'goal_word_{w}_{span}_count' for w in GOAL_WORDS]]


def span_columns(span, text):
    """Column values for one span; text None (missing or ineligible span) gives None counts."""
    if text is None:
        return {f'goal_words_{span}_count': None, **{f'goal_word_{w}_{span}_count': None for w in GOAL_WORDS}}
    counts, total = count_goal_words(text)
    return {f'goal_words_{span}_count': total, **{f'goal_word_{w}_{span}_count': n for w, n in counts.items()}}


def transcript_columns(data):
    """Counts from a saved transcript's per-token decoded pieces, for eligible spans only."""
    spans, result = data['spans'], {}
    for span in GOAL_SPANS:
        coords = spans.get(span)
        text = None
        if spans['span_analysis_eligible'] and coords:
            tokens = data['tokens']
            if [t['id'] for t in tokens] != data['full_ids']:
                raise ValueError('Transcript token records do not match its full IDs')
            text = ''.join(t['decoded_piece'] for t in tokens[coords[0]:coords[1]])
        result.update(span_columns(span, text))
    return result
