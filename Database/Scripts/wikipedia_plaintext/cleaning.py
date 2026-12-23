"""Conservative selection of source sentences; never paraphrases or deletes words."""
import re
from collections import Counter
from functools import lru_cache

import spacy
from wordfreq import zipf_frequency

VERSION = '1.3.0'
STOP_SECTIONS = {'references', 'notes', 'footnotes', 'sources', 'bibliography',
                 'further reading', 'external links', 'see also', 'citations',
                 'notes and references', 'references and notes', 'works cited'}
ARCHAIC = re.compile(r'\b(?:thou|thee|thy|thine|ye|hath|doth|dost|hast|shalt|'
                     r'wilt|whilst|wherefore|heretofore|hitherto|thenceforth|'
                     r'wherewith|therewith|wherein|thereof|therein|aforementioned|'
                     r'betwixt|ere|nay|verily|forsooth|aught|naught)\b', re.I)
QUOTE = re.compile(r'["“”„«»‘`]|(?<![A-Za-z])[\x27’]|[\x27’](?![A-Za-z])')
ALLOWED = re.compile(r"^[A-Za-z0-9 ,.;!?'-]+$")
URL = re.compile(r'(?:https?://|www\.|\b\w+\.(?:com|org|net|edu)\b|@)', re.I)
META = re.compile(r'\b(?:ISBN|ISSN|doi|retrieved|accessed|citation needed|'
                  r'edit this|Wikimedia|Wikipedia|disambiguation)\b', re.I)
CONTEXT = re.compile(r'^(?:He|She|It|They|These|Those|This|Such|His|Her|Their|Its)\b')
QUOTE_INTRO = re.compile(r'\b(?:said|says|wrote|writes|as follows|described|stated|'
                        r'declared|explained|reads|noted|remarked|defined|definition|'
                        r'quotation|quote|observed|recalled)\b.*:\s*$', re.I)


def normalize(text):
    # Typography and whitespace only; retain every lexical item and its order.
    return ' '.join(text.replace('’', "'").split())


def duplicate_key(text):
    return re.sub(r'[^a-z0-9]+', ' ', text.lower()).strip()


def estimated_syllables(word):
    word = word.lower()
    count = len(re.findall(r'[aeiouy]+', word))
    if word.endswith('e') and not word.endswith(('le', 'ye')):
        count -= 1
    return max(1, count)


def basic_reason(text):
    if not 50 <= len(text) <= 250:
        return 'length'
    if QUOTE.search(text):
        return 'quotation_or_dialogue'
    if URL.search(text) or META.search(text):
        return 'url_or_metadata'
    if not ALLOWED.fullmatch(text):
        return 'markup_symbols_or_parentheses'
    if not re.match(r'^[A-Z][A-Za-z]', text) or text[-1] != '.':
        return 'incomplete_or_non_declarative'
    if re.search(r'\.\.|--|[,;]\s*[,.!?]|\b\d+\.\s|\s[,.;!?]', text):
        return 'formatting_or_list'
    if ARCHAIC.search(text):
        return 'archaic_or_formal'
    if CONTEXT.search(text):
        return 'context_dependent_opening'
    if text.count(',') > 3 or text.count(';') > 1:
        return 'clause_complexity'
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text)
    if not 8 <= len(words) <= 42 or any(len(w) > 20 for w in words):
        return 'word_count_or_complexity'
    if any(w.isupper() and len(w) > 1 for w in words):
        return 'acronym_or_uppercase'
    grade_estimate = .39 * len(words) + 11.8 * sum(estimated_syllables(w) for w in words) / len(words) - 15.59
    if grade_estimate > 14:
        return 'readability_complexity'
    return None


@lru_cache(maxsize=50000)
def frequency(word):
    return zipf_frequency(word.lower(), 'en')


def grammar_reason(doc):
    if len(list(doc.sents)) != 1:
        return 'ambiguous_sentence_boundary'
    root = next((t for t in doc if t.dep_ == 'ROOT'), None)
    if root is None or root.pos_ not in {'VERB', 'AUX'}:
        return 'missing_predicate'
    if not any(t.dep_ in {'nsubj', 'nsubjpass', 'csubj'} for t in root.children):
        return 'missing_subject'
    if not any(t.tag_ in {'VBD', 'VBP', 'VBZ', 'MD'}
               for t in [root, *list(root.children)]):
        return 'missing_finite_verb'
    if sum(t.dep_ in {'relcl', 'advcl', 'ccomp', 'xcomp'} for t in doc) > 2:
        return 'clause_complexity'
    if any(t.i > 0 and t.text[0].isupper() and t.pos_ in {'NOUN', 'VERB', 'ADV'}
           for t in doc if t.is_alpha):
        return 'irregular_common_word_capitalization'
    words = [t for t in doc if t.is_alpha]
    last = next((t for t in reversed(doc) if not t.is_punct and not t.is_space), None)
    if last and last.pos_ in {'ADP', 'DET', 'CCONJ', 'SCONJ', 'PART'} and last.dep_ != 'prt':
        return 'incomplete_ending'
    if last and last.is_alpha and not last.is_stop and len(last.text) <= 3 \
            and (last.pos_ == 'PROPN' or len(last.text) <= 2) and frequency(last.text) < 4:
        return 'uncertain_terminal_abbreviation'
    if sum(t.pos_ == 'PROPN' for t in words) / max(1, len(words)) > .3:
        return 'proper_name_density'
    lexical = [t for t in words if t.pos_ != 'PROPN' and len(t.text) > 2]
    frequencies = [max(frequency(t.text), frequency(t.lemma_)) for t in lexical]
    # Reject entire uncertain sentences, never replace or remove a rare word.
    if any(f < 2.5 for f in frequencies):
        return 'unfamiliar_vocabulary'
    if sum(f < 3.5 for f in frequencies) > max(1, len(frequencies) * .12):
        return 'difficult_vocabulary_density'
    if words and sum(len(t.text) >= 10 for t in words) / len(words) > .18:
        return 'long_word_density'
    if any(t.pos_ == 'X' for t in doc):
        return 'unclassified_language'
    return None


class Cleaner:
    def __init__(self):
        self.splitter = spacy.blank('en')
        self.splitter.add_pipe('sentencizer')
        self.nlp = spacy.load('en_core_web_sm', disable=['ner'])

    def clean(self, text, title):
        reasons = Counter()
        candidates = []
        extracted = 0
        footer = False
        quoted_section = False
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            heading = line.strip(' =#:').lower()
            # Extractors can remove block-quote formatting and quotation marks.
            # Once a quote is explicitly introduced, reject conservatively until
            # the next short heading rather than guessing where quoted prose ends.
            if len(line) < 120 and not re.search(r'[.!?:]["”\x27’]?$', line):
                quoted_section = False
            if QUOTE_INTRO.search(line):
                quoted_section = True
            if heading in STOP_SECTIONS:
                footer = True
            section_reason = None
            if footer:
                section_reason = 'reference_or_back_matter'
            elif quoted_section:
                section_reason = 'introduced_quotation_section'
            elif line == title or not re.search(r'[.!?]["”\x27’]?$', line):
                section_reason = 'heading_list_or_fragment'
            elif re.match(r'^(?:[*#;:|•\-]|\d+[.)]\s)', line):
                section_reason = 'heading_list_or_fragment'
            elif QUOTE.search(line):
                # Reject the full paragraph to avoid keeping the interior of a quotation.
                section_reason = 'quoted_paragraph'
            for span in self.splitter(line).sents:
                original = span.text.strip()
                if not original:
                    continue
                extracted += 1
                sentence = normalize(original)
                reason = section_reason or basic_reason(sentence)
                if not reason and re.match(r'\s*[a-z]', line[span.end_char:]):
                    reason = 'ambiguous_sentence_boundary'
                if reason:
                    reasons[reason] += 1
                else:
                    candidates.append((sentence, original))
        accepted = []
        for (sentence, original), doc in zip(candidates, self.nlp.pipe(
                (s for s, _ in candidates), batch_size=128)):
            reason = grammar_reason(doc)
            if reason:
                reasons[reason] += 1
            else:
                accepted.append((sentence, original))
        assert extracted == sum(reasons.values()) + len(accepted)
        return extracted, reasons, accepted
