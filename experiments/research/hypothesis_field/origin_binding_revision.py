"""Public diagnostic: versioned Unicode normalization and provenance binding.
Requires CPython with UCD 15.1.0 and ucd_3_2_0. No project gate inputs.
"""
import collections
import itertools
import json
import math
import unicodedata as u

# Independently documented historical corrections, Unicode Corrigendum #4.
# https://www.unicode.org/versions/corrigendum4.html
CORRECTIONS = {
    0x2F868: (0x2136A, 0x36FC),
    0x2F874: (0x5F33, 0x5F53),
    0x2F91F: (0x43AB, 0x243AB),
    0x2F95F: (0x7AAE, 0x7AEE),
    0x2F9BF: (0x4D57, 0x45D7),
}
FORMS = ('NFC', 'NFD', 'NFKC', 'NFKD')


def pairs(groups):
    return {tuple(sorted(p)) for group in groups.values()
            for p in itertools.combinations(group, 2)}


def hexpair(pair):
    return [f'U+{n:04X}' for n in pair]


def run():
    assert u.unidata_version == '15.1.0'
    assert u.ucd_3_2_0.unidata_version == '3.2.0'
    old = u.ucd_3_2_0
    # Assigned by the old database's category test; includes private-use
    # characters, excludes surrogates and category Cn. Not a corpus sample.
    domain = [n for n in range(0x110000) if not 0xD800 <= n <= 0xDFFF
              and old.category(chr(n)) != 'Cn']
    result = {'old_ucd': old.unidata_version, 'new_ucd': u.unidata_version,
              'domain': len(domain), 'forms': {}}
    for form in FORMS:
        before = collections.defaultdict(list)
        after = collections.defaultdict(list)
        changed = set()
        naive_errors = patch_errors = 0
        for n in domain:
            a = old.normalize(form, chr(n))
            b = u.normalize(form, chr(n))
            before[a].append(n)
            after[b].append(n)
            if a != b:
                changed.add(n)
            naive_errors += u.normalize(form, a) != b
            # Exact source-ID-addressed patch on already encoded singleton
            # sources. Corrections are supplied, not learned.
            patch = chr(CORRECTIONS[n][1]) if n in CORRECTIONS else a
            patch_errors += patch != b
        assert changed == set(CORRECTIONS)
        assert naive_errors == 5 and patch_errors == 0
        x, y = pairs(before), pairs(after)
        lost, gained = x-y, y-x
        assert len(lost) == len(gained) == 5
        hist_before = collections.Counter(map(len, before.values()))
        hist_after = collections.Counter(map(len, after.values()))
        assert hist_before == hist_after
        result['forms'][form] = {
            'old_classes': len(before), 'new_classes': len(after),
            'same_class_size_histogram': hist_before == hist_after,
            'changed_sources': len(changed), 'renormalize_old_code_errors': naive_errors,
            'source_id_patch_errors': patch_errors,
            'old_equal_pairs': len(x), 'new_equal_pairs': len(y),
            'lost_equal_pairs': [hexpair(p) for p in sorted(lost)],
            'gained_equal_pairs': [hexpair(p) for p in sorted(gained)],
        }
    # Construct sequences of each independently specified correction pair.
    # Same old normalized text AND same source-ID multiset; different order.
    # n=16, exactly 8 corrected occurrences. Each output is distinct.
    n, k = 16, 8
    for form in FORMS:
        distinct = total = 0
        for c, (a, b) in CORRECTIONS.items():
            assert old.normalize(form, chr(c)) == chr(a)
            assert u.normalize(form, chr(c)) == chr(b)
            assert u.normalize(form, chr(a)) == chr(a)
            seen = set()
            for indices in itertools.combinations(range(n), k):
                pos = set(indices)
                src = ''.join(chr(c if i in pos else a) for i in range(n))
                assert old.normalize(form, src) == chr(a)*n
                assert src.count(chr(c)) == k and src.count(chr(a)) == n-k
                direct = u.normalize(form, src)
                restored = ''.join(chr(b if i in pos else a) for i in range(n))
                assert direct == restored
                seen.add(direct)
                total += 1
            assert len(seen) == math.comb(n, k)
            distinct += len(seen)
        result['forms'][form]['constructed_sequences'] = total
        result['forms'][form]['distinct_outputs_summed_over_pairs'] = distinct
    result['minimum_bits_for_one_pair_fixed_count'] = (math.comb(n,k)-1).bit_length()
    return result


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, sort_keys=True))
