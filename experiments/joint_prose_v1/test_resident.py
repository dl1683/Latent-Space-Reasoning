"""Run after the demo: test a source-free resident process and strict API."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from prose_world import World, load_corpus, encode, panel


def test(corpus, state):
    docs, pin = load_corpus(corpus)
    ids, vocab, B, bridge = encode(docs)
    cases, _ = panel(docs, ids, vocab, B, bridge)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        shutil.copyfile(Path(__file__).with_name('prose_world.py'), d/'prose_world.py')
        shutil.copyfile(state, d/'world.npz')
        proc = subprocess.Popen([sys.executable, 'prose_world.py', 'serve', 'world.npz'],
                                cwd=d, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True,
                                env=dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1'))
        try:
            def send(req):
                proc.stdin.write(json.dumps(req)+'\n'); proc.stdin.flush()
                return json.loads(proc.stdout.readline())
            for i, (terms, gold) in enumerate(cases):
                got = send({'terms': terms, 'pin': pin})
                assert got['counts'] == gold and got['source_replays'] == 0
                if i == 0:
                    (d/'world.npz').unlink()
            invalid = [{'terms': list(cases[0][0]), 'pin': 'wrong'},
                       {'terms': ['nonsense']*3, 'pin': pin},
                       {'terms': {'foo': 1}, 'pin': pin},
                       {'terms': ['socket']*3, 'pin': pin, 'ablate': True}]
            for req in invalid:
                assert 'error' in send(req)
            proc.stdin.close()
            assert proc.wait(timeout=5) == 0
        finally:
            if proc.poll() is None:
                proc.kill(); proc.wait()
    try:
        World(Path(state).with_name('initial.npz'))
    except ValueError:
        pass
    else:
        raise AssertionError('unadmitted world opened')
    return dict(resident_queries=len(cases), rejected_requests=len(invalid),
                unadmitted_refusal=True, removed_state_after_first_query=True)


if __name__ == '__main__':
    print(json.dumps(test(sys.argv[1], sys.argv[2]), indent=2))
