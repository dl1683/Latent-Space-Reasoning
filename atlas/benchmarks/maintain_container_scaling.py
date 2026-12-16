from __future__ import annotations
import argparse, hashlib, html, json, math, os, platform, statistics, subprocess, sys, tempfile, time, uuid, zipfile
from pathlib import Path

parser = argparse.ArgumentParser(description='CPU-only Atlas mixed-container build, sync, and warm-orient scaling screen.')
parser.add_argument('--sizes', nargs='+', type=int, default=[50, 250, 1000], help='initial corpus file counts')
parser.add_argument('--orient-reps', type=int, default=25, help='warm orient calls measured per scale')
parser.add_argument('--warmups', type=int, default=5, help='unmeasured orient warmups per scale')
parser.add_argument('--work-dir', type=Path, help='optional new/empty directory for generated corpora and indexes')
parser.add_argument('--output-json', type=Path, help='optional results path (defaults to work-dir/results.json)')
args = parser.parse_args()
if any(n < 8 for n in args.sizes) or args.orient_reps < 1 or args.warmups < 0:
    parser.error('sizes must be >= 8, orient-reps >= 1, and warmups >= 0')
REPO = Path.cwd().resolve()
ROOT = (args.work_dir.expanduser().resolve() if args.work_dir else
        Path(tempfile.gettempdir()) / ('lsr_atlas_cpu_mixed_' + uuid.uuid4().hex[:8]))
if ROOT.exists() and any(ROOT.iterdir()):
    parser.error(f'work directory must be new or empty: {ROOT}')
ROOT.mkdir(parents=True, exist_ok=True)
os.environ.update({'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
                   'NUMEXPR_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':'-1'})

# Deterministic minimal one-page PDF writer (no timestamps or random IDs).
def make_pdf(text: str) -> bytes:
    text = text.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')
    stream = f'BT /F1 8 Tf 24 790 Td ({text}) Tj ET\n'.encode('ascii')
    objs = [
        b'<< /Type /Catalog /Pages 2 0 R >>',
        b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
        b'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>',
        b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
        b'<< /Length ' + str(len(stream)).encode('ascii') + b' >>\nstream\n' + stream + b'endstream',
    ]
    out = bytearray(b'%PDF-1.4\n%\xe2\xe3\xcf\xd3\n')
    offsets = [0]
    for n, obj in enumerate(objs, 1):
        offsets.append(len(out))
        out.extend(f'{n} 0 obj\n'.encode('ascii') + obj + b'\nendobj\n')
    xref = len(out)
    out.extend(f'xref\n0 {len(offsets)}\n'.encode('ascii'))
    out.extend(b'0000000000 65535 f \n')
    for off in offsets[1:]: out.extend(f'{off:010d} 00000 n \n'.encode('ascii'))
    out.extend(f'trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n'.encode('ascii'))
    return bytes(out)

def make_docx(text: str) -> bytes:
    xml = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
           '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
           '<w:body><w:p><w:r><w:t xml:space="preserve">' + html.escape(text) +
           '</w:t></w:r></w:p><w:sectPr/></w:body></w:document>').encode('utf-8')
    files = {
        '[Content_Types].xml': b'<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>',
        '_rels/.rels': b'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>',
        'word/document.xml': xml,
    }
    import io
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)
    return buf.getvalue()

def body(i: int, revision: int = 0) -> str:
    prefix = f'Fixture source {i:05d} revision {revision}. Synthetic public-free maintenance benchmark. '
    lines = [f'case_{i:05d}_line_{j:02d} relation alpha_{i%37:02d} joins beta_{(i*7+j)%53:02d} evidence token_{i:05d}_{j:02d}. '
             for j in range(25)]
    return prefix + ''.join(lines)

def write_source(path: Path, i: int, revision: int = 0) -> None:
    text = body(i, revision)
    suffix = path.suffix.lower()
    if suffix in ('.py', '.md'):
        data = ('# generated fixture\n' + text + '\n').encode('ascii') if suffix == '.md' else ('"""' + text + '"""\n').encode('ascii')
    elif suffix == '.pdf': data = make_pdf(text)
    elif suffix == '.docx': data = make_docx(text)
    else: raise ValueError(suffix)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)

def run_cli(args: list[str], env: dict[str, str]) -> tuple[float, dict]:
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, '-m', 'atlas.cli', *args], cwd=REPO, env=env, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    elapsed = time.perf_counter() - t0
    if p.returncode:
        raise RuntimeError(f'CLI failed ({p.returncode}): {p.stderr[-3000:]}\n{p.stdout[-1000:]}')
    start=p.stdout.find('{')
    if start < 0: raise RuntimeError(f'CLI emitted no JSON: {p.stdout!r} / {p.stderr!r}')
    return elapsed, json.loads(p.stdout[start:])

def sizes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob('*') if f.is_file())

def active_records(index: Path):
    from atlas.snapshot import AtlasSnapshot
    s = AtlasSnapshot.load(index)
    rows = []
    for uid in range(s._n):
        if s._active[uid]: rows.append(s._pointer_at(uid))
    return s, rows

def verify_snapshot(index: Path, corpus: Path, expected: set[str], *, target_edit: str,
                    old_edit_ids: set[int], added: str | None = None,
                    withdrawn: str | None = None) -> dict:
    from atlas.extract import verify_derived_span
    s, rows = active_records(index)
    active_sources = s.active_source_ids()
    if active_sources != expected:
        raise AssertionError(f'active source set mismatch: got {len(active_sources)}, expected {len(expected)}, extras={sorted(active_sources-expected)[:3]}, missing={sorted(expected-active_sources)[:3]}')
    if any(p.source_id not in expected for p in rows):
        raise AssertionError('stale pointer references a withdrawn/non-active source')
    if any(p.unit_id in old_edit_ids for p in rows):
        raise AssertionError('pre-edit pointer remains active')
    edited = [p for p in rows if p.source_id == target_edit]
    if not edited:
        raise AssertionError('edited source has no active pointers')
    added_rows = [p for p in rows if added is not None and p.source_id == added]
    if added is not None and not added_rows:
        raise AssertionError('added source has no active pointers')
    raw_edit = (corpus / target_edit).read_bytes()
    edit_sha = hashlib.sha256(raw_edit).hexdigest()
    if any(p.file_sha256 != edit_sha for p in edited):
        raise AssertionError('edited PDF pointer does not bind to current whole-file SHA')
    if withdrawn is not None and (any(p.source_id == withdrawn for p in rows) or withdrawn in s.source_census):
        raise AssertionError('withdrawn source remains live in pointer rows or source census')
    checked = 0
    verify_groups = [(target_edit, edited)] + ([(added, added_rows)] if added is not None else [])
    for sid, ptrs in verify_groups:
        raw = (corpus / sid).read_bytes()
        for p in ptrs:
            verify_derived_span(raw, file_sha256=p.file_sha256, extractor_spec_sha256=p.extractor_spec_sha256,
                                locator=p.locator, utf8_start=p.utf8_start, utf8_end=p.utf8_end,
                                derived_span_sha256=p.derived_span_sha256)
            checked += 1
    return {'active_sources': len(active_sources), 'active_units': len(rows),
            'active_derived_units': sum(p.kind == 'derived' for p in rows),
            'verified_changed_container_spans': checked,
            'withdrawal_checked': withdrawn is not None,
            'withdrawn_absent': withdrawn is not None and withdrawn not in s.source_census,
            'old_edit_rows_inactive': True}

thread_env = os.environ.copy()
thread_env.update({'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':'-1','PYTHONPATH':os.pathsep.join([str(REPO),os.environ.get('PYTHONPATH','')])})
results = {'schema':'atlas_cpu_mixed_container_benchmark.v1','branch_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
           'encoder':'hashing (no neural model loaded)','cpu_threads_env':1,'fixture':'deterministic synthetic .py/.md/.pdf/.docx; generated in temp; not a semantic benchmark',
           'platform':platform.platform(),'python':platform.python_version(),'logical_cpus':os.cpu_count(),'temp_root':str(ROOT),'orient_reps':args.orient_reps,'warmups':args.warmups,'scales':[]}

for n in args.sizes:
    corpus = ROOT / f'corpus_{n}'; index = ROOT / f'index_{n}'; corpus.mkdir()
    ext = ('.py','.md','.pdf','.docx')
    for i in range(n): write_source(corpus / f'source_{i:05d}{ext[i%4]}', i)
    build_s, build_out = run_cli(['maintain',str(corpus),'--index',str(index),'--encoder','hashing','--containers'],thread_env)
    if build_out['sources_seen'] != n: raise AssertionError(f'build saw {build_out["sources_seen"]}, expected {n}')
    noop_s, noop_out = run_cli(['maintain',str(corpus),'--index',str(index),'--encoder','hashing','--containers'],thread_env)
    if noop_out['sources_unchanged'] != n or noop_out['saved']:
        raise AssertionError(f'no-op sync failed to stream all unchanged sources: {noop_out}')
    target_edit = next(f.name for f in sorted(corpus.iterdir()) if f.suffix=='.pdf')
    target_withdraw = next(f.name for f in sorted(corpus.iterdir()) if f.suffix=='.py')
    initial_sources = {f.relative_to(corpus).as_posix() for f in corpus.iterdir() if f.is_file()}
    _, old_rows = active_records(index)
    old_edit_ids = {p.unit_id for p in old_rows if p.source_id == target_edit}
    # One-file PDF edit, DOCX add, and raw-source withdrawal. Each sync is timed independently.
    edit_path=corpus/target_edit; write_source(edit_path, int(target_edit[7:12]), revision=1)
    edit_s, edit_out=run_cli(['maintain',str(corpus),'--index',str(index),'--encoder','hashing','--containers'],thread_env)
    edit_checks=verify_snapshot(index,corpus,initial_sources,target_edit=target_edit,
                                old_edit_ids=old_edit_ids)
    added='added_document.docx'; write_source(corpus/added, n+101, revision=0)
    add_s, add_out=run_cli(['maintain',str(corpus),'--index',str(index),'--encoder','hashing','--containers'],thread_env)
    after_add=initial_sources|{added}
    add_checks=verify_snapshot(index,corpus,after_add,target_edit=target_edit,
                               old_edit_ids=old_edit_ids,added=added)
    (corpus/target_withdraw).unlink()
    withdraw_s, withdraw_out=run_cli(['maintain',str(corpus),'--index',str(index),'--encoder','hashing','--containers'],thread_env)
    expected=after_add-{target_withdraw}
    withdraw_checks=verify_snapshot(index,corpus,expected,target_edit=target_edit,
                                    old_edit_ids=old_edit_ids,added=added,withdrawn=target_withdraw)
    # Warm in-process orient latency: one loaded snapshot/encoder, five warmups, 25 measured calls.
    from atlas.__main__ import _make_encoder
    from atlas.engine import Atlas
    enc=_make_encoder('hash',dim=256,device='cpu'); atlas=Atlas.load(index,enc)
    query='Which synthetic evidence connects alpha relation to the beta conclusion across source files?'
    for _ in range(args.warmups): atlas.orient(query,k=8)
    samples=[]
    for _ in range(args.orient_reps):
        t0=time.perf_counter(); atlas.orient(query,k=8); samples.append((time.perf_counter()-t0)*1000)
    ordered=sorted(samples); p95=ordered[math.ceil(.95*len(ordered))-1]
    results['scales'].append({'files_initial':n,'mixed_files_initial':{e:sum(1 for i in range(n) if ext[i%4]==e) for e in ext},
        'cold_build_s':round(build_s,4),'no_op_sync_s':round(noop_s,4),'edit_pdf_sync_s':round(edit_s,4),'add_docx_sync_s':round(add_s,4),'withdraw_py_sync_s':round(withdraw_s,4),
        'index_bytes_after_changes':sizes(index),'warm_orient_ms':{'n':len(samples),'median':round(statistics.median(samples),3),'p95':round(p95,3),'load_included':False,'warmups':args.warmups},
        'maintain_summary':{'no_op_sources_unchanged':noop_out['sources_unchanged'],'edit_sources_changed':edit_out['sources_added_or_edited'],'edit_sources_unchanged':edit_out['sources_unchanged'],'edit_retired_units':edit_out['report']['retired_units'],'add_sources_added':add_out['sources_added_or_edited'],'add_sources_unchanged':add_out['sources_unchanged'],'withdraw_sources':withdraw_out['sources_withdrawn'],'withdraw_sources_unchanged':withdraw_out['sources_unchanged'],'withdraw_retired_units':withdraw_out['report']['retired_units']},
        'pointer_checks':{'after_edit':edit_checks,'after_add':add_checks,'after_withdraw':withdraw_checks}})
    del atlas, enc

out=(args.output_json.expanduser().resolve() if args.output_json else ROOT/'results.json'); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(results,indent=2,sort_keys=True)+'\n',encoding='utf-8')
print(json.dumps(results,indent=2,sort_keys=True))
