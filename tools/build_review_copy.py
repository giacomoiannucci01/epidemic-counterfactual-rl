"""Build a clean review archive while retaining the original licence."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import zipfile


def build(output):
    root = Path(__file__).resolve().parents[1]
    names = subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard'],
                                     cwd=root,text=True).splitlines()
    allowed = {'data','epidemic_rl','legacy','tests','reference','provenance'}
    top = {'README.md','RECOVERED_RESULTS.md','DATA_SOURCES.md','NOTICE','LICENSE',
           'CITATION.cff','CITATION.bib','pyproject.toml','requirements.txt'}
    files = {}
    replacements = [('https://github.com/giacomoiannucci01/epidemic-counterfactual-rl',
                     '[repository omitted for review]'),
                    ('Giacomo Iannucci','Anonymous Authors'),('giacomoiannucci01','anonymous'),
                    ('Iannucci','Anonymous'),('iannucci','anonymous'),('Giacomo','Anonymous'),
                    ('giacomo','anonymous'),('zczlgia','anonymous'),('giaco','anonymous')]
    def redact(value):
        for before,after in replacements:
            value = value.replace(before,after)
        return value
    for name in sorted(set(names)):
        path = root/name
        if not path.is_file():continue
        rel = Path(name)
        if len(rel.parts)>1 and rel.parts[0] not in allowed:continue
        if len(rel.parts)==1 and name not in top:continue
        if rel.parts[:2] in [('reference','development'),('provenance','archive')]:continue
        if '__pycache__' in rel.parts or path.suffix=='.pyc':continue
        data = path.read_bytes()
        if name != 'LICENSE' and path.suffix.lower() not in {'.npz','.xlsx','.png','.pdf'}:
            data = redact(data.decode('utf-8-sig')).encode('utf-8')
        if path.suffix.lower()=='.xlsx':
            stream = io.BytesIO()
            with zipfile.ZipFile(io.BytesIO(data)) as original, zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as updated:
                for item in original.infolist():
                    content = original.read(item)
                    if item.filename.startswith('docProps/') and item.filename.endswith('.xml'):
                        content = redact(content.decode('utf-8')).encode('utf-8')
                    updated.writestr(item,content)
            data = stream.getvalue()
        files[rel.as_posix()] = data
    readme = files['README.md'].decode('utf-8')
    readme = '\n'.join(line for line in readme.splitlines() if not line.startswith('git clone '))
    files['README.md'] = (readme.replace('cd epidemic-counterfactual-rl','cd counterfactual-rl-review')+'\n').encode()
    citation = files['CITATION.cff'].decode('utf-8')
    files['CITATION.cff'] = ('\n'.join(line for line in citation.splitlines()
        if not line.startswith(('repository-code:','url:')))+'\n').encode()
    citation = files['CITATION.bib'].decode('utf-8')
    files['CITATION.bib'] = ('\n'.join(line for line in citation.splitlines()
        if not line.lstrip().startswith('url ='))+'\n').encode()
    for name in list(files):
        if name.startswith('reference/completed_runs/') and name.endswith('/manifest.json'):
            manifest = json.loads(files[name])
            manifest['original_files_sha256'] = manifest['files_sha256']
            parent = name.rsplit('/',1)[0]
            manifest['files_sha256'] = {key:hashlib.sha256(files[parent+'/'+key]).hexdigest()
                                        for key in manifest['files_sha256']}
            files[name] = (json.dumps(manifest,indent=2)+'\n').encode()
    hash_path = 'provenance/data_sha256.json'
    original_hashes = json.loads(files[hash_path])
    files[hash_path] = (json.dumps({name:hashlib.sha256(files[name]).hexdigest()
                                  for name in original_hashes if name in files},indent=2)+'\n').encode()
    files['review_anonymisation.json'] = (json.dumps({
        'project_author_metadata_redacted':True,'public_repository_unchanged':True,
        'original_licence_retained':True,'identifying_attribution_retained_in':['LICENSE'],
        'development_archives_included':False,'temporary_outputs_included':False},indent=2)+'\n').encode()
    files['README.md'] += b'\nReview copy: author metadata are redacted; the original copyright notice is retained in LICENSE.\n'
    output = Path(output).resolve();output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as archive:
        for name,data in files.items():archive.writestr('counterfactual-rl-review/'+name,data)
    print(output)
    print(f'{len(files)} files; source, inputs and recovered runs only. Original LICENSE retained.')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    build(parser.parse_args().output)
