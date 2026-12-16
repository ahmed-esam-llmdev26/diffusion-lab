import json, glob, os
for f in sorted(glob.glob('/home/sandbox/dl/materials-src/*.ipynb')):
    nb = json.load(open(f))
    cells = nb.get('cells', [])
    md = []
    for c in cells:
        if c.get('cell_type') == 'markdown':
            src = ''.join(c.get('source', []))
            for line in src.splitlines():
                if line.startswith('#'):
                    md.append(line.strip())
    code = sum(1 for c in cells if c.get('cell_type') == 'code')
    print('=== ' + os.path.basename(f))
    print('cells: %d (code %d)' % (len(cells), code))
    print(' / '.join(md[:26]))
    print()
