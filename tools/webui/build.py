"""Build the single-file Hub web UI.

The Hub serves only rexp/hub/web/index.html, so styles, scripts and the
optional mock API are inlined. Edit files in src/, then run:

    python tools/webui/build.py
"""
import pathlib

root = pathlib.Path(__file__).resolve().parent
src = root / 'src'
target = root.parents[1] / 'rexp' / 'hub' / 'web' / 'index.html'

shell = (src / 'shell.html').read_text(encoding='utf-8')
app = '\n'.join((src / f).read_text(encoding='utf-8') for f in ['core.js', 'cluster.js', 'runs.js', 'tune.js', 'settings.js', 'init.js'])
out = (shell.replace('/*STYLES*/', (src / 'styles.css').read_text(encoding='utf-8'))
            .replace('/*MOCK*/', (src / 'mock.js').read_text(encoding='utf-8'))
            .replace('/*APP*/', app))
target.write_text(out, encoding='utf-8')
print(f'{target.relative_to(root.parents[1])}: {len(out) // 1024} KB')
