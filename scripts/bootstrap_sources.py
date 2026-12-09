"""Fetch clean upstream sources at the commits in environment.lock."""

import json
from pathlib import Path
import subprocess


PROJECT = Path(__file__).resolve().parents[1]


def checkout(path, url, commit):
    if (path/'.git').exists():
        current = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'],
                                          text=True).strip()
        if current != commit:
            raise RuntimeError(f'{path} is at {current}; expected {commit}')
        return
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise RuntimeError(f'refusing to replace a nonempty directory: {path}')
    subprocess.run(['git', 'init', str(path)], check=True)
    subprocess.run(['git', '-C', str(path), 'remote', 'add', 'origin', url], check=True)
    subprocess.run(['git', '-C', str(path), 'fetch', '--depth=1', 'origin', commit], check=True)
    subprocess.run(['git', '-C', str(path), 'checkout', '--detach', commit], check=True)


def main():
    lock = json.loads((PROJECT/'environment.lock').read_text())
    for name in ['vortex', 'triton']:
        checkout(PROJECT/'external'/name, lock[name]['repository'], lock[name]['commit'])
    vortex = PROJECT/'external/vortex'
    for name, commit in lock['submodules'].items():
        url = subprocess.check_output(['git', 'config', '-f', str(vortex/'.gitmodules'),
                                       '--get', f'submodule.third_party/{name}.url'], text=True).strip()
        checkout(vortex/'third_party'/name, url, commit)
    repositories = {'argparse': 'p-ranav/argparse', 'spdlog': 'gabime/spdlog',
                    'yaml-cpp': 'jbeder/yaml-cpp'}
    for name, commit in lock['ramulator_dependencies'].items():
        checkout(vortex/'third_party/ramulator/ext'/name,
                 f'https://github.com/{repositories[name]}.git', commit)


if __name__ == '__main__':
    main()
