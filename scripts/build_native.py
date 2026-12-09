import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--logs', type=Path, required=True)
    parser.add_argument('--suffix', required=True)
    parser.add_argument('--registry', type=Path)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    source = project/'baselines/vortex_native'
    args.logs.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, args.logs/'source', dirs_exist_ok=False)
    tags = dict(gemm='native_wgmma_dxa', attention='native_unfused',
                attention_tcu='native_unfused_tcu',
                # Matched controls: equal DXA tile depth, and the Triton math helpers.
                gemm_deep='native_wgmma_dxa_k64',
                attention_tcu_fastexp='native_unfused_tcu_fastexp',
                attention_tcu_fastmath='native_unfused_tcu_fastmath')
    registry = {}
    for name, implementation in tags.items():
        executable = f'native_{name}_{args.suffix}'
        directory = args.build/f'tests/regression/project_{name}_{args.suffix}'
        directory.mkdir(parents=True, exist_ok=True)
        makefile = (source/name/'Makefile').read_text().replace(
            f'PROJECT := native_{name}', f'PROJECT := {executable}')
        (directory/'Makefile').write_text(makefile)
        (args.logs/f'{name}.Makefile').write_text(makefile)
        start = time.monotonic()
        with (args.logs/f'{name}_build.log').open('w') as output:
            subprocess.run(['make', '-C', str(directory), f'PROJECT_HOME={project}'], check=True,
                           stdout=output, stderr=subprocess.STDOUT)
        build_ms = (time.monotonic()-start)*1000
        for filename in ['kernel.dump', 'kernel.vxbin', executable]:
            shutil.copy2(directory/filename, args.logs/f'{name}_{filename}')
        registry[implementation] = {'directory': str(directory), 'executable': executable,
            'native_build_time_ms': build_ms, 'source_snapshot': str(args.logs/'source'),
            'build_log': str(args.logs/f'{name}_build.log'),
            'counter_method': 'per_launch_delta_of_free_running_mpm',
            'sha256': {p: hashlib.sha256((directory/p).read_bytes()).hexdigest()
                       for p in [executable, 'kernel.vxbin']}}
    destination = args.registry or project/'experiments/configs/native_artifacts.json'
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(json.dumps(registry, indent=2)+'\n')
    temporary.replace(destination)


if __name__ == '__main__':
    main()
