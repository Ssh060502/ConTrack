"""Explicit, reversible dependency compatibility profile for this Isaac Lab commit.

Only Lab's Starlette dependency declaration is patched. No simulation code is
changed. This profile is for local simulation/RL, not an exposed HTTP service.
Default is inspection; --apply performs the recorded changes using this Python.
"""
from __future__ import annotations
import argparse
from importlib import metadata
from pathlib import Path
import subprocess
import sys

COMMIT='42e61645c96bac08135566634785cdc87728d5ab'
PINS='''torch==2.7.0+cu128
torchvision==0.22.0+cu128
torchaudio==2.7.0+cu128
tensordict==0.8.3
rsl-rl-lib==3.1.2
packaging==23.0
setuptools==81.0.0
wheel==0.45.1
wandb==0.19.11
click==8.1.7
idna==3.10
psutil==5.9.8
typing_extensions==4.12.2
fastapi==0.115.7
starlette==0.45.3
pytest==8.4.2
huggingface-hub==0.36.0
ipython==8.37.0
'''


def locate_patch(root):
    directory=Path(root)/'source/isaaclab'
    matches=[]
    for name in ('setup.py','setup.cfg','pyproject.toml'):
        path=directory/name
        if path.is_file():
            text=path.read_text(encoding='utf-8')
            if 'starlette==0.49.1' in text or 'starlette==0.45.3' in text:
                matches.append((path,text))
    if len(matches)!=1:
        raise ValueError('Expected exactly one Lab dependency file with the Starlette pin; no files changed')
    path,text=matches[0]
    if text.count('starlette==0.49.1')+text.count('starlette==0.45.3')!=1:
        raise ValueError('Ambiguous Starlette declaration; no files changed')
    return path,text


def patch_lab(root):
    path,text=locate_patch(root)
    if 'starlette==0.45.3' in text:
        return path,False
    backup=path.with_name(path.name+'.pre_contrack_isaac51.bak')
    if backup.exists():
        if backup.read_text(encoding='utf-8')!=text:
            raise ValueError('Existing backup differs; refusing to overwrite it or patch source')
    else:
        with backup.open('x',encoding='utf-8',newline='') as file:file.write(text)
    path.write_text(text.replace('starlette==0.49.1','starlette==0.45.3'),encoding='utf-8')
    return path,True


def httpx2_dependents():
    from packaging.requirements import Requirement
    result=[]
    for dist in metadata.distributions():
        for value in dist.requires or []:
            req=Requirement(value)
            if req.name.lower().replace('_','-')!='httpx2':continue
            if req.marker is None or req.marker.evaluate({'extra':''}):
                result.append(dist.metadata['Name'])
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--isaaclab-root',required=True)
    parser.add_argument('--constraints',default='/root/autodl-tmp/isaac_constraints.txt')
    parser.add_argument('--apply',action='store_true')
    args=parser.parse_args()
    root=Path(args.isaaclab_root).expanduser().resolve()
    commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    if commit!=COMMIT:raise ValueError(f'Unexpected Isaac Lab commit: {commit}; no changes made')
    path,_=locate_patch(root)
    print('Lab dependency declaration:',path)
    print('Patch: starlette==0.49.1 -> starlette==0.45.3; no simulation code changes.')
    print(PINS)
    if not args.apply:
        print('Inspection only; use --apply to perform this compatibility profile.');return
    if sys.version_info[:2]!=(3,11):raise ValueError('Activate the Python 3.11 env_isaaclab first')
    path,changed=patch_lab(root)
    constraints=Path(args.constraints).expanduser().resolve()
    constraints.parent.mkdir(parents=True,exist_ok=True)
    constraints.write_text(PINS,encoding='utf-8')
    patch=subprocess.check_output(['git','-C',str(root),'diff','--',str(path.relative_to(root))],text=True)
    (constraints.parent/'isaaclab_isaac51_compat.patch').write_text(patch,encoding='utf-8')
    print('Lab dependency patch applied:',changed,flush=True)
    subprocess.run([sys.executable,'-m','pip','install','--no-cache-dir','--no-build-isolation',
                    '-c',str(constraints),'-r',str(constraints),'-e',str(root/'source/isaaclab'),
                    '--extra-index-url','https://download.pytorch.org/whl/cu128'],check=True)
    # The downgraded Hub uses requests, not httpx2. Do not remove other users' deps.
    try:metadata.distribution('httpx2')
    except metadata.PackageNotFoundError:pass
    else:
        parents=httpx2_dependents()
        if parents:raise RuntimeError(f'httpx2 still required by {parents}; retained it, inspect these dependencies')
        subprocess.run([sys.executable,'-m','pip','uninstall','-y','httpx2'],check=True)
    subprocess.run([sys.executable,'-m','pip','check'],check=True)
    freeze=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)
    (constraints.parent/'isaac51_environment_resolved.txt').write_text(freeze,encoding='utf-8')
    print('Dependency check passed. Runtime/ConTrack tests are still required.')


if __name__=='__main__':main()
