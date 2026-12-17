"""Validate the library-only wheel and sdist; no native runtime imports."""
from __future__ import annotations

import argparse
import hashlib
import json
from email.parser import BytesParser
from pathlib import Path, PurePosixPath
import tarfile
import tomllib
import zipfile

FORBIDDEN_SUFFIXES = {'.pt', '.pth', '.onnx', '.engine', '.plan', '.dll', '.so', '.pyd', '.pyc'}
EXCLUDED_DIRS = {'scripts', 'tests', 'weights', 'test_data', 'benchmark_results', 'docs', 'ci_reports', '__pycache__', 'build', 'dist', '.venv'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_members(names):
    for name in names:
        p = PurePosixPath(name)
        require(not p.is_absolute() and '..' not in p.parts and '\\' not in name, f'Unsafe path: {name}')
        require(not any(part in EXCLUDED_DIRS or part.startswith('edge-inference-') or part.startswith('.edge-inference-') or part.startswith('.venv') for part in p.parts), f'Excluded directory: {name}')
        require(p.suffix.lower() not in FORBIDDEN_SUFFIXES, f'Excluded artifact: {name}')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_license_metadata(metadata, label, expression, files):
    require(metadata.get_all('License-Expression', []) == [expression],
            f'{label}: incorrect License-Expression')
    require(sorted(metadata.get_all('License-File', [])) == sorted(files),
            f'{label}: incorrect License-File fields')
    version = metadata['Metadata-Version']
    require(version is not None and tuple(map(int, version.split('.'))) >= (2, 4),
            f'{label}: PEP 639 requires Metadata-Version >= 2.4')


def verify(dist: Path, root: Path):
    project = tomllib.loads((root / 'pyproject.toml').read_text(encoding='utf-8'))['project']
    expression = project.get('license')
    license_files = project.get('license-files')
    require(expression == 'AGPL-3.0-only', 'Expected AGPL-3.0-only project license')
    require(license_files == ['LICENSE', 'THIRD_PARTY_NOTICES.md'], 'Expected project license and third-party notices')
    license_path = root / 'LICENSE'
    license_contents = {}
    for name in license_files:
        path = root / name
        require(path.is_file(), f'Missing {name} in source tree')
        license_contents[name] = path.read_bytes()
        require(bool(license_contents[name].strip()), f'Empty {name} in source tree')
    stem = project['name'].replace('-', '_') + '-' + project['version']
    wheel = dist / (stem + '-py3-none-any.whl')
    sdist = dist / (stem + '.tar.gz')
    require(wheel.is_file() and sdist.is_file(), f'Expected wheel and sdist for {stem} in {dist}')
    expected = {p.relative_to(root).as_posix() for p in (root / 'edge_ai').rglob('*.py')}
    require(bool(expected), 'Missing library source')
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        require(len(names) == len(set(names)), 'Duplicate wheel entries')
        safe_members(names)
        package = {n for n in names if n.startswith('edge_ai/') and not n.endswith('/')}
        require(package == expected, f'Unexpected wheel package content: {package ^ expected}')
        for name in expected:
            require(z.read(name) == (root / name).read_bytes(), f'Source mismatch in wheel: {name}')
        info = stem + '.dist-info/'
        require(all(n.startswith('edge_ai/') or n.startswith(info) for n in names), 'Unexpected wheel top-level content')
        metadata = BytesParser().parsebytes(z.read(info + 'METADATA'))
        require(metadata['Name'] == project['name'] and metadata['Version'] == project['version'], 'Incorrect distribution identity')
        require(metadata['Requires-Python'] == '<3.14,>=3.12', 'Unexpected Python requirement')
        require(set(metadata.get_all('Provides-Extra', [])) == set(project['optional-dependencies']), 'Incorrect extras')
        requirements = metadata.get_all('Requires-Dist', [])
        require(set(r for r in requirements if ';' not in r) == set(project['dependencies']), 'Unexpected mandatory dependencies')
        verify_license_metadata(metadata, 'Wheel', expression, license_files)
        for name, content in license_contents.items():
            require(info + 'licenses/' + name in names, f'Missing {name} in wheel')
            require(z.read(info + 'licenses/' + name) == content, f'{name} mismatch in wheel')
        require(z.testzip() is None, 'Corrupted wheel member')
    with tarfile.open(sdist, 'r:gz') as t:
        entries = t.getmembers()
        require(all(m.isdir() or m.isfile() for m in entries), 'Unexpected sdist member type')
        require(all(PurePosixPath(m.name).parts[0] == stem for m in entries), 'Incorrect sdist root')
        names = [m.name[len(stem)+1:] for m in entries if m.isfile()]
        safe_members(names)
        require(len(names) == len(set(names)), 'Duplicate sdist entries')
        require(expected | {'pyproject.toml', 'MANIFEST.in', 'PACKAGE_README.md', 'CHANGELOG.md', 'PKG-INFO'} | set(license_files) <= set(names), 'Missing sdist sources')
        for name in expected | {'pyproject.toml', 'MANIFEST.in', 'PACKAGE_README.md', 'CHANGELOG.md'} | set(license_files):
            require(t.extractfile(stem + '/' + name).read() == (root / name).read_bytes(), f'Source mismatch in sdist: {name}')
        sdist_metadata = BytesParser().parsebytes(t.extractfile(stem + '/PKG-INFO').read())
        require(sdist_metadata['Name'] == project['name'] and sdist_metadata['Version'] == project['version'], 'Incorrect sdist distribution identity')
        verify_license_metadata(sdist_metadata, 'sdist', expression, license_files)
    return {'status': 'passed', 'distribution': project['name'], 'version': project['version'],
            'library_modules': len(expected), 'wheel': wheel.name, 'wheel_sha256': sha256(wheel),
            'sdist': sdist.name, 'sdist_sha256': sha256(sdist), 'extras': sorted(project['optional-dependencies']),
            'core_requirements': project['dependencies'], 'wheel_requires_dist': requirements,
            'license_expression': expression, 'license_files': license_files,
            'license_sha256': sha256(license_path), 'license_verified': True,
            'notice_sha256': sha256(root / 'THIRD_PARTY_NOTICES.md'), 'notices_verified': True,
            'scope': 'Archive contents and metadata; not native runtime installation or inference'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--dist', type=Path, default=Path('dist'))
    parser.add_argument('--output', type=Path, default=Path('dist/package_validation.json'))
    args = parser.parse_args()
    report = verify(args.dist, args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
