"""Verify fixed split integrity and every dataset projection without model calls."""
import argparse
import hashlib
import json
from pathlib import Path
from src.generation.ghent import input_record, reference_record, normalize_record


def audit(root):
    root = Path(root)
    splits = json.loads((root/'splits.json').read_text(encoding='utf-8-sig'))
    result = {'files_checked': 0, 'errors': [], 'normalizations': [], 'counts': {}}
    seen = set()
    for part, count in {'train':90, 'validation':23, 'test':46}.items():
        ids = splits['splits'][part]
        if len(ids) != count or len(set(ids)) != count or seen.intersection(ids):
            result['errors'].append(f'Invalid split {part}')
        seen.update(ids)
        result['counts'][part] = len(ids)
        for kind, adapter in [('inputs',input_record),('inputs_masked',input_record),('references',reference_record)]:
            paths = list((root/part/kind).glob('*.json'))
            actual = []
            for path in paths:
                relative = path.relative_to(root).as_posix()
                try:
                    raw = json.loads(path.read_text(encoding='utf-8-sig'))
                    actual.append(raw['project_id'])
                    if kind != 'references' and raw['split'] != part:
                        raise ValueError('Envelope split does not match directory')
                    adapter(raw)
                    _, changes = normalize_record(raw)
                    if changes:
                        result['normalizations'].append({'file':relative,'changes':changes})
                    result['files_checked'] += 1
                except (ValueError,KeyError,TypeError) as error:
                    result['errors'].append({'file':relative,'error':str(error)})
            if sorted(actual) != sorted(ids):
                result['errors'].append(f'Project membership mismatch: {part}/{kind}')
    for item in splits['files']:
        path = (root/item['path']).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            result['errors'].append('Invalid manifest path')
        elif hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            result['errors'].append(f"Source hash changed: {item['path']}")
    result['status'] = 'passed' if not result['errors'] else 'failed'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',required=True,type=Path)
    parser.add_argument('--report',required=True,type=Path)
    args = parser.parse_args()
    result = audit(args.data_root)
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(result['status'], result['files_checked'], 'files;', len(result['normalizations']), 'normalized records')
    raise SystemExit(0 if result['status']=='passed' else 1)


if __name__ == '__main__':
    main()
