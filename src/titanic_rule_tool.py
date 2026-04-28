import argparse
from pathlib import Path

import pandas as pd


def parse_flip(value: str) -> tuple[int, int]:
    pid_text, label_text = value.split(':', 1)
    pid = int(pid_text)
    label = int(label_text)
    if label not in (0, 1):
        raise ValueError(f'invalid label: {label}')
    return pid, label


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--audit-output')
    parser.add_argument('--flip', action='append', required=True)
    parser.add_argument('--reason', default='manual_rule_flip')
    parser.add_argument('--features')
    args = parser.parse_args()

    base = pd.read_csv(args.base)
    if list(base.columns) != ['PassengerId', 'Survived']:
        raise ValueError('base submission must have columns PassengerId,Survived')

    flips = dict(parse_flip(item) for item in args.flip)
    submission = base.copy()
    submission['old_pred'] = submission['Survived']
    submission['new_pred'] = submission['PassengerId'].map(flips).fillna(submission['Survived']).astype(int)
    submission['changed'] = (submission['old_pred'] != submission['new_pred']).astype(int)
    submission['Survived'] = submission['new_pred']

    changed_rows = submission[submission['changed'] == 1][['PassengerId', 'old_pred', 'new_pred']].copy()
    changed_rows['rule_applied'] = args.reason

    if len(changed_rows) != len(flips):
        found = set(changed_rows['PassengerId'])
        missing = sorted(set(flips) - found)
        raise ValueError(f'PassengerId not found in base submission: {missing}')

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    submission[['PassengerId', 'Survived']].to_csv(args.output, index=False)

    if args.audit_output:
        if args.features:
            features = pd.read_csv(args.features)
            changed_rows = features.merge(changed_rows, on='PassengerId', how='inner')
        Path(args.audit_output).parent.mkdir(parents=True, exist_ok=True)
        changed_rows.to_csv(args.audit_output, index=False)

    print(f'base={args.base}')
    print(f'output={args.output}')
    print(f'changed={len(changed_rows)}')
    print(changed_rows.to_string(index=False))


if __name__ == '__main__':
    main()
