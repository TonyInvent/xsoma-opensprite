"""Compare recovery after a short horizontal impulse on the pelvis in MuJoCo."""

import argparse
import json
from pathlib import Path

import numpy as np

from .assets import DT
from opensprite_control import Controller


def evaluate(package):
    controller = Controller(package)
    d = controller.data
    rows = []
    for command in ([0, 0, 0], [.3, 0, 0], [.5, 0, 0], [-.2, 0, 0], [0, .18, 0], [.35, 0, -.4]):
        for axis in range(2):
            for sign in (-1, 1):
                controller.reset()
                force = np.zeros(2)
                force[axis] = 40 * sign
                tilt, velocity = [], []
                for t in range(round(5/DT)):
                    d.xfrc_applied[controller.root, :2] = force if 2 <= t*DT < 2.1 else 0
                    measured, fallen = controller.step(command)
                    if t*DT >= 2:
                        tilt.append(np.degrees(np.arccos(np.clip(d.xmat[controller.root, 8], -1, 1))))
                        velocity.append(measured[:2])
                    if fallen:
                        break
                row = dict(command=command, force_N=force.tolist(), fallen=bool(fallen))
                if not fallen:
                    row['peak_tilt_deg'] = max(tilt)
                    row['final_xy_error_m_s'] = np.linalg.norm(np.mean(velocity[-50:], axis=0) - command[:2])
                rows.append(row)
    done = [r for r in rows if not r['fallen']]
    summary = dict(trials=len(rows), completed=len(done))
    if done:
        for key in ('peak_tilt_deg', 'final_xy_error_m_s'):
            summary[key] = np.mean([r[key] for r in done])
    contract = json.loads((package / 'contract.json').read_text())
    return dict(sha256=contract['policy_onnx_sha256'], impulse_Ns=4, summary=summary, trials=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('package', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    report = evaluate(args.package)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['summary']))
