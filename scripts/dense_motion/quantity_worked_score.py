"""Apply the worked-format transfer decision before opening any independent layouts."""
import argparse
import json
from pathlib import Path
import numpy as np

from dense_motion.quantity_compose_shapes import prepare_lessons
from dense_motion.quantity_operator_sign import evaluate_lessons
from dense_motion.quantity_curriculum_score import extended
from dense_motion.quantity_range import prepare
from dense_motion.quantity_range_score import score
from dense_motion.quantity_student_films import run as film_trace


def run(root):
    home=root.parent
    small=root/'retention';small.mkdir(exist_ok=True)
    lesson,gate=prepare_lessons(home/'quantity-operation-sign-lessons',718)
    assert gate['qualified']
    kept=evaluate_lessons(home,lesson,718,small,2,root/'results')
    ref=home/'quantity-successor-student/results'
    expanded=extended(root,home/'quantity-range-wider',722,root/'development',reference=ref,min_gain=.15)
    film_trace(home,worked=True)
    f=np.asarray(json.loads((root/'film-trace.json').read_text())['scores'])
    delta=f[:,:,4,:2]-f[:,:,2,:2]
    (root/'film-change.json').write_text(json.dumps(dict(change=delta.tolist(),loss_exceeding_five_points=(delta<-.05).tolist()),indent=2)+'\n')
    if not (expanded and kept):return
    fresh=home/'quantity-worked-confirm'
    prepare(fresh,736)
    score(fresh,736,include_operator=False)
    if (fresh/'perception.json').exists() and json.loads((fresh/'perception.json').read_text())['qualified']:
        extended(root,fresh,736,root/'independent',reference=ref,min_gain=.15)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    run(p.parse_args().root.resolve())
