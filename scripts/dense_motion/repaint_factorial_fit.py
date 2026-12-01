"""Fit matched coupled and independent curricula from staged video measurements."""
import argparse
from pathlib import Path
import numpy as np
from dense_motion.constant_area_fit import train

ARMS=('coupled','independent')
LOCK='repaint-factorial-teaching-lock.json'


def matched_draw(rng,table,count,size):
    # Candidate lists may differ between movies. Use one uniform quantile per
    # example so both arms consume the same random stream for the next layout.
    layout=rng.integers(len(count),size=size)
    position=(rng.random(size)*count[layout]).astype(int)
    return table[layout,position]


def fit(root,out):
    for a,name in enumerate(ARMS):
        train(root,out,lock=LOCK,arms=[(name,'x','y')],steps=8000,training_file='{seed}-'+name+'.npz',step_offset=16000*a,sampler=matched_draw)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();fit(a.root,a.out)
