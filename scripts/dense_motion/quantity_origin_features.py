"""Whole-scene evidence of a vacated source with an appearance like the destination."""
import numpy as np
from scipy.ndimage import distance_transform_edt, uniform_filter


def describe(before, after, destination):
    y,x=destination
    rgb=after.astype('f4')
    old=before.astype('f4')
    color=np.median(rgb[max(y-1,0):y+2,max(x-1,0):x+2].reshape(-1,3),axis=0)
    old_distance=np.abs(old-color).max(-1)
    new_distance=np.abs(rgb-color).max(-1)
    delta=np.abs(rgb-old).max(-1)
    values=[]
    for tolerance in (16,36,64):
        # Look for changed source pixels that used to resemble the destination.
        source=(old_distance<=tolerance)&(new_distance>tolerance)&(delta>=16)
        away=distance_transform_edt(new_distance>tolerance)
        for gap in (2,5,10):
            lost=source&(away>=gap)
            for width in (5,11):
                values.append(float(uniform_filter(lost.astype('f4'),size=width,mode='constant').max()))
    return np.asarray(values,dtype='f4')
