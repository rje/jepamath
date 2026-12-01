"""Describe color-change components without target masks or absolute image coordinates."""
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, median_filter

from dense_motion.quantity_real_insert_source import read
from dense_motion.quantity_temporal_real_units import residual
from dense_motion.quantity_visible_records import components


def shift(image, dy, dx, light=0):
    h,w=image.shape[:2]
    warped=cv2.warpAffine(image,np.float32([[1,0,dx],[0,1,dy]]),(w,h),borderMode=cv2.BORDER_REFLECT_101)
    return np.clip(warped.astype('i2')+light,0,255).astype('u1')


def candidates(before,after,origin):
    delta=residual(after,before)
    now=residual(after,origin)
    incremental=now-residual(before,origin)
    visible=median_filter(now>=24,3,mode='constant')
    field=(delta>=24)&(incremental>=8)
    aligned=np.minimum.reduce([residual(after,shift(before,y,x))
                               for y,x in [(0,0),(-1,0),(1,0),(0,-1),(0,1),(-2,0),(2,0),(0,-2),(0,2)]])
    result=[]
    for point,region in components(field,6):
        if not visible[point]:
            continue
        ys,xs=np.where(region)
        height,width=np.ptp(ys)+1,np.ptp(xs)+1
        size=len(ys)
        med=float(np.median(aligned[region]))
        features=[np.log1p(size),np.log1p(height),np.log1p(width),size/(width*height),
                  distance_transform_edt(region).max()/np.sqrt(size),
                  np.median(delta[region])/64,np.quantile(delta[region],.9)/64,med/64,
                  np.quantile(aligned[region],.9)/64,np.mean(aligned[region]>=24),
                  np.median(incremental[region])/64]
        result.append((point,region,np.array(features,dtype='f4'),med))
    return visible,result
