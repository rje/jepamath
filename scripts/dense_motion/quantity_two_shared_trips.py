"""Build two successive transfers without revealing the intermediate stock."""
from itertools import product
import numpy as np
from dense_motion.quantity_shared_load_scene import make_clips, measured_count, sample_slots, sprites, stock, validate


def transfer(items, cargo, inward):
    items=dict(items)
    for piece in cargo:
        if inward:
            slot=next(slot for slot in range(6) if slot not in items)
            items[slot]=piece
        else:
            slot=next(slot for slot,identity in items.items() if identity==piece)
            del items[slot]
    return items


def make_two(layout, movies, background):
    originals,keys=zip(*make_clips(layout,movies,background))
    validate(originals,keys)
    clips={(k['start'],k['arriving'],k['load']):v for k,v in zip(keys,originals) if not k['target_right']}
    pieces=sprites(movies[0,2],background)+sprites(movies[1,2],background)
    slots=sample_slots(layout)
    for starting,right,inward,n1,n2 in product((3,4),(False,True),(False,True),(1,2),(1,2)):
        first=clips[starting,inward,n1];second=clips[starting,not inward,n2]
        ref=first[0]
        assert np.array_equal(first[:3],second[:3]) and np.array_equal(first[8],second[8])
        pieces_at_start=dict(enumerate([0,1,2,0][:starting]))
        assert np.array_equal(stock(ref,pieces,slots,pieces_at_start.items()),first[1])
        cargo=lambda n: [0] if n==1 else [1,2]
        middle=transfer(pieces_at_start,cargo(n1),inward)
        end=transfer(middle,cargo(n2),not inward)
        mid_view=stock(ref,pieces,slots,middle.items())
        end_view=stock(ref,pieces,slots,end.items())
        assert measured_count(mid_view,ref)==len(middle) and measured_count(end_view,ref)==len(end)
        assert len(middle)==starting+(n1 if inward else -n1)
        assert len(end)==len(middle)+(-n2 if inward else n2)
        # Frames 8 and 14 are closed. There is no intermediate open frame.
        prefix=np.concatenate([first[:9],second[3:9]])
        assert prefix.shape==(15,128,320,3) and np.array_equal(prefix[2],prefix[8]) and np.array_equal(prefix[2],prefix[14])
        if right:prefix=prefix[:,:,::-1].copy();end_view=end_view[:,::-1].copy()
        yield prefix,end_view,dict(start=starting,target_right=right,inward_first=inward,first_load=n1,second_load=n2,middle=len(middle),final=len(end))
