"""Indices refer to contiguous COCO detector labels, not annotation category IDs."""

import os

COCO = tuple(
    """person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush""".split(
        ","
    )
)


def select(spec):
    if spec.isdecimal():
        if not 1 <= int(spec) <= len(COCO):
            raise ValueError("PROMPTS must be in 1..80")
        return tuple(range(int(spec)))
    ids = tuple(COCO.index(s.strip()) for s in spec.split(","))
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate COCO name")
    return ids


IDS = select(os.getenv("PROMPTS", "80"))
K = len(IDS)
LABELS = [COCO[i] for i in IDS]
