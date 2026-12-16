"""Generate raw tensors from caller-provided ONNX files and a COCO128 zip."""
import io, sys, zipfile
from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image
from simple_tokenizer import SimpleTokenizer

detector, encoder, archive, directory = sys.argv[1:]
out = Path(directory)
out.mkdir(exist_ok=True)
labels = """person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink""".split(',')
assert len(labels) == 72
opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
def session(path):
    return ort.InferenceSession(path, opts, providers=['CPUExecutionProvider'])
text = session(encoder)
tok = SimpleTokenizer()
tokens = np.zeros((72,77), np.int32)
for i, label in enumerate(labels):
    ids = [49406, *tok.encode(label), 49407]
    tokens[i,:len(ids)] = ids
feed = {'input_ids':tokens}
if any(x.name == 'eot_positions' for x in text.get_inputs()):
    feed['eot_positions'] = tokens.argmax(1).astype(np.int64)
features = np.zeros((1,80,512), np.float32)
features[0,:72] = text.run(['text_embeds'], feed)[0]
model = session(detector)
with zipfile.ZipFile(archive) as z:
    names = sorted(n for n in z.namelist() if n.endswith('.jpg'))
    assert len(names) == 128
    for name in names:
        im = Image.open(io.BytesIO(z.read(name))).convert('RGB')
        w,h = [round(1280*x/max(im.size)) for x in im.size]
        canvas = Image.new('RGB', (1280,1280), (114,)*3)
        canvas.paste(im.resize((w,h),Image.Resampling.BILINEAR), ((1280-w)//2,(1280-h)//2))
        x = np.asarray(canvas, np.float32).transpose(2,0,1)[None]/255
        y = model.run(['output0'], {'images':x,'text_features':features})[0]
        assert y.shape == (1,84,33600) and y.dtype == np.float32 and np.isfinite(y).all()
        y.tofile(out / (Path(name).stem+'.bin'))
        print(name, flush=True)
