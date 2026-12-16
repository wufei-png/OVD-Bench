import csv
from pathlib import Path
from statistics import median, mean
from math import ceil

def load(file, size):
    with Path(__file__).with_name(file).open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == size*10
    assert len(set((r['sample'],int(r['round'])) for r in rows)) == len(rows)
    assert len(set(r['sample'] for r in rows)) == size
    for i in range(10):
        group = [r for r in rows if int(r['round']) == i]
        assert len(group) == size and sum(r['order']=='AB' for r in group) == size//2
    for name in set(r['sample'] for r in rows):
        assert len(set(r['candidates'] for r in rows if r['sample']==name)) == 1
    return rows

def report(group):
    for field in ['candidates','bytes','cpu_us','copy_us','gpu_us','paired_saving_us']:
        values = sorted(float(r[field]) for r in group)
        print(field, *(round(x,3) for x in (min(values),median(values),values[ceil(.95*len(values))-1],max(values),mean(values))))

if __name__ == '__main__':
    rows = load('coco.csv',128)
    for r in rows:
        r['bytes'] = 4+28*int(r['candidates'])
        r['paired_saving_us'] = float(r['cpu_us'])-float(r['gpu_us'])
    print('metric min median p95 max mean')
    report(rows)
    for order in ['AB','BA']:
        print(order)
        report([r for r in rows if r['order']==order])
    print('synthetic count, median CPU and GPU us')
    sweep = load('density.csv',8)
    for count in sorted(set(int(r['candidates']) for r in sweep)):
        print(count, *(round(median(float(r[k]) for r in sweep if int(r['candidates'])==count),3) for k in ('cpu_us','gpu_us')))
