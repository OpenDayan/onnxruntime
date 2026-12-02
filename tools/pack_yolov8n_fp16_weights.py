"""Pack ONNX weights for the Dayan YOLOv8n FP16 device kernel."""
import argparse
import hashlib
import re
from pathlib import Path

import numpy as np
from onnx import load_model, numpy_helper

# ONNX node names in the device graph order (one name per v8ops row).
NAMES = """
image
model.0
model.1
model.2.cv1
model.2.m.0.cv1
model.2.m.0.cv2
model.2.m.0.shortcut
model.2.cv2
model.3
model.4.cv1
model.4.m.0.cv1
model.4.m.0.cv2
model.4.m.0.shortcut
model.4.m.1.cv1
model.4.m.1.cv2
model.4.m.1.shortcut
model.4.cv2
model.5
model.6.cv1
model.6.m.0.cv1
model.6.m.0.cv2
model.6.m.0.shortcut
model.6.m.1.cv1
model.6.m.1.cv2
model.6.m.1.shortcut
model.6.cv2
model.7
model.8.cv1
model.8.m.0.cv1
model.8.m.0.cv2
model.8.m.0.shortcut
model.8.cv2
model.9.cv1
model.9.pool1
model.9.pool2
model.9.pool3
model.9.cv2
model.12.cv1
model.12.m.0.cv1
model.12.m.0.cv2
model.12.cv2
model.15.cv1
model.15.m.0.cv1
model.15.m.0.cv2
model.15.cv2
model.16
model.18.cv1
model.18.m.0.cv1
model.18.m.0.cv2
model.18.cv2
model.19
model.21.cv1
model.21.m.0.cv1
model.21.m.0.cv2
model.21.cv2
model.22.cv2.0.0
model.22.cv2.0.1
model.22.cv2.0.2
model.22.cv3.0.0
model.22.cv3.0.1
model.22.cv3.0.2
head0.decode
model.22.cv2.1.0
model.22.cv2.1.1
model.22.cv2.1.2
model.22.cv3.1.0
model.22.cv3.1.1
model.22.cv3.1.2
head1.decode
model.22.cv2.2.0
model.22.cv2.2.1
model.22.cv2.2.2
model.22.cv3.2.0
model.22.cv3.2.1
model.22.cv3.2.2
head2.decode
""".split()
MODEL_HASH = '14f117a97ae8ba7465ca55dc9d2838ec51afdb5943e491ac70b56263324f1c34'
EXPECTED = {
    'bt.bin': 'a5c176ef9a13acf3fe0b8b2f86f8edb4c971dd5462f58c4cba849a3951b0bced',
    'bias.bin': 'da0c821261df57d726e18e8bdcdba9d5bf710f7f0b8aba44ff27b74454beeb61',
    'dfl.bin': '61abf6b17cb139a554b2a181fbf40c63fa643b586784f829bd2a2033ecbce890',
}


def graph_table(source, name):
    text = re.search(rf'\b{name}\[\]=\{{(.*?)\}};', source, re.S)[1]
    return [tuple(map(int, line.split(','))) for line in re.findall(r'\{([^}]+)\}', text)]


def pack(model, graph_header):
    if hashlib.sha256(model.read_bytes()).hexdigest() != MODEL_HASH:
        raise ValueError('only the verified manual YOLOv8n export is supported by this fixed executor')
    weights = {v.name: numpy_helper.to_array(v) for v in load_model(model).graph.initializer}
    graph = graph_header.read_text(encoding='utf-8')
    ops, taps = graph_table(graph, 'v8ops'), graph_table(graph, 'v8taps')
    assert len(ops) == len(NAMES) == 76

    bt, bias = bytearray(7979008), bytearray(26368)
    for name, op in zip(NAMES, ops):
        if op[0] != 1:
            continue
        cname = next((p for p in (f'model.{name}.conv', f'model.{name}') if p+'.weight' in weights), None)
        if cname is None:
            raise ValueError(f'missing initializer for {name}')
        src = weights[cname+'.weight'].astype('<f2')
        bc = weights[cname+'.bias'].astype('<f4')
        co, ci, kh, kw = src.shape
        assert co == op[2]
        nb = (co + 63) // 64
        depth = {}
        views = []
        first, nt, blocks, wt_offset, b_offset = op[8:13]
        for _, _, channels, _, dy, dx, _ in taps[first:first+nt]:
            coord = (dy,dx)
            start = depth.get(coord,0)
            selected = src[:,start:start+channels,dy+kh//2,dx+kw//2]
            assert selected.shape == (co,channels)
            depth[coord] = start+channels
            padded = np.pad(selected, ((0,-co%64),(0,-channels%64)))
            views.append(padded.reshape(nb,64,-1,64).transpose(0,2,1,3))
        assert len(depth) == kh * kw and all(d == ci for d in depth.values())
        packed = np.concatenate(views,axis=1)
        assert packed.shape == (nb, blocks, 64, 64)
        bt[wt_offset:wt_offset + packed.nbytes] = packed.tobytes()
        padded_bias = np.pad(bc,(0,-co%64))
        bias[b_offset:b_offset + padded_bias.nbytes] = padded_bias.tobytes()

    constants = np.zeros((3, 5, 64), dtype='<f4')
    for h, stride in enumerate((8,16,32)):
        constants[h,0] = np.tile(np.arange(16),4)
        constants[h,1,:4] = np.array([-0.5,-0.5,1,1])*stride
        constants[h,2,:4] = np.array([0.5,0.5,1,1])*stride
        constants[h,3,0] = constants[h,4,1] = stride

    grid = np.zeros((83,16), dtype='<f4')
    grid[:80,0] = np.arange(80,dtype=np.float32)+0.5
    return {'bt.bin': bt, 'bias.bin': bias, 'dfl.bin': constants.tobytes() + grid.tobytes()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--graph-header', required=True, type=Path,
                        help='Dayan-base yolov8n_graph.h matching the device kernel')
    args = parser.parse_args()

    blobs = pack(args.model, args.graph_header)
    for name, data in blobs.items():
        want = hashlib.sha256(data).hexdigest()
        if want != EXPECTED[name]:
            raise ValueError(f'packed {name} does not match verified layout: {want}')

    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in blobs.items():
        (args.out / name).write_bytes(data)
        print(f'{name}: {len(data)} bytes')


if __name__ == '__main__':
    main()
