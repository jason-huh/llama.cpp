import struct
import numpy as np
import pytest

from gguf.gguf_reader import GGUFReader


def _write_gguf(path, n_dims_field, dims, offset=0):
    buf = b'GGUF' + struct.pack('<IQQ', 3, 1, 0)  # version 3, 1 tensor, 0 kv
    name = b'bad_tensor'
    buf += struct.pack('<Q', len(name)) + name
    buf += struct.pack('<I', n_dims_field)
    for d in dims:
        buf += struct.pack('<Q', d)
    buf += struct.pack('<I', 0)  # dtype F32
    buf += struct.pack('<Q', offset)  # tensor offset
    buf += b'\x00' * 64
    path.write_bytes(buf)


def test_n_dims_upper_bound(tmp_path):
    # crafted file claims 1_000_000 dims; must be rejected, not read past EOF
    p = tmp_path / 'evil_ndims.gguf'
    _write_gguf(p, 1_000_000, [1] * 8)
    with pytest.raises(ValueError, match='exceeds GGML_MAX_DIMS'):
        GGUFReader(p)


def test_dims_product_no_uint64_wraparound(tmp_path):
    # dims whose true product overflows uint64; np.prod would wrap to 4 and
    # silently pass an undersized read. The reader must not accept it.
    dims = [4194305, 4194305, 211106198978564]
    assert int(np.prod(np.array(dims, dtype=np.uint64))) == 4  # the wrap bug
    p = tmp_path / 'evil_overflow.gguf'
    _write_gguf(p, len(dims), dims)
    with pytest.raises(ValueError):
        GGUFReader(p)


def test_tensor_offset_no_uint64_wraparound(tmp_path):
    # offset 2**64 - 1 must be rejected, not wrap around
    p = tmp_path / 'evil_offset.gguf'
    _write_gguf(p, 1, [4], offset=2**64 - 1)
    with pytest.raises(ValueError):
        GGUFReader(p)


def _write_layout_gguf(path, tensors, alignment=None, extra_kv=None):
    kvs = []
    if alignment is not None:
        key = b'general.alignment'
        kvs.append(struct.pack('<Q', len(key)) + key + struct.pack('<II', 4, alignment))
    if extra_kv is not None:
        kvs.append(extra_kv)
    buf = b'GGUF' + struct.pack('<IQQ', 3, len(tensors), len(kvs))
    buf += b''.join(kvs)
    for name, dims, offset in tensors:
        name_b = name.encode('ascii')
        buf += struct.pack('<Q', len(name_b)) + name_b
        buf += struct.pack('<I', len(dims))
        for d in dims:
            buf += struct.pack('<Q', d)
        buf += struct.pack('<I', 0)  # F32
        buf += struct.pack('<Q', offset)
    align = 32 if alignment is None else alignment
    buf += b'\x00' * (-len(buf) % align)
    path.write_bytes(buf + b'\x00' * 128)


def test_reader_accepts_packed_tensor_layout(tmp_path):
    p = tmp_path / 'packed.gguf'
    _write_layout_gguf(p, [('a.weight', [4], 0), ('b.weight', [4], 32)])
    reader = GGUFReader(p)
    assert [t.name for t in reader.tensors] == ['a.weight', 'b.weight']
    assert [t.data_offset - reader.data_offset for t in reader.tensors] == [0, 32]


def test_reader_accepts_custom_alignment_layout(tmp_path):
    p = tmp_path / 'align64.gguf'
    _write_layout_gguf(p, [('a.weight', [4], 0), ('b.weight', [4], 64)], alignment=64)
    reader = GGUFReader(p)
    assert reader.alignment == 64
    assert [t.data_offset - reader.data_offset for t in reader.tensors] == [0, 64]


def test_reader_accepts_zero_dim_tensor(tmp_path):
    # C treats a zero-element tensor as size 0, so the next tensor stays at offset 0
    p = tmp_path / 'zero_ok.gguf'
    _write_layout_gguf(p, [('a.weight', [0], 0), ('b.weight', [4], 0)])
    reader = GGUFReader(p)
    assert reader.tensors[0].n_elements == 0
    assert reader.tensors[1].data_offset - reader.data_offset == 0


@pytest.mark.parametrize(('tensors', 'match'), [
    ([('a.weight', [4], 32), ('b.weight', [4], 0)], r"a\.weight has offset 32, expected 0"),
    ([('a.weight', [4], 0), ('b.weight', [4], 0)], r"b\.weight has offset 0, expected 32"),
    ([('a.weight', [0], 0), ('b.weight', [4], 32)], r"b\.weight has offset 32, expected 0"),
], ids=['out-of-order', 'overlap', 'zero-dimension'])
def test_reader_rejects_tensor_layout_mismatch(tmp_path, tensors, match):
    p = tmp_path / 'bad_layout.gguf'
    _write_layout_gguf(p, tensors)
    with pytest.raises(ValueError, match=match):
        GGUFReader(p)


def test_reader_rejects_nul_in_alignment_key(tmp_path):
    p = tmp_path / 'nul_key.gguf'
    key = b'general.alignment\x00x'
    extra = struct.pack('<Q', len(key)) + key + struct.pack('<II', 4, 64)
    _write_layout_gguf(p, [('a.weight', [4], 0), ('b.weight', [4], 32)], extra_kv=extra)
    with pytest.raises(ValueError, match='NUL byte'):
        GGUFReader(p)
