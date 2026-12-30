"""Reference functions of the LATC lane and of the CSPRNG Core."""

M = (1 << 64) - 1
AES_LAT = 11  # cycles of csprng_aes128_pipe
SM_ID_W, ENGINE_W, STREAM_CTR_W = 10, 2, 115  # {1, sm, sub-partition, counter}
SITE_W, SEQ_W, ELEM_W = 16, 64, 47  # {0, site, sequence, element}


def latc(c, f, w):
    """accumulator c plus the signed 32-bit sum f shifted by w bytes, modulo 2^64"""
    f -= (f >> 31) << 32
    return (c + (f << (8 * w))) & M


def ctr_streamed(sm_id, engine, ctr):
    assert sm_id >> SM_ID_W == 0 and engine >> ENGINE_W == 0 and ctr >> STREAM_CTR_W == 0
    return 1 << 127 | sm_id << (ENGINE_W + STREAM_CTR_W) | engine << STREAM_CTR_W | ctr


def ctr_indexed(site, seq, elem):
    assert site >> SITE_W == 0 and seq >> SEQ_W == 0 and elem >> ELEM_W == 0
    return site << (SEQ_W + ELEM_W) | seq << ELEM_W | elem


def stream_block_index(pop, rekeys):
    """first block of a draw of 32 blocks; every earlier rekey discarded a full FIFO of 32 blocks"""
    return 32 * (pop + rekeys)
