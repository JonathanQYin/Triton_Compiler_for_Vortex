import struct


def wgmma_instructions(elf):
    if elf[:6] != b'\x7fELF\x01\x01' or struct.unpack_from('<H', elf, 18)[0] != 243:
        raise ValueError('expected little-endian ELF32 RISC-V')
    section_offset = struct.unpack_from('<I', elf, 32)[0]
    stride, count = struct.unpack_from('<HH', elf, 46)
    result = []
    for i in range(count):
        section = struct.unpack_from('<10I', elf, section_offset+i*stride)
        _, _, flags, address, offset, size, *_ = section
        if not flags & 4: continue
        for byte_offset in range(0, size-3, 4):
            word = struct.unpack_from('<I', elf, offset+byte_offset)[0]
            if word & 0x7f == 0x0b and (word >> 12) & 7 == 1 and word >> 25 == 2:
                result.append(dict(address=address+byte_offset, word=word,
                    output_format=(word >> 7) & 31, input_format=(word >> 15) & 31,
                    flags=(word >> 20) & 31))
    return result
