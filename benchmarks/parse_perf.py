import json


def parse_measurement(text):
    measurements = [json.loads(line[len('MEASUREMENT '):])
                    for line in text.splitlines() if line.startswith('MEASUREMENT ')]
    if len(measurements) != 1:
        raise ValueError(f'expected one measurement record, got {len(measurements)}')
    result = measurements[0]
    if result['device_cycles'] <= 0 or result['retired_instructions'] <= 0:
        raise ValueError('nonpositive device counters')
    return result
