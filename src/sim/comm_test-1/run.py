#!/usr/bin/env cs_python

import argparse
import json
import numpy as np

from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType  # pylint: disable=no-name-in-module
from cerebras.sdk.runtime.sdkruntimepybind import MemcpyOrder  # pylint: disable=no-name-in-module

parser = argparse.ArgumentParser()
parser.add_argument('--name', required=True, help='compile output dir')
parser.add_argument("--cmaddr", help="IP:port for CS system")
args = parser.parse_args()

dirname = args.name

with open(f"{dirname}/out.json", encoding="utf-8") as json_file:
    compile_data = json.load(json_file)
params = compile_data["params"]
num_elems = int(params["num_elems"])
width = int(params["width"])
print(f"width = {width}")
print(f"num_elems = {num_elems}")

memcpy_dtype = MemcpyDataType.MEMCPY_32BIT
runner = SdkRuntime(dirname, cmaddr=args.cmaddr)

sym_buf = runner.get_id("buf")

runner.load()
runner.run()

x = np.arange(1, num_elems + 1, dtype=np.uint32)

print("step 1: launch main_fn")
runner.launch('main_fn', nonblock=False)

print("step 2: D2H copy buf back from root PE (0,0)")
out_buf = np.arange(num_elems, dtype=np.uint32)
runner.memcpy_d2h(
    out_buf,
    sym_buf,
    0,
    0,
    1,
    1,
    num_elems,
    streaming=False,
    data_type=memcpy_dtype,
    order=MemcpyOrder.ROW_MAJOR,
    nonblock=False,
)

runner.stop()

# expected = x * width
# np.testing.assert_equal(expected, out_buf)
# print("SUCCESS! root reduced sum matches width * [1..num_elems]")
