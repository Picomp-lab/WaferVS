import inspect
from cerebras.sdk.client import SdkRuntime, SdkCompiler
print("=== SdkRuntime.__init__ ===")
print(inspect.signature(SdkRuntime.__init__))
print("=== SdkRuntime methods ===")
print([m for m in dir(SdkRuntime) if not m.startswith('_')])
print("=== SdkCompiler.__init__ ===")
print(inspect.signature(SdkCompiler.__init__))
print("=== SdkCompiler.compile ===")
print(inspect.signature(SdkCompiler.compile))
try:
    from cerebras.appliance.pb.sdk.sdk_common_pb2 import MemcpyDataType, MemcpyOrder
    print("pb MemcpyDataType/Order OK")
except Exception as e:
    print("pb import err:", e)
