import pkgutil
import cerebras
mods=[m.name for m in pkgutil.iter_modules(cerebras.__path__) if "runtime" in m.name]
print(mods)