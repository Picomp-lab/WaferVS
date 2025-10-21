#!/bin/bash

#Modified the path to yours
py_path="/cra-1118/changqing/MAESTRO-CS/python_deps"
package_name=$1

# 设置环境变量
export SINGULARITYENV_PYTHONPATH="$py_path"

# 安装包
cs_python -c "
import subprocess, sys
package='$package_name'
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--target=$py_path', package])
"

echo -e "✅ Installed \$package_name into $py_path"
echo -e "Please run:\nexport SINGULARITYENV_PYTHONPATH=\"$py_path\"\nbefore using cs_python"
