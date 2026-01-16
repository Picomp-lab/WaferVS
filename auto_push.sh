#!/bin/bash

# 自动推送到 GitHub 的脚本

# 检查是否在 Git 仓库中
if [ ! -d .git ]; then
  echo "当前目录不是一个 Git 仓库。"
  exit 1
fi

# 添加所有更改（排除 data/data_full）
echo "添加所有更改的文件（排除 data_full）..."
git restore --staged data_full 2>/dev/null || true
git add -A . -- ':!data_full' ':!data_full/**'

# 如果没有可提交的更改，直接退出
if git diff --cached --quiet; then
  echo "没有可提交的更改。"
  exit 0
fi

# 提交更改
current_date=$(date +"%Y-%m-%d %H:%M:%S")
echo "提交更改，提交信息为: $current_date"
git commit -m "$current_date"

# 推送到远程仓库
echo "推送更改到远程仓库..."
git push

# 完成
echo "推送完成！"
