#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE_ROOT="$(cd "$RUNTIME_ROOT/.." && pwd)"
DOCS_ROOT="$WORKSPACE_ROOT/docs"
PACKAGE_DATE="${1:-$(date +%Y%m%d)}"
PACKAGE_NAME="G1建图导航交接包_${PACKAGE_DATE}"
OUTPUT_DIR="${HANDOFF_OUTPUT_DIR:-$WORKSPACE_ROOT/交接包}"
ARCHIVE="$OUTPUT_DIR/$PACKAGE_NAME.tar.gz"

command -v rsync >/dev/null || {
  echo "Missing command: rsync" >&2
  exit 1
}
[[ -d "$DOCS_ROOT" ]] || {
  echo "Project docs directory not found: $DOCS_ROOT" >&2
  exit 1
}

python3 "$RUNTIME_ROOT/scripts/check_source_sync.py"

mkdir -p "$OUTPUT_DIR"
staging_root="$(mktemp -d)"
trap 'rm -rf -- "$staging_root"' EXIT
package_root="$staging_root/$PACKAGE_NAME"
mkdir -p "$package_root/runtime" "$package_root/docs"

rsync -a \
  --exclude='.git/' \
  --exclude='.pytest_cache/' \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  --exclude='build-humble/' \
  --exclude='install-humble/' \
  --exclude='log-humble/' \
  --exclude='build/' \
  --exclude='install/' \
  --exclude='log/' \
  "$RUNTIME_ROOT/" "$package_root/runtime/"

documents=(
  '文档索引.md'
  '启动与使用说明.md'
  '项目总览与文件索引.md'
  '导航项目结构.md'
  '导航模块说明.md'
  '激光建图与定位模块说明.md'
  '上位机地图与定位.md'
  '感知主机导航接口.md'
  '世界模型导航接口.md'
  '世界模型远程对接.md'
  '导航项目交接.md'
  '建图与导航交接说明.md'
  '精简导航运行时.md'
  '精简运行时启动.md'
  '新主机部署.md'
  '部署与连接验收.md'
  '网络断连安全.md'
  '日志管理.md'
)
for document in "${documents[@]}"; do
  [[ -f "$DOCS_ROOT/$document" ]] || {
    echo "Required handoff document is missing: $document" >&2
    exit 1
  }
  cp -a "$DOCS_ROOT/$document" "$package_root/docs/$document"
done

source_commit="unknown"
if git -C "$WORKSPACE_ROOT/GR00T-WholeBodyControl" rev-parse --verify HEAD \
    >/dev/null 2>&1; then
  source_commit="$(git -C "$WORKSPACE_ROOT/GR00T-WholeBodyControl" rev-parse HEAD)"
fi
cat >"$package_root/交付版本.txt" <<EOF
交付名称: $PACKAGE_NAME
打包时间: $(date --iso-8601=seconds)
开发源: $WORKSPACE_ROOT/GR00T-WholeBodyControl
开发源 Git HEAD: $source_commit
运行时源: $RUNTIME_ROOT
ROS 2: Humble
默认 ROS_DOMAIN_ID: 50
默认 NX: dev@192.168.0.240
注意: 交付包不含 NX SONIC 模型/二进制、Docker 镜像、日志或已建地图。
EOF

(
  cd "$package_root"
  find runtime docs -type f -print0 \
    | sort -z \
    | xargs -0 sha256sum >"交付清单.sha256"
)

rm -f -- "$ARCHIVE" "$ARCHIVE.sha256"
tar -C "$staging_root" -czf "$ARCHIVE" "$PACKAGE_NAME"
(
  cd "$OUTPUT_DIR"
  sha256sum "$(basename "$ARCHIVE")" >"$(basename "$ARCHIVE").sha256"
)

echo "HANDOFF_PACKAGE_COMPLETE"
echo "Archive: $ARCHIVE"
echo "Checksum: $ARCHIVE.sha256"
