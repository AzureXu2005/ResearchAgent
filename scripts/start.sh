#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
app_dir="$(pwd -P)"
unit=research-agent.service
unit_path="/etc/systemd/system/$unit"

fail() {
  printf '%s\n' "$*" >&2
  exit 1
}

[[ $(id -u) != 0 ]] || fail "请用部署项目的普通用户运行 bash scripts/start.sh。"
[[ -r .env ]] || fail "缺少可读的 .env，请先完成服务器配置。"
[[ -x .venv/bin/python ]] || fail "找不到 Linux 虚拟环境中的 Python，请先安装后端依赖。"
[[ -f frontend/dist/index.html ]] || fail "前端尚未构建，请先运行 npm --prefix frontend ci 和 npm --prefix frontend run build。"
command -v curl >/dev/null || fail "请先安装 curl，用于检测服务是否就绪。"

app_user="$(id -un)"
app_group="$(id -gn)"
node_path="$(command -v node || true)"
unit_dir="${app_dir//%/%%}"
unit_python="${unit_dir//\\/\\\\}/.venv/bin/python"
unit_python="${unit_python//\"/\\\"}"
template_python=/srv/researchagent/app/.venv/bin/python
tmp_unit="$(mktemp)"
trap 'rm -f -- "$tmp_unit"' EXIT

# 保留模板的服务选项，只替换部署目录和运行用户。
while IFS= read -r line || [[ -n "$line" ]]; do
  case "$line" in
    User=*) printf 'User=%s\n' "$app_user" ;;
    Group=*) printf 'Group=%s\n' "$app_group" ;;
    WorkingDirectory=*) printf 'WorkingDirectory=%s\n' "$unit_dir" ;;
    "ExecStart=$template_python "*)
      printf 'ExecStart=:"%s" %s\n' "$unit_python" "${line#ExecStart="$template_python" }"
      ;;
    '[Service]')
      printf '%s\n' "$line"
      # systemd 不读取交互式 shell 的 PATH。将当前 Node.js 路径一并写入，兼容 nvm。
      if [[ "$node_path" == /* ]]; then
        node_dir="${node_path%/*}"
        printf 'Environment="PATH=%s:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"\n' "${node_dir//%/%%}"
      fi
      ;;
    *) printf '%s\n' "$line" ;;
  esac
done < deploy/research-agent.service > "$tmp_unit"

sudo -v
action=start
if ! sudo cmp -s -- "$tmp_unit" "$unit_path"; then
  sudo install -m 0644 -- "$tmp_unit" "$unit_path"
  action=restart
fi
sudo systemctl daemon-reload
sudo systemctl enable "$unit"
sudo systemctl "$action" "$unit"

for ((attempt = 0; attempt < 30; attempt++)); do
  if curl --noproxy '*' --fail --silent --max-time 2 http://127.0.0.1:8000/api/health >/dev/null; then
    printf 'ResearchAgent 已就绪：http://127.0.0.1:8000\n'
    exit 0
  fi
  sleep 1
done

sudo journalctl -u "$unit" -n 40 --no-pager || true
fail "ResearchAgent 未通过健康检查，请查看上面的服务日志。"
