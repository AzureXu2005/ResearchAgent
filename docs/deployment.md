# Git + Nginx 单机部署

适用 Ubuntu 24.04/Debian 类服务器，单个 API 进程；当前任务队列在进程内，不要增加 workers。
Nginx 接收公网 80 端口，转发到仅监听回环地址的 8000。前端构建由 FastAPI 提供。

## 本地开发与发布

本地 `.env`、`.venv`、`data/`、`node_modules/` 不传入 Git。使用开发分支，先运行 pytest、Ruff、
前端 npm run build，再提交、推送并合并到发布分支。服务器使用只读 Git deploy key 拉取。
不要把本地数据库复制覆盖服务器数据库；迁移结构用 Alembic。

```powershell
git switch -c feature/my-change
./.venv/Scripts/python -m pytest -q
./.venv/Scripts/python -m ruff check research_agent tests scripts migrations
npm --prefix frontend run build
git add research_agent frontend tests docs deploy
git diff --cached
git commit -m "Describe the change"
git push -u origin feature/my-change
```

首次迁移现有本地数据时，先停止本地服务，再通过 SSH/SCP 传输数据库和整个 data 文件夹；
数据库中的文档 path 是绝对路径，Windows 到 Linux 需要按文件名映射到服务器 uploads 目录。
未做路径迁移时不能直接把 Windows SQLite 当成 Linux 可用库。

## 首次安装

安装 Python 3.11+、venv、Git、Nginx、Node.js 20.19+，确认 node --version。
创建无管理员权限的 researchagent 用户，授予 /srv/researchagent 的所有权。
使用该用户将已关联仓库克隆到 /srv/researchagent/app；下列命令中的仓库地址由 git remote get-url origin 获取。

```bash
sudo useradd --system --create-home --shell /bin/bash researchagent
sudo mkdir -p /srv/researchagent
sudo chown researchagent:researchagent /srv/researchagent
sudo -u researchagent git clone YOUR_REPOSITORY_URL /srv/researchagent/app
sudo -iu researchagent
cd /srv/researchagent/app
python3 -m venv .venv
.venv/bin/pip install -e .
npm --prefix frontend ci
npm --prefix frontend run build
cp .env.example .env
chmod 600 .env
```

编辑服务器专用 `.env`，凭据通过 SSH 单独配置，不能提交 Git：

```dotenv
DATA_DIR=/srv/researchagent/app/data
DATABASE_URL=sqlite:////srv/researchagent/app/data/research.db
FRONTEND_ORIGIN=http://YOUR_SERVER_IP
SECURE_COOKIES=false
```

另填 DeepSeek、嵌入、Qdrant、OSS 配置。HTTP 的 IP 访问要求 SECURE_COOKIES=false；
公网 HTTP 无法加密登录密码和会话，正式账号使用前配置 TLS（域名证书或支持 IP 的证书），
改用 https origin 并设置 SECURE_COOKIES=true。

新空库执行 `.venv/bin/alembic upgrade head`。已有库先备份并检查 alembic current，
不要用 stamp head 跳过迁移。退出 researchagent shell 后：

```bash
sudo cp /srv/researchagent/app/deploy/research-agent.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now research-agent
sudo cp /srv/researchagent/app/deploy/nginx.conf /etc/nginx/sites-available/research-agent
sudo ln -s /etc/nginx/sites-available/research-agent /etc/nginx/sites-enabled/research-agent
# 如默认站点仍启用，先备份其链接并取消启用，避免两个 default_server。
sudo nginx -t
sudo systemctl reload nginx
curl http://127.0.0.1:8000/api/health
```

云安全组允许 80（TLS 时还需 443），SSH 22 尽量仅允许管理 IP；不要开放 8000。
访问 http://YOUR_SERVER_IP。检查注册登录、上传、研究过程 SSE 是否实时、产物下载和知识库检索。
health 的配置标志并不证明外部服务连通。

## 家目录部署的一键启动

如果项目放在自己的家目录，且当前登录用户拥有项目文件和 sudo 权限，完成依赖安装、
前端构建、`.env` 配置和空库初始化后，可以用一条命令启动后端：

```bash
cd ~/ResearchAgent
bash scripts/start.sh
```

脚本会按当前目录和用户生成 systemd 服务、设置开机启动并检查 `127.0.0.1:8000/api/health`。
服务配置有变化时会重启，否则只确保服务已启动。Nginx 仍按上面的步骤单独配置。

## 后续更新与回退

部署前等待任务完成，记录 `git rev-parse HEAD`，停止 research-agent，备份 data 和 .env。
以 researchagent 用户执行 `git fetch origin`、`git pull --ff-only origin main`（按实际发布分支替换），
重新安装 Python 依赖、npm ci/build、alembic upgrade head，再启动服务。
检查 `journalctl -u research-agent -n 100 --no-pager`、health 和一次小范围真实请求。
代码可切回记录的提交重建；数据库迁移未必可逆，回退应使用匹配版本的备份，不能盲目 downgrade。
更新时不要 rsync --delete 整个项目覆盖 data/.env，也不要把开发依赖目录复制到 Linux。

生产数据独立备份：SQLite 使用一致性备份或停止服务后复制，OSS 设置版本控制/生命周期，
保存 Qdrant 快照；备份必须实际做恢复演练。多实例部署前应迁移到外部任务队列和共享数据库。

配置依据：https://nginx.org/en/docs/http/ngx_http_proxy_module.html

## 自托管 draw.io MCP

本项目使用官方 npm 包，通过 stdio 在后端主机启动，不开放 MCP 公网端口。
安装固定版本并保留 npm 锁文件：

```bash
npm install --prefix data/services/drawio-runtime @drawio/mcp@1.12.0 --ignore-scripts
```

在服务器 `.env` 设置：

```dotenv
DRAWIO_MCP_ENTRY=data/services/drawio-runtime/node_modules/@drawio/mcp/src/index.js
DRAWIO_BASE_URL=https://app.diagrams.net/
```

MCP 返回图形链接，内容放在 URL fragment，本地保留可编辑 .drawio；在查看器中导出 SVG。
默认查看器的代码来自官网。如需查看器也自托管，部署官方 draw.io Web 应用后修改 DRAWIO_BASE_URL。
该配置是浏览器可访问的编辑器地址，不是 MCP 地址；不能填写仅服务器可达的 localhost。
MCP 进程仅继承基本运行环境，不继承 OSS/模型凭据。当前禁用自动打开主机浏览器。
若 Node.js 装在 nvm 等用户目录，可在 `.env` 将 `DRAWIO_MCP_NODE` 设为 `command -v node`
输出的绝对路径，避免 systemd 的 PATH 差异。

从项目根目录运行 `.venv/bin/python -m scripts.check_drawio` 可检查入口、Node.js 和 MCP
是否能实际生成链接。通过后重启 `research-agent` 并重新生成一次图。失败时查看
`sudo journalctl -u research-agent -n 80 --no-pager`。配置了 MCP 但在线预览失败时，网站仍会提供
SVG 和可下载的 `.drawio` 文件。预览的编辑器地址由访问者的浏览器打开，须能从浏览器访问。

## OSS 权限和迁移

对象路径为 researchagent/uploads/用户ID/文件ID.pdf 和 researchagent/skills/用户ID/技能ID.zip。
桶保持私有，通过本应用鉴权后访问，不将访问密钥发到前端。
RAM 最小策略资源为 `acs:oss:*:*:research-agent2/researchagent/*`，操作包括
`oss:GetObject`、`oss:PutObject`、`oss:DeleteObject`、`oss:PutObjectAcl`。
2026-11-15 首次返回 403；用户修正 RAM 权限后，私有上传、缓存回源、下载和测试对象删除均通过。
提供的 literature-mining ZIP 已验证本地原件、API 下载、OSS 对象三者字节完全一致。
配置 OSS 后，上传、解析和下载均不创建持久的本地原件副本。数据库保留元数据与解析文本。
可用 `python -m scripts.sync_originals` 预览旧原件数量，加 `--apply` 同步缺失对象。
`--prune-verified` 只清理与云端逐字节相同的本地副本。备份时请同时涵盖数据库和 OSS 原件。
