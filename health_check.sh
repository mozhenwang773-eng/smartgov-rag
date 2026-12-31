#!/usr/bin/env bash
# ==============================================================================
# SmartGov-RAG 生产级健康巡检脚本 (health_check.sh)
# 功能：一键巡检 Docker 容器状态、Nginx 服务、HTTP/80 入口、Streamlit 健康端点、
#       宿主机内存/磁盘水位、容器近期报错日志，并写入带时间戳的巡检日志。
# 运行方式（在 WSL2 Ubuntu 项目目录下）：
#   sed -i 's/\r$//' health_check.sh
#   chmod +x health_check.sh
#   sudo bash health_check.sh
# 返回码：0 = 全部正常，1 = 存在异常项（便于接入 crontab / Zabbix 等告警系统）
# ==============================================================================

set -u

# ---------- 可按需调整的配置项 ----------
CONTAINER_NAME="rag-app"
NGINX_URL="http://127.0.0.1"
STREAMLIT_HEALTH_URL="http://127.0.0.1:8501/_stcore/health"
MEM_WARN_THRESHOLD=85       # 内存使用率告警阈值 (%)
DISK_WARN_THRESHOLD=85      # 磁盘使用率告警阈值 (%)
LOG_DIR="./logs"
LOG_FILE="${LOG_DIR}/health_check.log"

# ---------- 初始化变量与输出样式 ----------
mkdir -p "$LOG_DIR"
TIMESTAMP=$(date "+%Y-%m-%d %H:%M:%S")
FAIL_COUNT=0
WARN_COUNT=0

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

log_line() {
    local level="$1"
    local message="$2"
    local color="$NC"
    case "$level" in
        PASS) color="$GREEN" ;;
        WARN) color="$YELLOW" ;;
        FAIL) color="$RED" ;;
    esac
    echo -e "${color}[${level}]${NC} ${message}"
    echo "[${TIMESTAMP}] [${level}] ${message}" >> "$LOG_FILE"
}

echo "============================================================"
echo " SmartGov-RAG 健康巡检开始 | 时间: ${TIMESTAMP}"
echo "============================================================"

# ---------- 1. 检查 Docker 容器存活状态 ----------
CONTAINER_STATE=$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || echo "not_found")
if [ "$CONTAINER_STATE" = "true" ]; then
    log_line "PASS" "Docker 容器 [${CONTAINER_NAME}] 运行正常 (State: running)"
else
    log_line "FAIL" "Docker 容器 [${CONTAINER_NAME}] 未运行 (当前状态: ${CONTAINER_STATE})，请检查: sudo docker ps -a"
    FAIL_COUNT=$((FAIL_COUNT + 1))
fi

# ---------- 2. 检查 Nginx 反向代理服务状态 ----------
if pgrep -x nginx >/dev/null 2>&1; then
    log_line "PASS" "Nginx 反向代理进程存活正常"
else
    log_line "FAIL" "Nginx 服务未运行，请执行: sudo service nginx status"
    FAIL_COUNT=$((FAIL_COUNT + 1))
fi

# ---------- 3. 应用层 HTTP 探活 (80 端口穿透 Nginx -> 8501 端口) ----------
NGINX_HTTP_CODE=$(curl -s -o /dev/null -w "%{http_code}" --max-time 5 "$NGINX_URL" || echo "000")
if [ "$NGINX_HTTP_CODE" = "200" ]; then
    log_line "PASS" "Nginx 80 端口入口探活成功 (${NGINX_URL} -> HTTP ${NGINX_HTTP_CODE})"
else
    log_line "FAIL" "Nginx 80 端口入口异常 (${NGINX_URL} -> HTTP ${NGINX_HTTP_CODE})"
    FAIL_COUNT=$((FAIL_COUNT + 1))
fi

STREAMLIT_BODY=$(curl -s --max-time 5 "$STREAMLIT_HEALTH_URL" || echo "")
if [ "$STREAMLIT_BODY" = "ok" ]; then
    log_line "PASS" "Streamlit 内置健康检查端点正常 (${STREAMLIT_HEALTH_URL} -> ok)"
else
    log_line "FAIL" "Streamlit 健康检查异常 (${STREAMLIT_HEALTH_URL} -> '${STREAMLIT_BODY:-无响应}')"
    FAIL_COUNT=$((FAIL_COUNT + 1))
fi

# ---------- 4. 宿主机内存与磁盘水位巡检 ----------
MEM_USAGE=$(free | awk '/^Mem:/ {printf "%d", ($3/$2)*100}')
if [ "$MEM_USAGE" -lt "$MEM_WARN_THRESHOLD" ]; then
    log_line "PASS" "宿主机内存使用率正常: ${MEM_USAGE}% (阈值 < ${MEM_WARN_THRESHOLD}%)"
else
    log_line "WARN" "宿主机内存使用率偏高: ${MEM_USAGE}% (阈值 >= ${MEM_WARN_THRESHOLD}%)"
    WARN_COUNT=$((WARN_COUNT + 1))
fi

DISK_USAGE=$(df -P / | awk 'NR==2 {gsub("%",""); print $5}')
if [ "$DISK_USAGE" -lt "$DISK_WARN_THRESHOLD" ]; then
    log_line "PASS" "根目录磁盘使用率正常: ${DISK_USAGE}% (阈值 < ${DISK_WARN_THRESHOLD}%)"
else
    log_line "WARN" "根目录磁盘使用率偏高: ${DISK_USAGE}% (阈值 >= ${DISK_WARN_THRESHOLD}%)"
    WARN_COUNT=$((WARN_COUNT + 1))
fi

# ---------- 5. 扫描容器最近 50 行日志中的错误关键字 ----------
if [ "$CONTAINER_STATE" = "true" ]; then
    ERR_LINES=$(docker logs --tail 50 "$CONTAINER_NAME" 2>&1 | grep -Ei "Traceback|ERROR|Exception" | wc -l)
    if [ "$ERR_LINES" -eq 0 ]; then
        log_line "PASS" "容器最近 50 行日志未发现 ERROR / Traceback 异常"
    else
        log_line "WARN" "容器最近 50 行日志检测到 ${ERR_LINES} 行异常关键字，建议执行: sudo docker logs --tail 50 ${CONTAINER_NAME}"
        WARN_COUNT=$((WARN_COUNT + 1))
    fi
fi

# ---------- 汇总输出与退出码 ----------
echo "============================================================"
echo " 巡检完成 | 失败(FAIL): ${FAIL_COUNT} | 告警(WARN): ${WARN_COUNT}"
echo " 巡检日志已追加至: ${LOG_FILE}"
echo "============================================================"

if [ "$FAIL_COUNT" -gt 0 ]; then
    exit 1
else
    exit 0
fi