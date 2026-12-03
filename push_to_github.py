# -*- coding: utf-8 -*-
"""把本地文件通过已连接的 GitHub 连接器推送到仓库（可复用）。

用法：
  python push_to_github.py --repo 仓库名 --message "提交说明" --files 文件1 文件2 ...
默认 owner 从 GitHub 连接自动获取，branch 默认 main。
"""
import os, json, argparse, urllib.request

BASE = os.path.dirname(os.path.abspath(__file__))

def call_mcp(name, arguments):
    cfg = json.loads(os.environ['CODEBUDDY_MCP_CONFIG'])['mcpServers']['github']
    payload = {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call',
               'params': {'name': name, 'arguments': arguments}}
    req = urllib.request.Request(
        cfg['url'], data=json.dumps(payload).encode('utf-8'),
        headers={**cfg['headers'], 'Content-Type': 'application/json',
                 'Accept': 'application/json, text/event-stream'})
    with urllib.request.urlopen(req, timeout=120) as r:
        text = r.read().decode('utf-8')
    for line in text.splitlines():
        if line.startswith('data: '):
            obj = json.loads(line[6:])
            if 'error' in obj:
                raise RuntimeError(obj['error'])
            return obj.get('result', {})
    raise RuntimeError('未收到有效 MCP 响应: ' + text[:300])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--owner', default=None)
    ap.add_argument('--repo', required=True)
    ap.add_argument('--branch', default='main')
    ap.add_argument('--message', default='Update analysis outputs')
    ap.add_argument('--prefix', default='', help='仓库内的路径前缀，如 did-analysis/')
    ap.add_argument('--files', nargs='+', required=True)
    a = ap.parse_args()
    owner = a.owner or 'jyx2026aa'
    files = []
    for rel in a.files:
        path = rel if os.path.isabs(rel) else os.path.join(BASE, rel)
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()
        repo_path = a.prefix + rel.replace('\\', '/')
        files.append({'path': repo_path, 'content': content})
    result = call_mcp('push_files', {'owner': owner, 'repo': a.repo, 'branch': a.branch,
                                     'files': files, 'message': a.message})
    print(json.dumps(result, ensure_ascii=False)[:1500])

if __name__ == '__main__':
    main()
