import json, subprocess, os
proc = subprocess.Popen([".venv/bin/python","-m","ttym.mcp_server"],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    text=True, bufsize=1, env=dict(os.environ))
def send(m): proc.stdin.write(json.dumps(m)+"\n"); proc.stdin.flush()
def read():
    l = proc.stdout.readline(); return json.loads(l) if l.strip() else None
send({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"probe","version":"0"}}})
read(); send({"jsonrpc":"2.0","method":"notifications/initialized"})

QUERIES = [
 ("kb version, E. coli (lightest auth check)", "get_kb_version", {"orgid":"ECOLI"}),
 ("does M. buryatense exist as an orgid?",     "get_kb_version", {"orgid":"GCF_000091665"}),
 ("resolve enzyme name -> frame id",           "search_biocyc",  {"query":"formate dehydrogenase","orgid":"ECOLI"}),
]
for i,(label,tool,args) in enumerate(QUERIES, start=2):
    send({"jsonrpc":"2.0","id":i,"method":"tools/call","params":{"name":tool,"arguments":args}})
    r = read()
    body = json.dumps(r.get("result") or r.get("error"))[:220]
    print(f"[{label}]\n   {tool}({args})\n   -> {body}\n")
proc.terminate()
